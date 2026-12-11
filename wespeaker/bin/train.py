# Copyright (c) 2021 Hongji Wang (jijijiang77@gmail.com)
#               2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pprint import pformat
import re

import fire
import tableprint as tp
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import yaml

from wespeaker.dataset.dataset import Dataset
from wespeaker.frontend import frontend_class_dict
from wespeaker.models.projections import get_projection
from wespeaker.models.speaker_model import get_speaker_model
from wespeaker.utils.checkpoint import load_checkpoint, save_checkpoint
from wespeaker.utils.executor import run_epoch
from wespeaker.utils.file_utils import read_table
import wespeaker.utils.schedulers as schedulers
from wespeaker.utils.utils import (
    get_logger,
    parse_config_or_kwargs,
    set_seed,
    spk2id,
)


def _atomic_symlink(target: str, link_path: str) -> None:
    """Create or replace a symlink safely without raising FileExistsError."""
    if os.path.lexists(link_path):
        os.remove(link_path)
    os.symlink(target, link_path)


def _parse_start_epoch(checkpoint_path: str) -> int:
    match = re.search(r"model_(\d+)\.pt$", os.path.basename(checkpoint_path))
    if not match:
        raise ValueError(
            f"Cannot parse epoch number from checkpoint '{checkpoint_path}'. "
            "Expected filename matching 'model_<epoch>.pt'."
        )
    return int(match.group(1)) + 1


def train(config='conf/config.yaml', **kwargs):
    """Train a speaker embedding model on the given features and labels.

    Args:
        config: Path to a YAML training configuration. Any config key can
            also be overridden via ``--KEY VALUE`` CLI arguments.
    """
    configs = parse_config_or_kwargs(config, **kwargs)
    checkpoint = configs.get('checkpoint', None)

    # Distributed setup
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    gpu = int(configs['gpus'][local_rank])
    torch.cuda.set_device(gpu)
    dist.init_process_group(backend='nccl')

    try:
        model_dir = os.path.join(configs['exp_dir'], "models")
        # Check directory state consistently across ranks to avoid DDP barrier hangs
        dir_error = False
        if rank == 0:
            try:
                os.makedirs(model_dir)
            except FileExistsError:
                print("[warning] " + model_dir + " already exists !!!")
                if checkpoint is None:
                    print("[error] checkpoint is null !")
                    dir_error = True
        err_flag = torch.tensor([1 if dir_error else 0], device=gpu)
        dist.broadcast(err_flag, src=0)
        if err_flag.item() != 0:
            raise SystemExit(1)
        dist.barrier(device_ids=[gpu])

        logger = get_logger(configs['exp_dir'], 'train.log')
        if world_size > 1:
            logger.info('training on multiple gpus, this gpu {}'.format(gpu))

        if rank == 0:
            logger.info("exp_dir is: {}".format(configs['exp_dir']))
            logger.info("<== Passed Arguments ==>")
            for line in pformat(configs).split('\n'):
                logger.info(line)

        set_seed(configs['seed'] + rank)

        # Resolve large-margin fine-tuning (do_lm) BEFORE building Dataset and
        # computing projection num_class so speed_perturb is actually disabled.
        do_lm = configs.get('do_lm', False)
        if (
            do_lm
            and configs['data_type'] != 'feat'
            and configs['dataset_args'].get('speed_perturb', False)
        ):
            if rank == 0:
                logger.info(
                    'No speed perturb while doing large margin fine-tuning'
                )
            configs['dataset_args']['speed_perturb'] = False

        # Train data
        train_label = configs['train_label']
        train_utt_spk_list = read_table(train_label)
        spk2id_dict = spk2id(train_utt_spk_list)
        if rank == 0:
            logger.info("<== Data statistics ==>")
            logger.info("train data num: {}, spk num: {}".format(
                len(train_utt_spk_list), len(spk2id_dict)))

        # Dataset and dataloader
        train_dataset = Dataset(
            configs['data_type'],
            configs['train_data'],
            configs['dataset_args'],
            spk2id_dict,
            reverb_lmdb_file=configs.get('reverb_data', None),
            noise_lmdb_file=configs.get('noise_data', None),
        )
        train_dataloader = DataLoader(train_dataset,
                                      **configs['dataloader_args'])
        batch_size = configs['dataloader_args']['batch_size']
        if configs['dataset_args'].get('sample_num_per_epoch', 0) > 0:
            sample_num_per_epoch = configs['dataset_args'][
                'sample_num_per_epoch']
        else:
            sample_num_per_epoch = len(train_utt_spk_list)
            if (configs['data_type'] != 'feat'
                    and configs['dataset_args'].get('speed_perturb', False)
                    and configs['dataset_args'].get('speed_perturb_mode')
                    == 'expanded'):
                sample_num_per_epoch *= 3
        epoch_iter = sample_num_per_epoch // world_size // batch_size
        if rank == 0:
            logger.info("<== Dataloaders ==>")
            logger.info("train dataloaders created")
            logger.info('epoch iteration number: {}'.format(epoch_iter))

        # Model: frontend (optional) => speaker model => projection layer
        logger.info("<== Model ==>")
        frontend_type = configs['dataset_args'].get('frontend', 'fbank')
        if frontend_type != "fbank":
            frontend_args = frontend_type + "_args"
            frontend = frontend_class_dict[frontend_type](
                **configs['dataset_args'][frontend_args],
                sample_rate=configs['dataset_args']['resample_rate'])
            configs['model_args']['feat_dim'] = frontend.output_size()
            model = get_speaker_model(configs['model'])(
                **configs['model_args'])
            model.add_module("frontend", frontend)
            if hasattr(model, 'prepare_for_frontend'):
                model.prepare_for_frontend(frontend_type)
        else:
            model = get_speaker_model(configs['model'])(
                **configs['model_args'])
        if rank == 0:
            num_params = sum(param.numel() for param in model.parameters())
            logger.info('speaker_model size: {}'.format(num_params))

        # For model_init, only frontend and speaker model are needed
        if configs.get('model_init') is not None:
            logger.info('Load initial model from {}'.format(
                configs['model_init']))
            load_checkpoint(model, configs['model_init'])
        elif checkpoint is None:
            logger.info('Train model from scratch ...')

        # Projection layer
        configs['projection_args']['embed_dim'] = configs['model_args'][
            'embed_dim']
        configs['projection_args']['num_class'] = len(spk2id_dict)
        configs['projection_args']['do_lm'] = do_lm
        if (
            configs['data_type'] != 'feat'
            and configs['dataset_args'].get('speed_perturb', False)
        ):
            # Different speed perturbations are treated as distinct speakers
            configs['projection_args']['num_class'] *= 3
        projection = get_projection(configs['projection_args'])
        model.add_module("projection", projection)
        if rank == 0:
            for line in pformat(model).split('\n'):
                logger.info(line)
            if frontend_type == 'fbank':
                try:
                    script_model = torch.jit.script(model)
                    script_model.save(os.path.join(model_dir, 'init.zip'))
                except Exception as e:
                    logger.warning(f"Failed to save jit script: {e}")

        if checkpoint is not None:
            load_checkpoint(model, checkpoint)
            start_epoch = _parse_start_epoch(checkpoint)
            logger.info('Load checkpoint: {}'.format(checkpoint))
        else:
            start_epoch = 1
        logger.info('start_epoch: {}'.format(start_epoch))

        # DDP model
        model.cuda()
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        device = torch.device("cuda")

        criterion = getattr(torch.nn, configs['loss'])(**configs['loss_args'])
        if rank == 0:
            logger.info("<== Loss ==>")
            logger.info("loss criterion is: " + configs['loss'])

        if 'initial_lr' in configs['scheduler_args']:
            configs['optimizer_args']['lr'] = (
                configs['scheduler_args']['initial_lr']
            )
        optimizer = getattr(torch.optim,
                            configs['optimizer'])(ddp_model.parameters(),
                                                  **configs['optimizer_args'])
        if rank == 0:
            logger.info("<== Optimizer ==>")
            logger.info("optimizer is: " + configs['optimizer'])

        # Scheduler
        configs['scheduler_args']['num_epochs'] = configs['num_epochs']
        configs['scheduler_args']['epoch_iter'] = epoch_iter
        configs['scheduler_args']['scale_ratio'] = 1.0 * world_size * configs[
            'dataloader_args']['batch_size'] / 64
        scheduler = getattr(schedulers,
                            configs['scheduler'])(optimizer,
                                                  **configs['scheduler_args'])
        if rank == 0:
            logger.info("<== Scheduler ==>")
            logger.info("scheduler is: " + configs['scheduler'])

        # Margin scheduler
        configs['margin_update']['epoch_iter'] = epoch_iter
        margin_scheduler = getattr(schedulers, configs['margin_scheduler'])(
            model=model, **configs['margin_update'])
        if rank == 0:
            logger.info("<== MarginScheduler ==>")

        # Save config.yaml
        if rank == 0:
            saved_config_path = os.path.join(configs['exp_dir'], 'config.yaml')
            with open(saved_config_path, 'w', encoding='utf-8') as fout:
                yaml.safe_dump(configs, fout)

        # Training loop
        dist.barrier(device_ids=[gpu])
        header = ['Epoch', 'Batch', 'Lr', 'Margin', 'Loss', "Acc"]
        if rank == 0:
            logger.info("<========== Training process ==========>")
            for line in tp.header(header, width=10, style='grid').split('\n'):
                logger.info(line)
        dist.barrier(device_ids=[gpu])

        scaler = torch.amp.GradScaler('cuda', enabled=configs['enable_amp'])
        for epoch in range(start_epoch, configs['num_epochs'] + 1):
            train_dataset.set_epoch(epoch)

            run_epoch(train_dataloader,
                      epoch_iter,
                      ddp_model,
                      criterion,
                      optimizer,
                      scheduler,
                      margin_scheduler,
                      epoch,
                      logger,
                      scaler,
                      device=device,
                      configs=configs)

            if rank == 0:
                if (epoch % configs['save_epoch_interval'] == 0
                        or epoch > configs['num_epochs'] - configs['num_avg']):
                    save_checkpoint(
                        model,
                        os.path.join(model_dir, 'model_{}.pt'.format(epoch)),
                    )

        if rank == 0:
            _atomic_symlink(
                'model_{}.pt'.format(configs['num_epochs']),
                os.path.join(model_dir, 'final_model.pt'),
            )
            logger.info(tp.bottom(len(header), width=10, style='grid'))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    fire.Fire(train)
