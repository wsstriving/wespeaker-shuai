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

"""Single-epoch supervised speaker model training loop."""

import tableprint as tp
import torch

from wespeaker.dataset.dataset_utils import apply_cmvn, spec_aug
from wespeaker.models.speaker_model import extract_embedding_from_outputs
from wespeaker.utils.meters import AverageValueMeter, ClassErrorMeter


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, 'module') else model


def run_epoch(dataloader, epoch_iter, model, criterion, optimizer, scheduler,
              margin_scheduler, epoch, logger, scaler, device, configs):
    """Run one training epoch with optional neural frontend, CMVN, SpecAug, and AMP.

    Supports both DDP-wrapped and single-device models transparently via
    ``_unwrap_model``, as well as standard 2-tuple/tensor backbones and
    3-tuple uncertainty-aware backbones (U³-xi).

    Args:
        dataloader: Iterable training dataloader.
        epoch_iter: Maximum number of iterations per epoch.
        model: Speaker model (optionally wrapped in ``DistributedDataParallel``).
        criterion: Loss module (e.g. ``nn.CrossEntropyLoss``).
        optimizer: PyTorch optimizer.
        scheduler: Per-iteration learning-rate scheduler.
        margin_scheduler: Per-iteration angular/additive margin scheduler.
        epoch: 1-based current epoch index.
        logger: Logger used to record grid-formatted progress rows.
        scaler: ``torch.amp.GradScaler`` for mixed-precision training.
        device: Target compute device.
        configs: Full experiment configuration dictionary.
    """
    model.train()
    raw_model = _unwrap_model(model)
    loss_meter = AverageValueMeter()
    acc_meter = ClassErrorMeter(accuracy=True)

    amp_enabled = bool(configs.get('enable_amp', False))
    amp_device = device.type if isinstance(device, torch.device) else str(
        device).split(':', 1)[0]
    frontend_type = configs['dataset_args'].get('frontend', 'fbank')
    log_interval = configs['log_batch_interval']

    last_step = -1
    for i, batch in enumerate(dataloader):
        last_step = i
        cur_iter = (epoch - 1) * epoch_iter + i
        scheduler.step(cur_iter)
        margin_scheduler.step(cur_iter)

        targets = batch['label'].long().to(device)  # (B)
        if frontend_type == 'fbank':
            features = batch['feat'].float().to(device)  # (B,T,F)
        else:  # 's3prl', 'tfmel', 'w2vbert', 'whisper_encoder'
            wavs = batch['wav'].squeeze(1).float().to(device)  # (B,W)
            wavs_len = torch.LongTensor([wavs.shape[1]]).repeat(
                wavs.shape[0]).to(device)  # (B)
            with torch.amp.autocast(device_type=amp_device,
                                    enabled=amp_enabled):
                features, _ = raw_model.frontend(wavs, wavs_len)

        with torch.amp.autocast(device_type=amp_device, enabled=amp_enabled):
            if configs['dataset_args'].get('cmvn', True):
                features = apply_cmvn(
                    features, **configs['dataset_args'].get('cmvn_args', {}))
            if configs['dataset_args'].get('spec_aug', False):
                features = spec_aug(
                    features, **configs['dataset_args']['spec_aug_args'])

            outputs = model(features)
            embeds = extract_embedding_from_outputs(outputs)
            if isinstance(outputs, tuple) and len(outputs) == 3:
                # U^3-xi models return (embed_a, covariance, embed_b)
                outputs = raw_model.projection(embeds, outputs[1], targets)
            else:
                outputs = raw_model.projection(embeds, targets)
            if isinstance(outputs, tuple):
                outputs, loss = outputs
            else:
                loss = criterion(outputs, targets)

        loss_meter.add(loss.item())
        acc_meter.add(outputs.cpu().detach().numpy(), targets.cpu().numpy())

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if (i + 1) % log_interval == 0:
            logger.info(
                tp.row((epoch, i + 1, scheduler.get_lr(),
                        margin_scheduler.get_margin()) +
                       (loss_meter.value()[0], acc_meter.value()[0]),
                       width=10,
                       style='grid'))

        if (i + 1) == epoch_iter:
            break

    if last_step >= 0 and (last_step + 1) % log_interval != 0:
        logger.info(
            tp.row(
                (epoch, last_step + 1, scheduler.get_lr(),
                 margin_scheduler.get_margin()) +
                (loss_meter.value()[0], acc_meter.value()[0]),
                width=10,
                style='grid'))
