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

import copy
import os

import fire
import kaldiio
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wespeaker.dataset.dataset import Dataset
from wespeaker.dataset.dataset_utils import apply_cmvn
from wespeaker.models.speaker_model import (
    build_speaker_model_from_config,
    extract_embedding_from_outputs,
)
from wespeaker.utils.checkpoint import load_checkpoint
from wespeaker.utils.utils import parse_config_or_kwargs, validate_path


def _resolve_device(device_str=None):
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _derive_scp_path(ark_path: str) -> str:
    base, _ = os.path.splitext(ark_path)
    return base + ".scp"


def prepare_extract_pipeline(configs):
    """Shared model, frontend, and dataloader builder for extraction CLIs."""
    model_path = configs['model_path']
    batch_size = configs.get('batch_size', 1)
    num_workers = configs.get('num_workers', 1)

    # Input length varies across utterances; disable cuDNN auto-tuner
    torch.backends.cudnn.benchmark = False

    test_conf = copy.deepcopy(configs['dataset_args'])
    frontend_type = test_conf.get('frontend', 'fbank')

    model_config_override = None
    if frontend_type == 'tfmel':
        print('Loading checkpoint for tfmel model ...')
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict) and 'model_config' in ckpt:
            model_config_override = ckpt['model_config'].copy()
            model_config_override['spec'] = None

    model = build_speaker_model_from_config(
        configs,
        init_frontend=True,
        model_config_override=model_config_override,
    )
    print('Loading checkpoint ...')
    load_checkpoint(model, model_path)
    print('Finished !!! Start extracting ...')

    device = _resolve_device(configs.get('device'))
    model.to(device).eval()

    test_conf['speed_perturb'] = False
    if 'fbank_args' in test_conf:
        test_conf['fbank_args']['dither'] = 0.0
    test_conf['spec_aug'] = False
    test_conf['shuffle'] = False
    test_conf['aug_prob'] = configs.get('aug_prob', 0.0)
    test_conf['filter'] = False

    dataset = Dataset(configs['data_type'],
                      configs['data_list'],
                      test_conf,
                      spk2id_dict={},
                      whole_utt=(batch_size == 1),
                      reverb_lmdb_file=configs.get('reverb_data', None),
                      noise_lmdb_file=configs.get('noise_data', None),
                      repeat_dataset=False)
    dl_kwargs = dict(
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    if num_workers > 0:
        dl_kwargs['prefetch_factor'] = 4
    dataloader = DataLoader(dataset, **dl_kwargs)
    return model, dataloader, device, test_conf, frontend_type


def extract_batch_features(batch, model, frontend_type, test_conf, device):
    """Extract and optionally CMVN-normalize features for a single batch."""
    if frontend_type == 'fbank':
        features = batch['feat'].float().to(device)  # (B,T,F)
    else:  # 's3prl', 'tfmel', 'w2vbert', 'whisper_encoder'
        wavs = batch['wav'].squeeze(1).float().to(device)  # (B,W)
        wavs_len = torch.LongTensor([wavs.shape[1]]).repeat(
            wavs.shape[0]).to(device)  # (B)
        features, _ = model.frontend(wavs, wavs_len)

    if test_conf.get('cmvn', True):
        features = apply_cmvn(features, **test_conf.get('cmvn_args', {}))
    return features


def extract(config='conf/config.yaml', **kwargs):
    configs = parse_config_or_kwargs(config, **kwargs)
    embed_ark = configs['embed_ark']

    model, dataloader, device, test_conf, frontend_type = (
        prepare_extract_pipeline(configs)
    )

    validate_path(embed_ark)
    embed_ark = os.path.abspath(embed_ark)
    embed_scp = _derive_scp_path(embed_ark)

    with torch.no_grad():
        with kaldiio.WriteHelper('ark,scp:' + embed_ark + "," +
                                 embed_scp) as writer:
            for _, batch in tqdm(enumerate(dataloader)):
                utts = batch['key']
                features = extract_batch_features(
                    batch, model, frontend_type, test_conf, device
                )
                outputs = model(features)
                embeds = extract_embedding_from_outputs(outputs)
                embeds = embeds.cpu().detach().numpy()

                for i, utt in enumerate(utts):
                    writer(utt, embeds[i])


if __name__ == '__main__':
    fire.Fire(extract)
