# Copyright (c) 2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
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

import logging
import os

import fire
import torch
import yaml

from wespeaker.models.repvgg import repvgg_model_convert
from wespeaker.models.speaker_model import get_speaker_model
from wespeaker.utils.utils import parse_config_or_kwargs

logger = logging.getLogger(__name__)


def convert(config='conf/config.yaml', **kwargs):
    configs = parse_config_or_kwargs(config, **kwargs)
    load_path = configs.get('load', '')
    if not load_path or not os.path.isfile(load_path):
        raise FileNotFoundError(
            f"RepVGG checkpoint not found: '{load_path}'"
        )

    speaker_model = get_speaker_model(
        configs['model'])(**configs['model_args'])

    logger.info("Loading checkpoint '%s'", load_path)
    checkpoint = torch.load(load_path, map_location='cpu', weights_only=False)
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']
        elif 'model' in checkpoint:
            checkpoint = checkpoint['model']
    ckpt = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    speaker_model.load_state_dict(ckpt, strict=False)

    repvgg_model_convert(speaker_model, save_path=configs['save'])
    logger.info("Saved converted RepVGG model to '%s'", configs['save'])

    # Save updated config with deploy=True only after conversion succeeds
    configs['model_args']['deploy'] = True
    saved_config_path = os.path.join(configs['exp_dir'], 'config.yaml')
    with open(saved_config_path, 'w', encoding='utf-8') as fout:
        yaml.safe_dump(configs, fout)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    fire.Fire(convert)
