# Copyright (c) 2021 Hongji Wang (jijijiang77@gmail.com)
#               2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
#               2026 Junjie LI (mrjunjieli@gmail.com)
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
'''Extract speaker embeddings together with their uncertainty.

Same as :mod:`wespeaker.bin.extract`, but the model is expected to return
``(embed_a, var_diag, embed_b)`` (see ``wespeaker.models.u_cube_xi``), and
both the embedding and the diagonal covariance are written out.

Reference:
    U^3-xi: Pushing the Boundaries of Speaker Recognition by
    Incorporating Uncertainty. https://arxiv.org/abs/2601.15719
'''

import os

import fire
import kaldiio
import torch
from tqdm import tqdm

from wespeaker.bin.extract import (
    _derive_scp_path,
    extract_batch_features,
    prepare_extract_pipeline,
)
from wespeaker.utils.utils import parse_config_or_kwargs, validate_path


def extract(config='conf/config.yaml', **kwargs):
    configs = parse_config_or_kwargs(config, **kwargs)

    embed_ark = configs['embed_ark']
    embed_base, _ = os.path.splitext(embed_ark)
    variance_ark = configs.get('variance_ark', embed_base + '_variance.ark')
    chunk_size = configs.get('chunk_size', 5000)

    model, dataloader, device, test_conf, frontend_type = (
        prepare_extract_pipeline(configs)
    )

    validate_path(embed_ark)
    embed_ark = os.path.abspath(embed_ark)
    embed_scp = _derive_scp_path(embed_ark)

    validate_path(variance_ark)
    variance_ark = os.path.abspath(variance_ark)
    variance_scp = _derive_scp_path(variance_ark)

    with torch.no_grad():
        with kaldiio.WriteHelper('ark,scp:' + embed_ark + "," +
                                 embed_scp) as embed_writer, \
                kaldiio.WriteHelper('ark,scp:' + variance_ark + "," +
                                    variance_scp) as variance_writer:
            for _, batch in tqdm(enumerate(dataloader)):
                utts = batch['key']
                features = extract_batch_features(
                    batch, model, frontend_type, test_conf, device
                )

                # Long recordings are processed chunk by chunk, then the
                # chunk posteriors are combined by their precision.
                T = features.shape[1]
                num_chunks = (T + chunk_size - 1) // chunk_size

                embed_list = []
                var_list = []
                chunk_weights = []
                for i in range(num_chunks):
                    start = i * chunk_size
                    end = min((i + 1) * chunk_size, T)
                    chunk = features[:, start:end, :]

                    outputs = model(chunk)
                    if not (isinstance(outputs, tuple) and len(outputs) == 3):
                        raise RuntimeError(
                            "Uncertainty extraction expects a model "
                            "returning (embed_a, var_diag, embed_b), got "
                            "{}".format(type(outputs)))
                    var_diag, embeds = outputs[1], outputs[-1]

                    embed_list.append(embeds)
                    var_list.append(var_diag)
                    chunk_weights.append((end - start) / T)

                chunk_weights = torch.tensor(chunk_weights, device=device)

                embed_stack = torch.stack(embed_list, dim=0)  # (N,B,D)
                embeds = (chunk_weights[:, None, None] *
                          embed_stack).sum(dim=0)  # (B,D)

                var_stack = torch.stack(var_list, dim=0)  # (N,B,D)
                var_stack = torch.clamp(var_stack, min=1e-6)
                precision = chunk_weights[:, None, None] / var_stack
                variance = 1.0 / precision.sum(dim=0)  # (B,D)

                embeds = embeds.cpu().detach().numpy()
                variance = variance.cpu().detach().numpy()

                for i, utt in enumerate(utts):
                    embed_writer(utt, embeds[i])
                    variance_writer(utt, variance[i])


if __name__ == '__main__':
    fire.Fire(extract)
