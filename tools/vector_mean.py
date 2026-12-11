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

import argparse
import logging
import os

import kaldiio
import numpy as np
from tqdm import tqdm

from wespeaker.utils.utils import validate_path

logger = logging.getLogger(__name__)


def compute_vector_mean(spk2utt, xvector_scp, spk_xvector_ark):
    spk2utt_dict = {}
    with open(spk2utt, 'r', encoding='utf-8') as fin:
        for line in fin:
            parts = line.strip().split()
            if len(parts) >= 2:
                spk2utt_dict[parts[0]] = parts[1:]

    utt2embs = {
        utt: emb for utt, emb in kaldiio.load_scp_sequential(xvector_scp)
    }

    validate_path(spk_xvector_ark)
    spk_xvector_ark = os.path.abspath(spk_xvector_ark)
    base, _ = os.path.splitext(spk_xvector_ark)
    spk_xvector_scp = base + ".scp"
    with kaldiio.WriteHelper('ark,scp:' + spk_xvector_ark + "," +
                             spk_xvector_scp) as writer:
        for spk in tqdm(spk2utt_dict.keys()):
            utts = spk2utt_dict[spk]
            mean_vec = None
            utt_num = 0
            for utt in utts:
                if utt not in utt2embs:
                    logger.warning(
                        "Utterance '%s' for speaker '%s' missing from %s.",
                        utt, spk, xvector_scp,
                    )
                    continue
                vec = utt2embs[utt]
                if mean_vec is None:
                    mean_vec = np.zeros_like(vec)
                mean_vec += vec
                utt_num += 1
            if utt_num == 0:
                logger.warning(
                    "Skipping speaker '%s': no embeddings found.", spk
                )
                continue
            mean_vec = mean_vec / utt_num
            writer(spk, mean_vec)


def main(argv=None):
    parser = argparse.ArgumentParser(description='compute the mean of vector')
    parser.add_argument('--spk2utt', type=str, required=True,
                        help='spk2utt file')
    parser.add_argument('--xvector_scp',
                        type=str,
                        required=True,
                        help='xvector file (kaldi format)')
    parser.add_argument('--spk_xvector_ark', type=str, required=True)
    args = parser.parse_args(argv)

    compute_vector_mean(args.spk2utt, args.xvector_scp, args.spk_xvector_ark)


if __name__ == '__main__':
    main()
