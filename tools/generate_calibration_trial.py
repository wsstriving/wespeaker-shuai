# Copyright (c) 2024 Zhengyang Chen (chenzhengyang117@gmail.com)
#               2024 Bing Han (hanbing97@sjtu.edu.cn)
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
import random

import fire
from tqdm import tqdm


def main(utt2dur, trial_path, each_trial_num=10000, seed=42):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    logging.info('Generate calibration trial ...')
    rng = random.Random(seed)
    short_spk2utt = {}
    long_spk2utt = {}

    with open(utt2dur, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt, dur = line.split()
            dur = float(dur)
            spk = utt.split('/')[0]

            if 2 < dur <= 6:
                short_spk2utt.setdefault(spk, []).append(utt)
            elif dur > 6:
                long_spk2utt.setdefault(spk, []).append(utt)

    # Keep only speakers with >= 2 utterances in both buckets so target pairs
    # can be sampled without replacement (no self-paired trials).
    common_spks = sorted(
        spk for spk in (short_spk2utt.keys() & long_spk2utt.keys())
        if len(short_spk2utt[spk]) >= 2 and len(long_spk2utt[spk]) >= 2
    )
    if len(common_spks) < 2:
        raise ValueError(
            "Need at least 2 speakers with >= 2 short (2<dur<=6) and >= 2 "
            "long (dur>6) utterances to generate calibration trials."
        )

    num_spks = len(common_spks)
    with open(trial_path, 'w', encoding='utf-8') as f:
        for _ in tqdm(range(each_trial_num // 2)):
            enroll_idx = rng.randrange(num_spks)
            nontarget_idx = rng.randrange(num_spks - 1)
            if nontarget_idx >= enroll_idx:
                nontarget_idx += 1
            enroll_spk = common_spks[enroll_idx]
            nontarget_spk = common_spks[nontarget_idx]

            # short2short (sampled without replacement)
            enroll_utt, test_utt = rng.sample(short_spk2utt[enroll_spk], k=2)
            f.write("{} {} {}\n".format(enroll_utt, test_utt, 'target'))
            test_utt = rng.choice(short_spk2utt[nontarget_spk])
            f.write("{} {} {}\n".format(enroll_utt, test_utt, 'nontarget'))

            # short2long
            enroll_utt = rng.choice(short_spk2utt[enroll_spk])
            test_utt = rng.choice(long_spk2utt[enroll_spk])
            f.write("{} {} {}\n".format(enroll_utt, test_utt, 'target'))
            test_utt = rng.choice(long_spk2utt[nontarget_spk])
            f.write("{} {} {}\n".format(enroll_utt, test_utt, 'nontarget'))

            # long2long (sampled without replacement)
            enroll_utt, test_utt = rng.sample(long_spk2utt[enroll_spk], k=2)
            f.write("{} {} {}\n".format(enroll_utt, test_utt, 'target'))
            test_utt = rng.choice(long_spk2utt[nontarget_spk])
            f.write("{} {} {}\n".format(enroll_utt, test_utt, 'nontarget'))


if __name__ == "__main__":
    fire.Fire(main)
