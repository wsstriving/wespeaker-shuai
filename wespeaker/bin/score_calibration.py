# Copyright (c) 2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
#               2024 Zhengyang Chen (chenzhengyang117@gmail.com)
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

import os

import fire
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from wespeaker.utils.file_utils import read_table


def gather_calibration_factors(wav_dur_scp, max_dur, score_norm_file,
                               calibration_factor_file, drop_duration=False):
    if not drop_duration:
        wav_idx, dur_list = zip(*read_table(wav_dur_scp))
        wavidx2dur = {
            idx: min(float(dur), max_dur)
            for idx, dur in zip(wav_idx, dur_list)
        }

    def reorder_values(value_1, value_2, eps=1e-8):
        max_value = max(value_1, value_2)
        min_value = min(value_1, value_2)
        denom = min_value if abs(min_value) > eps else (
            eps if min_value >= 0 else -eps
        )
        return "{:.4f} {:.4f} {:.4f} {:.4f}".format(min_value, max_value,
                                                    max_value - min_value,
                                                    max_value / denom)

    if not os.path.exists(score_norm_file):
        raise FileNotFoundError(
            "score norm file ({}) does not exist !!!".format(score_norm_file)
        )

    with open(score_norm_file, 'r', encoding='utf-8') as fin:
        with open(calibration_factor_file, 'w', encoding='utf-8') as fout:
            lines = fin.readlines()
            for line in tqdm(lines):
                line = line.strip().split()
                if not line:
                    continue
                idx1, idx2 = line[0], line[1]
                if drop_duration:
                    dur_str = ""
                else:
                    dur_str = reorder_values(wavidx2dur[idx1], wavidx2dur[idx2])
                mag_str = reorder_values(float(line[4]), float(line[5]))
                cohort_mean_str = reorder_values(float(line[6]),
                                                 float(line[7]))
                fout.write('{} {} {} {} {} {} {}\n'.format(
                    line[0], line[1], line[3], line[2], dur_str, mag_str,
                    cohort_mean_str))


class LinearModel(nn.Module):

    def __init__(self, input_dim):
        super(LinearModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
        nn.init.constant_(self.linear.weight, 1.0 / input_dim)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x):
        return self.linear(x)


def cllr(target_llrs, nontarget_llrs):
    """Calculate the CLLR of the scores using numerically stable softplus."""
    return 0.5 * (
        torch.mean(F.softplus(-target_llrs))
        + torch.mean(F.softplus(nontarget_llrs))
    ) / np.log(2)


def train_calibration_model(calibration_factor_file, save_model_path):
    max_epochs = 50
    target_llrs_list = []
    nontarget_llrs_list = []
    with open(calibration_factor_file, 'r', encoding='utf-8') as fin:
        for line in fin:
            tokens = line.strip().split()
            if not tokens:
                continue
            if tokens[2] in ("tgt", "target"):
                target_llrs_list.append([float(v) for v in tokens[3:]])
            else:
                nontarget_llrs_list.append([float(v) for v in tokens[3:]])

    target_llrs = torch.tensor(target_llrs_list, dtype=torch.float64)
    nontarget_llrs = torch.tensor(nontarget_llrs_list, dtype=torch.float64)

    model = LinearModel(target_llrs.shape[-1])
    model.double()
    criterion = cllr
    optimizer = optim.LBFGS(model.parameters(), lr=0.01)

    best_loss = float('inf')
    for _ in range(max_epochs):

        def closure():
            optimizer.zero_grad()
            new_nontarget_llrs = model(nontarget_llrs)
            new_target_llrs = model(target_llrs)
            loss = criterion(new_target_llrs, new_nontarget_llrs)
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        loss_val = float(loss.item())
        if not np.isfinite(loss_val):
            break
        if best_loss - loss_val < 1e-4:
            break
        best_loss = loss_val

    torch.save(model.state_dict(), save_model_path)


def infer_calibration(calibration_factor_file, save_model_path,
                      calibration_score_file):
    llrs_list = []
    valid_lines = []
    with open(calibration_factor_file, 'r', encoding='utf-8') as fin:
        for line in fin:
            tokens = line.strip().split()
            if not tokens:
                continue
            valid_lines.append(tokens)
            llrs_list.append([float(v) for v in tokens[3:]])

    llrs = torch.tensor(llrs_list, dtype=torch.float64)

    model = LinearModel(llrs.shape[-1])
    model.load_state_dict(
        torch.load(save_model_path, map_location='cpu', weights_only=False)
    )
    model.eval()
    model.double()
    with torch.no_grad():
        outputs = model(llrs)

    with open(calibration_score_file, "w", encoding='utf-8') as fout:
        for i, tokens in enumerate(valid_lines):
            score = outputs[i].item()
            fout.write('{} {} {} {}\n'.format(
                tokens[0], tokens[1], score, tokens[2]))


if __name__ == "__main__":
    fire.Fire({
        'gather_calibration_factors': gather_calibration_factors,
        'train_calibration_model': train_calibration_model,
        'infer_calibration': infer_calibration,
    })
