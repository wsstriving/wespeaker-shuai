#!/bin/bash

# Copyright (c) 2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
#               2024 WeSpeaker Contributors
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

# Shared cosine scoring and evaluation (EER / minDCF / DET) script.
# Recipe-specific local/score.sh scripts delegate here with dataset defaults.

exp_dir=
trials=
data=data
trials_dir=
trials_subdir=
eval_set=eval
cal_mean=True
cal_mean_set=
p_target=0.01
c_fa=1
c_miss=1
result_name=cos_result

stage=-1
stop_stage=-1

. tools/parse_options.sh
. path.sh

if [ -z "${trials_dir}" ]; then
  if [ -n "${trials_subdir}" ]; then
    trials_dir=${data}/${trials_subdir}
  else
    trials_dir=${data}/${eval_set}/trials
  fi
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
  echo "apply cosine scoring ..."
  mkdir -p ${exp_dir}/scores
  for x in ${trials}; do
    echo ${x}
    python wespeaker/bin/score.py \
      --exp_dir ${exp_dir} \
      --eval_scp_path ${exp_dir}/embeddings/${eval_set}/xvector.scp \
      --cal_mean ${cal_mean} \
      --cal_mean_dir ${exp_dir}/embeddings/${cal_mean_set} \
      ${trials_dir}/${x}
  done
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
  echo "compute metrics (EER/minDCF) ..."
  scores_dir=${exp_dir}/scores
  for x in ${trials}; do
    python wespeaker/bin/compute_metrics.py \
      --p_target ${p_target} \
      --c_fa ${c_fa} \
      --c_miss ${c_miss} \
      ${scores_dir}/${x}.score \
      2>&1 | tee -a ${scores_dir}/${result_name}

    echo "compute DET curve ..."
    python wespeaker/bin/compute_det.py \
      ${scores_dir}/${x}.score
  done
fi
