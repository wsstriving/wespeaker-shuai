# Copyright (c) 2024 WeSpeaker Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

from wespeaker.diar.make_rttm import merge_segments, read_labels
from wespeaker.diar.utils import (
    extract_utt_from_subseg_id,
    parse_subseg_id,
    subsegment,
)
from wespeaker.models.ecapa_tdnn import ECAPA_TDNN_GLOB_c512
from wespeaker.ssl.models.dino_wrapper import DINO, DINOHead
from wespeaker.ssl.models.simclr_wrapper import SimCLR

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_diar_hyphenated_utt_ids_and_merge_segments(tmp_path):
    subseg_id = "spk-01-utt-2-00000100-00001600-00000000-00000150"
    assert extract_utt_from_subseg_id(subseg_id) == "spk-01-utt-2"
    utt, b_ms, e_ms, b_frm, e_frm = parse_subseg_id(subseg_id)
    assert (utt, b_ms, e_ms, b_frm, e_frm) == (
        "spk-01-utt-2",
        100,
        1600,
        0,
        150,
    )

    labels_file = tmp_path / "labels.txt"
    labels_file.write_text(f"{subseg_id} 0\n", encoding="utf-8")
    parsed = read_labels(str(labels_file))
    assert "spk-01-utt-2" in parsed

    # Overlapping segment contained within earlier segment must preserve max end
    merged = merge_segments({"u1": [(0.0, 5.0, 0), (1.0, 3.0, 0)]})
    assert merged == [("u1", 0.0, 5.0, 0)]


def test_diar_subsegment_short_and_long():
    fbank = np.zeros((100, 80), dtype=np.float32)
    segs, feats = subsegment(
        fbank, "utt-a-00000000-00001000", window_fs=150, period_fs=75,
        frame_shift=10
    )
    assert len(segs) == 1
    assert feats[0].shape == (150, 80)

    # Edge case: seg_length slightly longer than num_frames must not crash
    fbank_short = np.zeros((150, 80), dtype=np.float32)
    segs2, feats2 = subsegment(
        fbank_short, "utt-a-00000000-00003000", window_fs=150, period_fs=75,
        frame_shift=10
    )
    assert len(segs2) >= 2
    assert all(f.shape == (150, 80) for f in feats2)


def test_ssl_simclr_and_dino_with_tuple_returning_backbone():
    encoder = ECAPA_TDNN_GLOB_c512(feat_dim=80, embed_dim=64)
    simclr = SimCLR(encoder, embed_dim=64, mlp=True)
    x_q = torch.randn(4, 60, 80)
    x_k = torch.randn(4, 60, 80)
    logits, labels = simclr(x_q, x_k)
    assert logits.shape == (8, 7)
    assert labels.shape == (8,)

    dino_base = ECAPA_TDNN_GLOB_c512(feat_dim=80, embed_dim=64)
    dino = DINO(
        dino_base,
        dino_head_args={
            "in_dim": 64,
            "out_dim": 32,
            "hidden_dim": 64,
            "bottleneck_dim": 16,
        },
        dino_loss_args={
            "out_dim": 32,
            "n_scrops": 4,
            "n_tcrops": 2,
            "warmup_teacher_temp": 0.04,
            "teacher_temp": 0.04,
            "nepochs": 2,
        },
        sync_bn=False,
    )
    # Single-process forward (no torch.distributed initialized) must succeed
    loss = dino(
        local_feats=torch.randn(4, 40, 80),
        global_feats=torch.randn(4, 60, 80),
        epoch=0,
    )
    assert torch.isfinite(loss)


def test_dino_head_parametrizations_weight_norm_and_legacy_checkpoint():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        head = DINOHead(
            in_dim=32,
            out_dim=16,
            hidden_dim=32,
            bottleneck_dim=8,
            norm_last_layer=True,
        )
    future_warnings = [
        w for w in caught if issubclass(w.category, FutureWarning)
    ]
    assert not future_warnings
    assert not head.last_layer.parametrizations.weight.original0.requires_grad

    # Build a legacy state_dict using weight_g / weight_v keys and ensure
    # strict=True loading remaps them cleanly with identical forward outputs.
    x = torch.randn(3, 32)
    head.eval()
    expected = head(x)

    legacy_sd = {}
    for k, v in head.state_dict().items():
        if k == "last_layer.parametrizations.weight.original0":
            legacy_sd["last_layer.weight_g"] = v.clone()
        elif k == "last_layer.parametrizations.weight.original1":
            legacy_sd["last_layer.weight_v"] = v.clone()
        else:
            legacy_sd[k] = v.clone()

    head2 = DINOHead(
        in_dim=32,
        out_dim=16,
        hidden_dim=32,
        bottleneck_dim=8,
        norm_last_layer=True,
    )
    head2.load_state_dict(legacy_sd, strict=True)
    head2.eval()
    assert torch.allclose(head2(x), expected, atol=1e-6)


def test_ssl_dataset_does_not_mutate_configs(tmp_path):
    from wespeaker.ssl.dataset.dataset import SSLDataset

    raw_list = tmp_path / "raw.list"
    raw_list.write_text("", encoding="utf-8")
    cfg = {
        "shuffle": False,
        "filter": False,
        "resample_rate": 16000,
        "speed_perturb": False,
        "fbank_args": {"frame_shift": 10, "frame_length": 25},
        "chunk_info_args": {
            "global_chunk_len": 400,
            "local_chunk_len": 200,
            "global_chunk_num": 2,
            "local_chunk_num": 4,
        },
        "spec_aug": False,
    }
    cfg_before = copy.deepcopy(cfg)
    _ = SSLDataset("raw", str(raw_list), cfg, spk2id_dict=None)
    assert cfg == cfg_before


def test_generate_calibration_trial_no_self_pairs(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import generate_calibration_trial as gct

    utt2dur = tmp_path / "utt2dur"
    lines = []
    for spk in ("id001", "id002", "id003"):
        lines.append(f"{spk}/s1 3.0\n")
        lines.append(f"{spk}/s2 6.0\n")  # dur == 6.0 boundary case
        lines.append(f"{spk}/l1 7.5\n")
        lines.append(f"{spk}/l2 8.5\n")
    utt2dur.write_text("".join(lines), encoding="utf-8")

    out_trial = tmp_path / "trials.txt"
    gct.main(str(utt2dur), str(out_trial), each_trial_num=40, seed=123)

    rows = [
        line.strip().split()
        for line in out_trial.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 120
    for enroll, test, label in rows:
        if label == "target":
            assert enroll != test, f"Self-paired target trial found: {enroll}"
            assert enroll.split("/")[0] == test.split("/")[0]
        else:
            assert enroll.split("/")[0] != test.split("/")[0]
