# Copyright (c) 2024 WeSpeaker Contributors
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

from collections import OrderedDict
import os
from typing import List, Tuple

import numpy as np


def set_single_thread_env() -> None:
    """Pin BLAS/OpenMP/Numba thread counts to 1 for multiprocessing CLIs.

    Call this only from CLI entrypoints (``if __name__ == '__main__'``), never
    at module import time, so library callers keep their process thread config.
    """
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"


def derive_scp_path(ark_path: str) -> str:
    """Derive a companion ``.scp`` path from an ``.ark`` path safely."""
    base, _ = os.path.splitext(ark_path)
    return base + ".scp"


def parse_subseg_id(subseg_id: str) -> Tuple[str, int, int, int, int]:
    """Parse ``<utt>-<begin_ms>-<end_ms>-<begin_frm>-<end_frm>``.

    Uses ``rsplit('-', 4)`` so utterance IDs containing hyphens are preserved.
    """
    parts = subseg_id.rsplit('-', 4)
    if len(parts) != 5:
        raise ValueError(
            f"Invalid subsegment id '{subseg_id}': expected "
            "'<utt>-<begin_ms>-<end_ms>-<begin_frm>-<end_frm>'."
        )
    utt, begin_ms, end_ms, begin_frames, end_frames = parts
    return (
        utt,
        int(begin_ms),
        int(end_ms),
        int(begin_frames),
        int(end_frames),
    )


def extract_utt_from_subseg_id(subseg_id: str) -> str:
    """Extract utterance ID from a subsegment ID (hyphen-safe)."""
    parts = subseg_id.rsplit('-', 4)
    if len(parts) == 5:
        return parts[0]
    return subseg_id.split('-')[0]


def subsegment(
    fbank: np.ndarray,
    seg_id: str,
    window_fs: int,
    period_fs: int,
    frame_shift: int,
) -> Tuple[List[str], List[np.ndarray]]:
    """Slice a segment-level fbank array into fixed-length subsegments."""
    subsegs: List[str] = []
    subseg_fbanks: List[np.ndarray] = []

    seg_begin, seg_end = seg_id.rsplit('-', 2)[-2:]
    seg_length = (int(seg_end) - int(seg_begin)) // frame_shift

    # We found that num_frames + 2 equals seg_length, which is caused
    # by the implementation of torchaudio.compliance.kaldi.fbank.
    # Thus, here seg_length is used to get the subsegs.
    num_frames, feat_dim = fbank.shape
    if num_frames == 0:
        return subsegs, subseg_fbanks

    if seg_length <= window_fs:
        subseg = seg_id + "-{:08d}-{:08d}".format(0, seg_length)
        subseg_fbank = np.resize(fbank, (window_fs, feat_dim))
        subsegs.append(subseg)
        subseg_fbanks.append(subseg_fbank)
    else:
        max_subseg_begin = seg_length - window_fs + period_fs
        for subseg_begin in range(0, max_subseg_begin, period_fs):
            subseg_end = min(subseg_begin + window_fs, seg_length)
            # Clamp slice start so we never pass an empty slice to np.resize
            slice_begin = min(subseg_begin, num_frames - 1)
            slice_end = min(subseg_end, num_frames)
            if slice_end <= slice_begin:
                slice_end = num_frames
            subseg = seg_id + "-{:08d}-{:08d}".format(subseg_begin, subseg_end)
            subseg_fbank = np.resize(fbank[slice_begin:slice_end],
                                     (window_fs, feat_dim))
            subsegs.append(subseg)
            subseg_fbanks.append(subseg_fbank)

    return subsegs, subseg_fbanks


def read_emb(scp: str) -> Tuple[List[List[str]], List[np.ndarray]]:
    """Read subsegment embeddings grouped by utterance from a Kaldi scp."""
    import kaldiio

    emb_dict = OrderedDict()
    for sub_seg_id, emb in kaldiio.load_scp_sequential(scp):
        utt = extract_utt_from_subseg_id(sub_seg_id)
        if utt not in emb_dict:
            emb_dict[utt] = {'sub_seg': [], 'embs': []}
        emb_dict[utt]['sub_seg'].append(sub_seg_id)
        emb_dict[utt]['embs'].append(emb)

    subsegs_list = []
    embeddings_list = []
    for utt_emb_dict in emb_dict.values():
        subsegs_list.append(utt_emb_dict['sub_seg'])
        embeddings_list.append(np.stack(utt_emb_dict['embs']))
    return subsegs_list, embeddings_list
