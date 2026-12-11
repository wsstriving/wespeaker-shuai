# Copyright (c) 2020 Mobvoi Inc. (authors: Binbin Zhang)
#               2021 Hongji Wang (jijijiang77@gmail.com)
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

"""Checkpoint loading, saving, selection, and weight averaging utilities."""

import logging

import torch


def load_checkpoint(model: torch.nn.Module, path: str):
    """Load a checkpoint into ``model`` with safe projection/shape handling.

    Supports plain state dicts as well as ``{'state_dict': ...}`` and
    ``{'model': ...}`` wrappers. When transitioning from 3x speed-perturbed
    training to large-margin fine-tuning (LMFT), the first ``curr_len`` rows
    of ``projection.weight`` (and ``projection.bias``) are automatically
    sliced to match the target class count. Any other shape-mismatched
    tensors are skipped with a warning instead of raising a ``RuntimeError``.

    Args:
        model: Target PyTorch module.
        path: Filesystem path to the ``.pt`` checkpoint.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint and (
        isinstance(checkpoint["model"], dict)
    ):
        checkpoint = checkpoint["model"]

    # Work on a shallow copy so we do not mutate the deserialized dict
    checkpoint = dict(checkpoint)
    current_state_dict = model.state_dict()

    proj_key = "projection.weight"
    if proj_key in checkpoint and proj_key in current_state_dict:
        ckpt_w = checkpoint[proj_key]
        curr_w = current_state_dict[proj_key]

        if ckpt_w.shape != curr_w.shape:
            logging.warning(
                "Size mismatch for %s: checkpoint has shape %s, "
                "current model has shape %s.",
                proj_key,
                ckpt_w.shape,
                curr_w.shape,
            )

            ckpt_len = ckpt_w.shape[0]
            curr_len = curr_w.shape[0]

            # Case: checkpoint from speed-perturbed training
            # (num_classes * 3) to LMFT training (original num_classes)
            if ckpt_len > curr_len and ckpt_w.shape[1:] == curr_w.shape[1:]:
                logging.info(
                    "Loading the first %d rows from checkpoint's "
                    "projection layer.",
                    curr_len,
                )
                checkpoint[proj_key] = ckpt_w[:curr_len, :]

                bias_key = "projection.bias"
                if bias_key in checkpoint and bias_key in current_state_dict:
                    ckpt_b = checkpoint[bias_key]
                    if ckpt_b.shape[0] > curr_len:
                        checkpoint[bias_key] = ckpt_b[:curr_len]
            else:
                logging.warning(
                    "Skipping incompatible %s from checkpoint.", proj_key
                )
                checkpoint.pop(proj_key, None)
                checkpoint.pop("projection.bias", None)

    # Drop any other shape-mismatched keys cleanly instead of crashing in
    # load_state_dict(..., strict=False)
    for k in list(checkpoint.keys()):
        if k in current_state_dict and (
            checkpoint[k].shape != current_state_dict[k].shape
        ):
            logging.warning(
                "Skipping shape-mismatched tensor %s: checkpoint %s vs "
                "model %s.",
                k,
                checkpoint[k].shape,
                current_state_dict[k].shape,
            )
            checkpoint.pop(k)

    missing_keys, unexpected_keys = model.load_state_dict(
        checkpoint,
        strict=False,
    )

    final_unexpected_keys = [
        k for k in unexpected_keys if "projection" not in k
    ]

    for key in missing_keys:
        if "projection" not in key:
            logging.warning("missing tensor: %s", key)

    for key in final_unexpected_keys:
        logging.warning("unexpected tensor: %s", key)


def save_checkpoint(model: torch.nn.Module, path: str):
    """Save ``model``'s unwrapped ``state_dict`` to ``path``.

    Automatically unwraps ``DataParallel`` and ``DistributedDataParallel``
    containers so saved checkpoints have clean key names without ``module.``.
    """
    if isinstance(model, (
        torch.nn.DataParallel,
        torch.nn.parallel.DistributedDataParallel,
    )):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    torch.save(state_dict, path)


def select_checkpoints_for_average(
    src_path: str,
    num: int,
    min_epoch: int = 0,
    max_epoch: int = 65536,
):
    """Find ``model_<epoch>.pt`` checkpoints in ``[min_epoch, max_epoch]``.

    Returns the last ``num`` checkpoint paths sorted by ascending epoch.
    """
    import os
    import re

    pattern = re.compile(r"^model_(\d+)\.pt$")
    candidates = []
    for fname in os.listdir(src_path):
        match = pattern.match(fname)
        if not match:
            continue
        epoch = int(match.group(1))
        if min_epoch <= epoch <= max_epoch:
            candidates.append((epoch, os.path.join(src_path, fname)))

    candidates.sort(key=lambda item: item[0])
    selected = [path for _, path in candidates[-num:]]
    if len(selected) != num:
        raise ValueError(
            f"Requested {num} checkpoints in [{min_epoch}, {max_epoch}] "
            f"under '{src_path}', but found {len(selected)}."
        )
    return selected


def average_state_dicts(path_list, transform_fn=None):
    """Average model state dicts while preserving integer buffer dtypes."""
    avg = None
    orig_dtypes = {}
    num = len(path_list)
    if num == 0:
        raise ValueError("path_list must be non-empty.")

    for path in path_list:
        states = torch.load(path, map_location="cpu", weights_only=False)
        if transform_fn is not None:
            states = transform_fn(states)
        elif isinstance(states, dict) and "model" in states and isinstance(
            states["model"], dict
        ):
            states = states["model"]
        elif isinstance(states, dict) and "state_dict" in states and isinstance(
            states["state_dict"], dict
        ):
            states = states["state_dict"]

        if avg is None:
            avg = {}
            for k, v in states.items():
                if isinstance(v, torch.Tensor):
                    orig_dtypes[k] = v.dtype
                    avg[k] = v.clone().to(
                        torch.float64 if not v.is_floating_point() else v.dtype
                    )
                else:
                    avg[k] = v
        else:
            for k in avg.keys():
                if isinstance(avg[k], torch.Tensor):
                    val = states[k]
                    if not orig_dtypes[k].is_floating_point:
                        avg[k] = avg[k] + val.to(torch.float64)
                    else:
                        avg[k] = avg[k] + val

    for k in avg.keys():
        if isinstance(avg[k], torch.Tensor):
            avg[k] = torch.true_divide(avg[k], num)
            if not orig_dtypes[k].is_floating_point:
                avg[k] = avg[k].round().to(orig_dtypes[k])
    return avg
