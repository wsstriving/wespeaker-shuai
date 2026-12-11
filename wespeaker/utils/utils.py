# Copyright (c) 2022 Hongji Wang (jijijiang77@gmail.com)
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

"""General logging, configuration, seeding, and path utilities for WeSpeaker."""

import logging
import os
import random

import numpy as np
import torch
import yaml


def get_logger(outdir, fname):
    """Create or retrieve a file+stream logger scoped to ``outdir/fname``.

    Unlike ``logging.basicConfig()``, this isolates logger configuration so
    third-party libraries are not flooded and repeated calls do not attach
    duplicate handlers.

    Args:
        outdir: Directory in which to store the log file.
        fname: Log filename (e.g. ``'train.log'``).

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    formatter = logging.Formatter(
        "[ %(levelname)s : %(asctime)s ] - %(message)s")
    log_path = os.path.abspath(os.path.join(outdir, fname))
    logger = logging.getLogger(f"wespeaker.{log_path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        os.makedirs(outdir, exist_ok=True)
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)

        fh = logging.FileHandler(log_path)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


def parse_config_or_kwargs(config_file, **kwargs):
    """Parse a YAML config file and override keys with ``kwargs``.

    Args:
        config_file: Path to a YAML configuration file.
        **kwargs: Optional key/value overrides.
    """
    with open(config_file, 'r', encoding='utf-8') as con_read:
        yaml_config = yaml.safe_load(con_read) or {}
    return dict(yaml_config, **kwargs)


def validate_path(dir_name):
    """Create the parent directory for ``dir_name`` if it does not exist."""
    parent = os.path.dirname(dir_name)
    if parent:
        os.makedirs(parent, exist_ok=True)


def set_seed(seed=42):
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training runs."""
    np.random.seed(seed)
    random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


def spk2id(utt_spk_list):
    """Build a deterministic speaker-to-integer-ID mapping sorted by speaker name."""
    if not utt_spk_list:
        return {}
    _, spk_list = zip(*utt_spk_list)
    spk_list = sorted(set(spk_list))  # remove overlap and sort
    return {spk: i for i, spk in enumerate(spk_list)}
