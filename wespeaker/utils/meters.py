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
"""Lightweight training meters replacing the unmaintained ``torchnet`` package.

Provides API-compatible ``AverageValueMeter`` and ``ClassErrorMeter`` classes
with zero external dependencies beyond NumPy/PyTorch, eliminating the legacy
``torchnet`` / ``visdom`` / ``pkg_resources`` / ``setuptools<81`` build chain.
"""

import math
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


class AverageValueMeter:
    """Tracks running mean and standard deviation using Welford's algorithm."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.sum = 0.0
        self.mean = float('nan')
        self.std = float('nan')
        self._m2 = 0.0

    def add(self, value: float, n: int = 1) -> None:
        val = float(value)
        if n <= 0:
            return
        self.sum += val * n
        for _ in range(n):
            self.n += 1
            if self.n == 1:
                self.mean = val
                self._m2 = 0.0
                self.std = float('inf')
            else:
                delta = val - self.mean
                self.mean += delta / self.n
                delta2 = val - self.mean
                self._m2 += delta * delta2
                self.std = math.sqrt(max(self._m2 / (self.n - 1), 0.0))

    def value(self) -> Tuple[float, float]:
        """Return ``(mean, std)`` matching ``torchnet.meter.AverageValueMeter``."""
        return self.mean, self.std


class ClassErrorMeter:
    """Computes top-k classification error or accuracy percentage."""

    def __init__(
        self,
        topk: Sequence[int] = (1, ),
        accuracy: bool = False,
    ) -> None:
        self.topk = sorted(int(k) for k in topk)
        self.accuracy = accuracy
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.sum = {k: 0 for k in self.topk}

    def add(
        self,
        output: Union[np.ndarray, torch.Tensor],
        target: Union[np.ndarray, torch.Tensor],
    ) -> None:
        if isinstance(output, torch.Tensor):
            output = output.detach().cpu().numpy()
        else:
            output = np.asarray(output)
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        else:
            target = np.asarray(target)

        if output.ndim == 1:
            output = output[np.newaxis, :]
        if target.ndim == 2:
            target = np.argmax(target, axis=1)
        target = target.reshape(-1)

        batch_size = output.shape[0]
        if batch_size == 0:
            return

        maxk = min(max(self.topk), output.shape[1])
        # Indices of top-maxk predictions per row
        topk_idx = np.argpartition(-output, maxk - 1, axis=1)[:, :maxk]
        row_indices = np.arange(batch_size)[:, np.newaxis]
        topk_vals = output[row_indices, topk_idx]
        order = np.argsort(-topk_vals, axis=1)
        topk_idx = topk_idx[row_indices, order]

        correct = topk_idx == target[:, np.newaxis]
        self.n += batch_size
        for k in self.topk:
            k_eff = min(k, output.shape[1])
            self.sum[k] += int(correct[:, :k_eff].any(axis=1).sum())

    def value(self, k: Optional[int] = None) -> Union[float, List[float]]:
        """Return accuracy (or error) percentage matching ``torchnet``."""
        if k is not None:
            if k not in self.sum:
                raise ValueError(f"k={k} was not requested in topk={self.topk}")
            if self.n == 0:
                return 0.0
            acc = 100.0 * self.sum[k] / self.n
            return acc if self.accuracy else 100.0 - acc
        return [self.value(ki) for ki in self.topk]
