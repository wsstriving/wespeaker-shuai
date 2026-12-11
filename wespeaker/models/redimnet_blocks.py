# Copyright (c) 2024 https://github.com/IDRnD/ReDimNet
#               2024 Shuai Wang (wsstriving@gmail.com)
#               2026 Bosen Xu (2332974001@qq.com)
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
"""Shared neural building blocks for ReDimNet and ReDimNet2.

All submodule attribute names (including ``fwSEBlock.exitation``) are preserved
verbatim so pretrained checkpoints remain 100% compatible.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ConvNd = {1: nn.Conv1d, 2: nn.Conv2d}
BatchNormNd = {1: nn.BatchNorm1d, 2: nn.BatchNorm2d}


class to1d(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, c, f, t = x.size()
        return x.permute((0, 2, 1, 3)).reshape((bs, c * f, t))


class NewGELUActivation(nn.Module):

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return (0.5 * input * (1.0 + torch.tanh(
            math.sqrt(2.0 / math.pi) *
            (input + 0.044715 * torch.pow(input, 3.0)))))


class GELUActivation(nn.Module):

    def __init__(self, use_gelu_python: bool = False):
        super().__init__()
        self.act = F.gelu if not use_gelu_python else self._gelu_python

    def _gelu_python(self, input: torch.Tensor) -> torch.Tensor:
        return input * 0.5 * (1.0 + torch.erf(input / math.sqrt(2.0)))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.act(input)


class FastGELUActivation(nn.Module):

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return 0.5 * input * (1.0 + torch.tanh(
            input * 0.7978845608 * (1.0 + 0.044715 * input * input)))


class QuickGELUActivation(nn.Module):

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * torch.sigmoid(1.702 * input)


ACT2CLS = {
    "gelu": GELUActivation,
    "gelu_new": NewGELUActivation,
    "gelu_fast": FastGELUActivation,
    "quick_gelu": QuickGELUActivation,
    "linear": nn.Identity,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
}
ACT2FN = {k: v() if isinstance(v, type) else v for k, v in ACT2CLS.items()}


class LayerNorm(nn.Module):
    """LayerNorm supporting ``channels_last`` and ``channels_first`` layouts."""

    def __init__(self, C, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(C))
        self.bias = nn.Parameter(torch.zeros(C))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ("channels_last", "channels_first"):
            raise ValueError(
                f"Unsupported data_format '{self.data_format}'; expected "
                "'channels_last' or 'channels_first'."
            )
        self.C = (C, )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.C, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)

        w = self.weight
        b = self.bias
        for _ in range(x.ndim - 2):
            w = w.unsqueeze(-1)
            b = b.unsqueeze(-1)
        return w * x + b

    def extra_repr(self) -> str:
        return (
            f"C={self.C}, data_format={self.data_format}, eps={self.eps}"
        )


class PosEncConv(nn.Module):

    def __init__(self, C, ks, groups=None):
        super().__init__()
        if ks % 2 != 1:
            raise ValueError(f"Kernel size ks must be odd, got {ks}.")
        self.conv = nn.Conv1d(
            C,
            C,
            ks,
            padding=ks // 2,
            groups=C if groups is None else groups,
        )
        self.norm = LayerNorm(C, eps=1e-6, data_format="channels_first")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.norm(self.conv(x))


class fwSEBlock(nn.Module):
    """Frequency-wise Squeeze-and-Excitation block.

    Note: ``self.exitation`` preserves the original attribute spelling used in
    released ReDimNet/ReDimNet2 checkpoints.
    """

    def __init__(self, num_freq, num_feats=64):
        super().__init__()
        self.squeeze = nn.Linear(num_freq, num_feats)
        self.exitation = nn.Linear(num_feats, num_freq)
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # [bs, C, F, T]
        x = torch.mean(inputs, dim=[1, 3])
        x = self.squeeze(x)
        x = self.activation(x)
        x = self.exitation(x)
        x = torch.sigmoid(x)
        x = x[:, None, :, None]
        return inputs * x


class ResBasicBlock(nn.Module):

    def __init__(
        self,
        in_planes,
        planes,
        num_freq,
        stride=1,
        se_channels=64,
        group_divisor=4,
        use_fwSE=False,
        Gdiv=None,
    ):
        super().__init__()
        gdiv = Gdiv if Gdiv is not None else group_divisor
        self.conv1 = nn.Conv2d(
            in_planes,
            in_planes if gdiv is not None else planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
            groups=in_planes // gdiv if gdiv is not None else 1,
        )
        if gdiv is not None:
            self.conv1pw = nn.Conv2d(in_planes, planes, 1)
        else:
            self.conv1pw = nn.Identity()

        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            padding=1,
            bias=False,
            groups=planes // gdiv if gdiv is not None else 1,
        )
        if gdiv is not None:
            self.conv2pw = nn.Conv2d(planes, planes, 1)
        else:
            self.conv2pw = nn.Identity()

        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        if use_fwSE:
            self.se = fwSEBlock(num_freq, se_channels)
        else:
            self.se = nn.Identity()

        if planes != in_planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1pw(self.conv1(x))
        out = self.relu(out)
        out = self.bn1(out)
        out = self.conv2pw(self.conv2(out))
        out = self.bn2(out)
        out = self.se(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out


class ConvNeXtLikeBlock(nn.Module):

    def __init__(
        self,
        C,
        dim=2,
        kernel_sizes=None,
        group_divisor=1,
        padding="same",
        activation="gelu",
        Gdiv=None,
    ):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = ((3, 3), )
        gdiv = Gdiv if Gdiv is not None else group_divisor
        self.dwconvs = nn.ModuleList(modules=[
            ConvNd[dim](
                C,
                C,
                kernel_size=ks,
                padding=padding,
                groups=C // gdiv if gdiv is not None else 1,
            ) for ks in kernel_sizes
        ])
        self.norm = BatchNormNd[dim](C * len(kernel_sizes))
        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation '{activation}'.")
        self.pwconv1 = ConvNd[dim](C * len(kernel_sizes), C, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        x = torch.cat([dwconv(x) for dwconv in self.dwconvs], dim=1)
        x = self.act(self.norm(x))
        x = self.pwconv1(x)
        return skip + x


class MultiHeadAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need'."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads

        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got "
                f"`embed_dim`: {self.embed_dim} and `num_heads`: {num_heads})."
            )
        self.scaling = self.head_dim**-0.5

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Input shape: Batch x Time x Channel."""
        bsz, tgt_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states) * self.scaling
        key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
        value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(
            *proj_shape
        )
        key_states = key_states.view(*proj_shape)
        value_states = value_states.view(*proj_shape)

        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_probs = F.dropout(
            attn_weights, p=self.dropout, training=self.training
        )

        attn_output = torch.bmm(attn_probs, value_states)
        attn_output = attn_output.view(
            bsz, self.num_heads, tgt_len, self.head_dim
        )
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)
        return self.out_proj(attn_output)


class FeedForward(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "gelu_new",
        activation_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
    ):
        super().__init__()
        self.intermediate_dropout = nn.Dropout(activation_dropout)
        self.intermediate_dense = nn.Linear(hidden_size, intermediate_size)
        self.intermediate_act_fn = ACT2FN.get(hidden_act, GELUActivation())
        self.output_dense = nn.Linear(intermediate_size, hidden_size)
        self.output_dropout = nn.Dropout(hidden_dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.intermediate_dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        hidden_states = self.intermediate_dropout(hidden_states)
        hidden_states = self.output_dense(hidden_states)
        hidden_states = self.output_dropout(hidden_states)
        return hidden_states


class TransformerEncoderLayer(nn.Module):

    def __init__(
        self,
        n_state: int,
        n_mlp: int,
        n_head: int,
        channel_last: bool = False,
        act: str = "gelu_new",
        act_do: float = 0.0,
        att_do: float = 0.0,
        hid_do: float = 0.0,
        ln_eps: float = 1e-6,
    ):
        super().__init__()
        self.channel_last = channel_last
        self.attention = MultiHeadAttention(
            embed_dim=n_state, num_heads=n_head, dropout=att_do
        )
        self.layer_norm = nn.LayerNorm(n_state, eps=ln_eps)
        self.feed_forward = FeedForward(
            hidden_size=n_state,
            intermediate_size=n_mlp,
            hidden_act=act,
            activation_dropout=act_do,
            hidden_dropout=hid_do,
        )
        self.final_layer_norm = nn.LayerNorm(n_state, eps=ln_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.channel_last:
            hidden_states = hidden_states.permute(0, 2, 1)
        attn_residual = hidden_states
        hidden_states = self.attention(hidden_states)
        hidden_states = attn_residual + hidden_states
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = hidden_states + self.feed_forward(hidden_states)
        hidden_states = self.final_layer_norm(hidden_states)
        outputs = hidden_states
        if not self.channel_last:
            outputs = outputs.permute(0, 2, 1)
        return outputs
