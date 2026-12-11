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

import pytest
import torch

from wespeaker.models import pooling_layers, projections
from wespeaker.models.speaker_model import (
    extract_embedding_from_outputs,
    get_speaker_model,
    register_speaker_model,
)


@pytest.mark.parametrize(
    "model_name,kwargs,in_shape",
    [
        ("XVEC", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        (
            "ECAPA_TDNN_GLOB_c512",
            {"feat_dim": 80, "embed_dim": 64},
            (2, 100, 80),
        ),
        ("ResNet34", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        ("Res2Net34_Base", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        ("ERes2Net34_Base", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        ("CAMPPlus", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        ("REPVGG_TINY_A0", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        ("SimAM_ResNet34_ASP", {"embed_dim": 64}, (2, 100, 80)),
        ("ReDimNetB0", {"feat_dim": 72, "embed_dim": 64}, (2, 100, 72)),
        ("ReDimNet2B0", {"feat_dim": 72, "embed_dim": 64}, (2, 72, 100)),
        (
            "XI_VEC_ECAPA_TDNN_c512",
            {"feat_dim": 80, "embed_dim": 64},
            (2, 100, 80),
        ),
        ("U_CUBE_XI_ResNet34", {"feat_dim": 80, "embed_dim": 64}, (2, 100, 80)),
        (
            "U_CUBE_XI_ECAPA_TDNN_GLOB_c512",
            {"feat_dim": 80, "embed_dim": 64},
            (2, 100, 80),
        ),
    ],
)
def test_speaker_model_registry_and_forward(model_name, kwargs, in_shape):
    builder = get_speaker_model(model_name)
    model = builder(**kwargs)
    model.eval()
    x = torch.randn(*in_shape)
    with torch.no_grad():
        out = model(x)
    emb = extract_embedding_from_outputs(out)
    assert emb.shape == (in_shape[0], kwargs["embed_dim"])
    assert torch.isfinite(emb).all()


def test_unknown_speaker_model_raises_value_error():
    with pytest.raises(ValueError, match="Unknown speaker model"):
        get_speaker_model("TotallyUnknownModel_XYZ")


def test_whisper_pmfa_capitalized_alias():
    cls_lower = get_speaker_model("whisper_PMFA_large_v2")
    cls_upper = get_speaker_model("Whisper_PMFA_large_v2")
    assert cls_lower is cls_upper


def test_custom_model_registration():
    class DummyModel(torch.nn.Module):
        def __init__(self, embed_dim=16):
            super().__init__()
            self.fc = torch.nn.Linear(8, embed_dim)

        def forward(self, x):
            return self.fc(x.mean(dim=1))

    register_speaker_model("_TestCustomModel", DummyModel)
    assert get_speaker_model("_TestCustomModel") is DummyModel


def test_u_cube_xi_two_emb_layer_and_variance_equivalence():
    from wespeaker.models.u_cube_xi import (
        U_CUBE_XI_ResNet34,
        _propagate_diag_var_linear,
    )

    # Verify O(B*D_in*D_out) formula matches dense W diag(v) W^T diagonal
    linear = torch.nn.Linear(32, 16)
    var_diag = torch.rand(4, 32)
    fast = _propagate_diag_var_linear(var_diag, linear)
    dense = torch.diagonal(
        torch.matmul(
            linear.weight,
            torch.matmul(torch.diag_embed(var_diag), linear.weight.T),
        ),
        dim1=-2,
        dim2=-1,
    )
    assert torch.allclose(fast, dense, atol=1e-5)

    # Verify two_emb_layer=True (affine=False BatchNorm1d) does not crash
    model = U_CUBE_XI_ResNet34(
        feat_dim=80, embed_dim=64, two_emb_layer=True
    ).eval()
    with torch.no_grad():
        emb_a, var_out, emb_b = model(torch.randn(2, 60, 80))
    assert emb_a.shape == (2, 64)
    assert emb_b.shape == (2, 64)
    assert var_out.shape == (2, 64)
    assert torch.isfinite(var_out).all()


def test_pooling_layers_single_frame_and_asp_protocol():
    x = torch.randn(2, 16, 1)  # T == 1 edge case
    for cls in (pooling_layers.TAP, pooling_layers.TSDP, pooling_layers.TSTP):
        out = cls(in_dim=16)(x)
        assert torch.isfinite(out).all()

    astp = pooling_layers.ASTP(in_dim=16, global_context_att=True)
    assert torch.isfinite(astp(x)).all()

    asp = pooling_layers.ASP(input_dim=16)
    assert asp.get_out_dim() == 32
    assert asp(torch.randn(2, 10, 16)).shape == (2, 32)


def test_projections_numerical_stability_and_validation():
    # Unknown projection raises ValueError instead of silent Linear fallback
    with pytest.raises(ValueError, match="Unsupported project_type"):
        projections.get_projection(
            {"project_type": "typo_margin", "embed_dim": 16, "num_class": 5}
        )

    # Explicit softmax maps to Linear
    lin = projections.get_projection(
        {"project_type": "softmax", "embed_dim": 16, "num_class": 5}
    )
    assert isinstance(lin, projections.Linear)

    # ArcMarginProduct gradient must stay finite even when input == weight (cos == 1)
    arc = projections.ArcMarginProduct(16, 5, scale=32.0, margin=0.2)
    x = arc.weight[:2].detach().clone().requires_grad_(True)
    y = torch.tensor([0, 1])
    out = arc(x, y)
    out.sum().backward()
    assert torch.isfinite(x.grad).all()

    # SphereFace2 must not overflow for large scale
    sf2 = projections.SphereFace2(16, 5, scale=100.0, margin=0.2, margin_type="A")
    out, loss = sf2(torch.randn(4, 16), torch.tensor([0, 1, 2, 3]))
    assert torch.isfinite(out).all() and torch.isfinite(loss)

    # HyperbolicAMSoftmax respects curvature != 1.0 and matches pairwise distance
    ham = projections.HyperbolicAMSoftmax(16, 5, scale=10.0, margin=0.2,
                                          curvature=0.5)
    x_in = torch.randn(3, 16)
    labels = torch.tensor([0, 1, 2])
    logits = ham(x_in, labels)
    assert logits.shape == (3, 5)
    assert torch.isfinite(logits).all()

    # Cross-check forward against poincare_distance
    xh = ham.proj_to_ball(x_in)
    wh = ham.proj_to_ball(ham.weight)
    d00 = ham.poincare_distance(xh[0:1], wh[0:1]).item()
    expected_logit_00 = -ham.scale * (d00 + ham.margin)
    assert abs(logits[0, 0].item() - expected_logit_00) < 1e-4


def test_redimnet_shared_blocks_preserve_exitation_key():
    from wespeaker.models.redimnet import fwSEBlock as fwSE1
    from wespeaker.models.redimnet2 import fwSEBlock as fwSE2

    assert fwSE1 is fwSE2
    block = fwSE1(num_freq=18, num_feats=8)
    assert "exitation.weight" in block.state_dict()
    assert "squeeze.weight" in block.state_dict()
