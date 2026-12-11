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

import io
import tarfile

import numpy as np
import torch

from wespeaker.dataset.dataset_utils import apply_cmvn, spec_aug
from wespeaker.dataset.processor import tar_file_and_group
from wespeaker.utils import checkpoint as ckpt_utils
from wespeaker.utils import embedding_processing as ep
from wespeaker.utils import schedulers, score_metrics
from wespeaker.utils.plda.kaldi_utils import read_plda
from wespeaker.utils.plda.two_cov_plda import TwoCovPLDA
from wespeaker.utils.utils import get_logger, spk2id, validate_path


def test_spec_aug_preserves_gradients_for_trainable_frontends():
    x = torch.randn(2, 40, 80, requires_grad=True)
    y = spec_aug(x, num_t_mask=1, num_f_mask=1, max_t=5, max_f=4, prob=1.0)
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert (x.grad == 0).any() and (x.grad == 1).any()

    # apply_cmvn handles T == 1 with norm_var=True without NaN
    single = torch.randn(2, 1, 80)
    assert torch.isfinite(apply_cmvn(single, norm_mean=True, norm_var=True)).all()


def test_tar_file_and_group_skips_invalid_trailing_sample():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in [
            ("utt1.spk", b"spk1"),
            ("utt2.wav", b"not-a-valid-wav-file"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    buf.seek(0)
    samples = list(tar_file_and_group([{"src": "mem", "stream": buf}]))
    assert [s["key"] for s in samples] == ["utt1"]


def test_average_checkpoints_filters_epochs_and_preserves_int64_buffers(tmp_path):
    for ep_idx in (1, 2, 3, 4):
        sd = {
            "w": torch.tensor([float(ep_idx)], dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(ep_idx * 10, dtype=torch.int64),
        }
        torch.save(sd, tmp_path / f"model_{ep_idx}.pt")
    # Non-epoch checkpoints should be ignored safely
    torch.save({"w": torch.tensor([999.0])}, tmp_path / "avg_model.pt")
    torch.save({"w": torch.tensor([999.0])}, tmp_path / "best_model.pt")

    selected = ckpt_utils.select_checkpoints_for_average(
        str(tmp_path), num=2, min_epoch=2, max_epoch=3
    )
    assert len(selected) == 2
    assert selected[0].endswith("model_2.pt")
    assert selected[1].endswith("model_3.pt")

    avg = ckpt_utils.average_state_dicts(selected)
    assert avg["w"].item() == 2.5
    assert avg["bn.num_batches_tracked"].dtype == torch.int64
    assert avg["bn.num_batches_tracked"].item() == 25


def test_load_checkpoint_handles_shape_mismatch_gracefully(tmp_path):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 4)
            self.projection = torch.nn.Linear(4, 3, bias=False)

    model = TinyModel()
    # Save a checkpoint with 3x projection rows (LMFT) + mismatched linear shape
    ckpt_path = tmp_path / "ckpt.pt"
    ckpt = {
        "linear.weight": torch.randn(99, 8),
        "linear.bias": torch.randn(99),
        "projection.weight": torch.randn(9, 4),
    }
    torch.save(ckpt, ckpt_path)
    ckpt_utils.load_checkpoint(model, str(ckpt_path))
    assert torch.allclose(model.projection.weight, ckpt["projection.weight"][:3])


def test_schedulers_edge_cases():
    class DummyProj:
        def __init__(self):
            self.margin = 0.0

        def update(self, margin):
            self.margin = margin

    class DummyModel:
        projection = DummyProj()

    # increase_start_epoch == fix_start_epoch must not raise ZeroDivisionError
    ms = schedulers.MarginScheduler(
        model=DummyModel(),
        epoch_iter=10,
        increase_start_epoch=5,
        fix_start_epoch=5,
        initial_margin=0.0,
        final_margin=0.2,
        update_margin=True,
    )
    assert ms.get_increase_margin() == 0.2

    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=0.1)
    tri = schedulers.TriAngular2(
        opt,
        num_epochs=4,
        epoch_iter=10,
        initial_lr=0.1,
        final_lr=0.01,
        warm_from_zero=True,
    )
    assert tri.warm_from_zero is True


def test_score_metrics_numpy2_compatibility_and_tgt_label(tmp_path):
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    labels = np.array([1, 1, 1, 0, 0, 0])
    fnr, fpr = score_metrics.compute_pmiss_pfa(scores, labels)
    eer = score_metrics.compute_eer(fnr, fpr)
    assert 0.0 <= eer <= 1.0

    # Both 'target' and 'tgt' accepted by load_scores_and_labels
    score_file = tmp_path / "scores.txt"
    score_file.write_text(
        "e1 t1 0.9 target\ne2 t2 0.8 tgt\ne3 t3 0.1 nontarget\n",
        encoding="utf-8",
    )
    s, lbl = score_metrics.load_scores_and_labels(str(score_file))
    assert list(lbl) == [True, True, False]
    assert np.allclose(s, [0.9, 0.8, 0.1])


def test_embedding_processing_whitening_and_length_norm():
    chain = ep.EmbeddingProcessingChain(chain="whitening | length-norm")
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float64)
    out = chain(x)
    assert out.shape == (2, 2)
    assert np.isfinite(out).all()
    assert np.isclose(np.linalg.norm(out[0]), 1.0)


def test_plda_ascii_read_and_save_load(tmp_path):
    # Test ASCII Kaldi PLDA parsing (previously crashed with bytes.strip(str))
    ascii_plda = (
        b"<Plda>  [ 0.1 0.2 ]\n"
        b" [\n  1.0 0.0 \n  0.0 1.0 ]\n"
        b" [ 0.5 0.3 ]\n"
        b"</Plda> "
    )
    mu, tr, psi = read_plda(io.BytesIO(ascii_plda))
    assert np.allclose(mu, [0.1, 0.2])
    assert tr.shape == (2, 2)
    assert np.allclose(psi, [0.5, 0.3])

    # Test TwoCovPLDA HDF5 save/load round-trip (fixed maxshape=(None,))
    plda = TwoCovPLDA(embed_dim=4, normalize_length=True)
    plda.mu = np.array([1.0, 2.0, 3.0, 4.0])
    plda.transform = np.eye(4)
    plda.psi = np.array([0.5, 0.4, 0.3, 0.2])
    plda.offset = -plda.mu
    h5_path = tmp_path / "plda.h5"
    plda.save_model(str(h5_path))
    loaded = TwoCovPLDA.load_model(str(h5_path))
    assert loaded.dim == 4
    assert loaded.normalize_length is True
    assert np.allclose(loaded.mu, plda.mu)


def test_utils_logger_and_helpers(tmp_path):
    log1 = get_logger(str(tmp_path), "run.log")
    n_handlers = len(log1.handlers)
    log2 = get_logger(str(tmp_path), "run.log")
    assert log1 is log2
    assert len(log2.handlers) == n_handlers  # No duplicate handler leak

    nested = tmp_path / "a" / "b" / "file.txt"
    validate_path(str(nested))
    assert nested.parent.is_dir()
    assert spk2id([("u1", "s2"), ("u2", "s1")]) == {"s1": 0, "s2": 1}


def test_builtin_meters_match_torchnet_semantics():
    from wespeaker.utils.meters import AverageValueMeter, ClassErrorMeter

    avg = AverageValueMeter()
    for v in (1.0, 2.0, 3.0):
        avg.add(v)
    mean, std = avg.value()
    assert np.isclose(mean, 2.0)
    assert np.isclose(std, 1.0)

    acc = ClassErrorMeter(topk=(1, 2), accuracy=True)
    logits = np.array([[0.1, 0.9, 0.0], [0.8, 0.2, 0.0], [0.2, 0.3, 0.5]])
    targets = np.array([1, 1, 2])  # top1: 2/3 correct, top2: 3/3 correct
    acc.add(logits, targets)
    top1, top2 = acc.value()
    assert np.isclose(top1, 200.0 / 3.0)
    assert np.isclose(top2, 100.0)
