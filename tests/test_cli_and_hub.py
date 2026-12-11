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
import warnings
import zipfile

import pytest
import torch
import yaml

from wespeaker.cli.hub import Hub, _safe_extract_tar, _safe_extract_zip
from wespeaker.cli.speaker import Speaker, load_model, load_model_local
from wespeaker.cli.utils import get_args
from wespeaker.models.speaker_model import get_speaker_model


def _create_dummy_model_dir(tmp_path):
    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    config = {
        "model": "XVEC",
        "model_args": {"feat_dim": 80, "embed_dim": 32},
        "dataset_args": {"frontend": "fbank"},
    }
    with open(model_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)
    model = get_speaker_model("XVEC")(feat_dim=80, embed_dim=32)
    torch.save(model.state_dict(), model_dir / "avg_model.pt")
    return str(model_dir)


def test_cli_diar_subseg_cmn_bool_parsing():
    args_default = get_args([])
    assert args_default.diar_subseg_cmn is True

    args_false = get_args(["--diar_subseg_cmn", "False"])
    assert args_false.diar_subseg_cmn is False

    args_zero = get_args(["--diar_subseg_cmn", "0"])
    assert args_zero.diar_subseg_cmn is False

    args_true = get_args(["--diar_subseg_cmn", "true"])
    assert args_true.diar_subseg_cmn is True


def test_hub_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported pretrained model"):
        Hub.get_model("nonexistent_lang")


def test_hub_safe_extract_tar_and_zip(tmp_path):
    # Test valid nested tar with directory + file entries (only_child=True)
    tar_path = tmp_path / "good.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        dir_info = tarfile.TarInfo("pkg/")
        dir_info.type = tarfile.DIRTYPE
        tf.addfile(dir_info)
        data = b"hello-tar"
        file_info = tarfile.TarInfo("pkg/config.yaml")
        file_info.size = len(data)
        tf.addfile(file_info, io.BytesIO(data))

    tar_dest = tmp_path / "tar_out"
    tar_dest.mkdir()
    _safe_extract_tar(str(tar_path), str(tar_dest), only_child=True)
    assert (tar_dest / "config.yaml").read_bytes() == b"hello-tar"

    # Test Tar Slip rejection
    evil_tar = tmp_path / "evil.tar"
    with tarfile.open(evil_tar, "w") as tf:
        data = b"pwned"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    evil_dest = tmp_path / "evil_tar_out"
    evil_dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        _safe_extract_tar(str(evil_tar), str(evil_dest), only_child=False)

    # Test valid zip with common top-level directory (only_child=True)
    zip_path = tmp_path / "good.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("model_bundle/", "")
        zf.writestr("model_bundle/avg_model.pt", b"weights")
        zf.writestr("model_bundle/config.yaml", b"model: XVEC\n")

    zip_dest = tmp_path / "zip_out"
    zip_dest.mkdir()
    _safe_extract_zip(str(zip_path), str(zip_dest), only_child=True)
    assert (zip_dest / "avg_model.pt").read_bytes() == b"weights"
    assert (zip_dest / "config.yaml").read_bytes() == b"model: XVEC\n"

    # Test Zip Slip rejection
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escape.txt", b"pwned")

    evil_zip_dest = tmp_path / "evil_zip_out"
    evil_zip_dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        _safe_extract_zip(str(evil_zip), str(evil_zip_dest), only_child=False)


def test_speaker_local_load_multichannel_and_lazy_vad(tmp_path):
    model_dir = _create_dummy_model_dir(tmp_path)

    # load_model_local works and emits DeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spk = load_model_local(model_dir)
    assert isinstance(spk, Speaker)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    # Silero VAD should NOT be loaded eagerly
    assert spk._vad is None

    # Stereo int16 audio works cleanly without crashing
    stereo_int16 = torch.randint(-1000, 1000, (2, 16000), dtype=torch.int16)
    emb = spk.extract_embedding_from_pcm(stereo_int16, 16000)
    assert emb.shape == (32,)
    assert torch.isfinite(emb).all()

    # Cosine similarity handles zero vector gracefully
    zero = torch.zeros(32)
    assert spk.cosine_similarity(zero, emb) == 0.5
    assert 0.0 <= spk.cosine_similarity(emb, emb) <= 1.0 + 1e-6

    # load_model works on local directory too
    spk2 = load_model(model_dir)
    assert isinstance(spk2, Speaker)
