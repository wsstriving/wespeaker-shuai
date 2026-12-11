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

import os
from pathlib import Path
import subprocess
import sys

import pytest
from setuptools import find_packages

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_find_packages_discovers_all_subpackages():
    pkgs = set(find_packages(where=str(REPO_ROOT), include=["wespeaker*"]))
    expected = {
        "wespeaker",
        "wespeaker.bin",
        "wespeaker.cli",
        "wespeaker.dataset",
        "wespeaker.diar",
        "wespeaker.frontend",
        "wespeaker.models",
        "wespeaker.ssl",
        "wespeaker.ssl.bin",
        "wespeaker.ssl.dataset",
        "wespeaker.ssl.models",
        "wespeaker.ssl.utils",
        "wespeaker.utils",
        "wespeaker.utils.plda",
    }
    assert expected.issubset(pkgs), f"Missing subpackages: {expected - pkgs}"


def test_import_wespeaker_has_no_thread_env_side_effects():
    env = os.environ.copy()
    env.pop("OMP_NUM_THREADS", None)
    env.pop("OPENBLAS_NUM_THREADS", None)
    env.pop("MKL_NUM_THREADS", None)
    env["PYTHONPATH"] = str(REPO_ROOT)

    code = (
        "import os, wespeaker; "
        "assert 'OMP_NUM_THREADS' not in os.environ; "
        "assert 'OPENBLAS_NUM_THREADS' not in os.environ; "
        "assert 'MKL_NUM_THREADS' not in os.environ; "
        "assert wespeaker.__version__"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_public_exports_and_version():
    import wespeaker

    assert isinstance(wespeaker.__version__, str)
    assert len(wespeaker.__version__.split(".")) >= 2
    for sym in ("load_model", "load_model_pt", "load_model_local"):
        assert hasattr(wespeaker, sym)


def test_lazy_frontend_dict_preserves_interface():
    from wespeaker.frontend import frontend_class_dict, get_frontend

    assert set(frontend_class_dict.keys()) == {
        "fbank",
        "s3prl",
        "whisper_encoder",
        "w2vbert",
        "tfmel",
    }
    assert frontend_class_dict["fbank"] is None
    assert get_frontend("fbank") is None
    assert "tfmel" in frontend_class_dict
    with pytest.raises(KeyError):
        _ = frontend_class_dict["nonexistent_frontend"]
