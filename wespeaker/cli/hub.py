# Copyright (c) 2022  Mddct(hamddct@gmail.com)
#               2023  Binbin Zhang(binbzha@qq.com)
#               2024  Shuai Wang(wsstriving@gmail.com)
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

"""Pretrained model registry and safe archive downloader for WeSpeaker CLI."""

import logging
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

import requests
import tqdm

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 60
_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_MODELSCOPE_RESOLVE_BASE = (
    "https://www.modelscope.cn/datasets/wenet/"
    "wespeaker_pretrained_models/resolve/master"
)
_MODELSCOPE_TREE_URL = (
    "https://modelscope.cn/api/v1/datasets/wenet/"
    "wespeaker_pretrained_models/oss/tree"
)


def _safe_join(dest: str, rel_path: str) -> str:
    """Resolve ``rel_path`` under ``dest`` and block path traversal."""
    dest_abs = os.path.abspath(dest)
    target_abs = os.path.abspath(os.path.join(dest_abs, rel_path))
    if os.path.commonpath([dest_abs, target_abs]) != dest_abs:
        raise ValueError(
            f"Unsafe archive member path '{rel_path}' escapes destination "
            f"'{dest_abs}'."
        )
    return target_abs


def _safe_extract_tar(archive_path: str, dest: str, only_child: bool) -> None:
    """Safely extract a tar/tar.gz archive using constant-memory streaming."""
    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        if not only_child:
            for member in members:
                if member.issym() or member.islnk():
                    raise ValueError(
                        f"Refusing to extract link member '{member.name}'."
                    )
                target = _safe_join(dest, member.name)
                if member.isdir():
                    os.makedirs(target, exist_ok=True)
                elif member.isfile():
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    src = tar.extractfile(member)
                    if src is not None:
                        with src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        else:
            for member in members:
                if not member.isfile():
                    continue
                if "/" not in member.name:
                    continue
                filename = os.path.basename(member.name)
                if not filename:
                    continue
                target = _safe_join(dest, filename)
                src = tar.extractfile(member)
                if src is not None:
                    with src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)


def _safe_extract_zip(archive_path: str, dest: str, only_child: bool) -> None:
    """Safely extract a zip archive using constant-memory streaming."""
    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        infos = zip_ref.infolist()
        if not infos:
            return
        if not only_child:
            for info in infos:
                target = _safe_join(dest, info.filename)
                if info.is_dir():
                    os.makedirs(target, exist_ok=True)
                else:
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with zip_ref.open(info, "r") as src, open(
                        target, "wb"
                    ) as dst:
                        shutil.copyfileobj(src, dst)
        else:
            file_infos = [i for i in infos if not i.is_dir()]
            if not file_infos:
                return
            common_prefix = ""
            names = [i.filename for i in file_infos]
            if all("/" in n for n in names):
                first_parts = {n.split("/", 1)[0] for n in names}
                if len(first_parts) == 1:
                    common_prefix = next(iter(first_parts)) + "/"
            for info in file_infos:
                rel = info.filename
                if common_prefix and rel.startswith(common_prefix):
                    rel = rel[len(common_prefix):]
                filename = os.path.basename(rel)
                if not filename:
                    continue
                target = _safe_join(dest, filename)
                with zip_ref.open(info, "r") as src, open(
                    target, "wb"
                ) as dst:
                    shutil.copyfileobj(src, dst)


def download(url: str, dest: str, only_child: bool = True) -> None:
    """Download an archive from ``url`` and extract it safely into ``dest``."""
    if not os.path.isdir(dest):
        raise FileNotFoundError(
            f"Destination directory does not exist: '{dest}'"
        )
    logger.info("Downloading %s to %s", url, dest)

    archive_name = url.split("?", 1)[0].rsplit("/", 1)[-1] or "model_archive"
    fd, tmp_archive = tempfile.mkstemp(
        prefix=".wespeaker_dl_", suffix="_" + archive_name, dir=dest
    )
    os.close(fd)
    try:
        with requests.get(
            url, stream=True, timeout=_DEFAULT_TIMEOUT
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0)) or None
            with tqdm.tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                miniters=1,
                desc=archive_name,
            ) as progress, open(tmp_archive, "wb") as out_f:
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    if chunk:
                        out_f.write(chunk)
                        progress.update(len(chunk))

        if archive_name.endswith((".tar.gz", ".tgz", ".tar")):
            _safe_extract_tar(tmp_archive, dest, only_child=only_child)
        elif archive_name.endswith(".zip"):
            _safe_extract_zip(tmp_archive, dest, only_child=only_child)
        else:
            shutil.move(tmp_archive, _safe_join(dest, archive_name))
            tmp_archive = ""
    finally:
        if tmp_archive and os.path.exists(tmp_archive):
            os.remove(tmp_archive)


class Hub(object):
    """Registry and local cache manager for official pretrained models.

    Models are downloaded from ModelScope and cached under
    ``$WESPEAKER_HOME/<model_key>/`` (default ``~/.wespeaker/<model_key>/``).
    """

    Assets = {
        "chinese": "cnceleb_resnet34.tar.gz",
        "english": "voxceleb_resnet221_LM.tar.gz",
        "campplus": "campplus_cn_common_200k.tar.gz",
        "eres2net": "eres2net_cn_commom_200k.tar.gz",
        "vblinkp": "voxblink2_samresnet34.zip",
        "vblinkf": "voxblink2_samresnet34_ft.zip",
        "w2vbert2_mfa": (
            "voxceleb_voxblink2_w2v_bert2_lora_adapterMFA_lm.tar.gz"
        ),
    }

    def __init__(self) -> None:
        pass

    @staticmethod
    def get_model(lang: str) -> str:
        """Return the local cache directory for a Hub model, downloading if needed.

        Args:
            lang: Registered Hub model key (see :attr:`Hub.Assets`).

        Returns:
            Path to the directory containing ``avg_model.pt`` and ``config.yaml``.

        Raises:
            ValueError: If ``lang`` is not a supported Hub asset key.
            RuntimeError: If the ModelScope API response is malformed or
                missing the requested archive.
        """
        if lang not in Hub.Assets:
            raise ValueError(
                f"Unsupported pretrained model '{lang}'. "
                f"Available models: {sorted(Hub.Assets.keys())}"
            )
        model = Hub.Assets[lang]
        wespeaker_home = os.environ.get("WESPEAKER_HOME") or str(
            Path.home() / ".wespeaker"
        )
        model_dir = os.path.join(wespeaker_home, lang)
        os.makedirs(model_dir, exist_ok=True)
        if {"avg_model.pt", "config.yaml"}.issubset(set(os.listdir(model_dir))):
            return model_dir

        direct_url = f"{_MODELSCOPE_RESOLVE_BASE}/{model}"
        try:
            download(direct_url, model_dir)
            return model_dir
        except requests.RequestException as exc:
            logger.warning(
                "Direct ModelScope download failed (%s); falling back to "
                "legacy tree API.",
                exc,
            )

        response = requests.get(_MODELSCOPE_TREE_URL, timeout=_DEFAULT_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
        data_list = payload.get("Data")
        if not isinstance(data_list, list):
            raise RuntimeError(
                f"Unexpected ModelScope API response format: {payload}"
            )
        model_info = next(
            (item for item in data_list if item.get("Key") == model),
            None,
        )
        if model_info is None or "Url" not in model_info:
            raise RuntimeError(
                f"Model archive '{model}' not found in ModelScope registry."
            )
        download(model_info["Url"], model_dir)
        return model_dir
