# Copyright (c) 2024 Hongji Wang (jijijiang77@gmail.com)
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

from collections.abc import Mapping
import importlib
from typing import Any, Dict, Iterator, Optional, Tuple

_FRONTEND_SPECS: Dict[str, Optional[Tuple[str, str, str]]] = {
    'fbank': None,
    's3prl': ('wespeaker.frontend.s3prl', 'S3prlFrontend', 's3prl'),
    'whisper_encoder': (
        'wespeaker.frontend.whisper_encoder',
        'whisper_encoder',
        'openai-whisper',
    ),
    'w2vbert': (
        'wespeaker.frontend.w2vbert',
        'W2VBertFrontend',
        'transformers peft',
    ),
    'tfmel': ('wespeaker.frontend.tfmel', 'TFMelFrontend', 'scipy'),
}


def _load_frontend_class(name: str) -> Any:
    if name not in _FRONTEND_SPECS:
        raise KeyError(
            f"Unknown frontend '{name}'. Available frontends: "
            f"{sorted(_FRONTEND_SPECS.keys())}"
        )
    spec = _FRONTEND_SPECS[name]
    if spec is None:
        return None
    module_name, attr_name, install_hint = spec
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Frontend '{name}' requires optional dependencies "
            f"({install_hint}). Install them with: pip install {install_hint}"
        ) from exc
    return getattr(module, attr_name)


class LazyFrontendDict(Mapping):
    """Mapping that resolves frontend classes lazily on first access.

    Preserves ``frontend_class_dict[name]`` semantics while avoiding eager
    imports of heavy optional dependencies (s3prl, whisper, transformers, etc.)
    when only ``fbank`` or another frontend is used.
    """

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        if key not in _FRONTEND_SPECS:
            raise KeyError(key)
        if key not in self._cache:
            self._cache[key] = _load_frontend_class(key)
        return self._cache[key]

    def __iter__(self) -> Iterator[str]:
        return iter(_FRONTEND_SPECS)

    def __len__(self) -> int:
        return len(_FRONTEND_SPECS)

    def __contains__(self, key: object) -> bool:
        return key in _FRONTEND_SPECS

    def __repr__(self) -> str:
        return f"LazyFrontendDict({list(_FRONTEND_SPECS.keys())})"


frontend_class_dict = LazyFrontendDict()


def get_frontend(name: str) -> Any:
    """Return the frontend class registered under ``name`` (or ``None``)."""
    return frontend_class_dict[name]


_EXPORTED_CLASSES = {
    'S3prlFrontend': 's3prl',
    'whisper_encoder': 'whisper_encoder',
    'W2VBertFrontend': 'w2vbert',
    'TFMelFrontend': 'tfmel',
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTED_CLASSES:
        return frontend_class_dict[_EXPORTED_CLASSES[name]]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = ['frontend_class_dict', 'get_frontend']
