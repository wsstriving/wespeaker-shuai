# Copyright (c) 2023-2024 WeSpeaker Contributors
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

from wespeaker._version import __version__

__all__ = [
    "__version__",
    "load_model",
    "load_model_pt",
    "load_model_local",
]

_LAZY_EXPORTS = {
    "load_model": "wespeaker.cli.speaker",
    "load_model_pt": "wespeaker.cli.speaker",
    "load_model_local": "wespeaker.cli.speaker",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib
        module = importlib.import_module(_LAZY_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
