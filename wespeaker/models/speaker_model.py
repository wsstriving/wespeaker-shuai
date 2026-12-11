# Copyright (c) 2022 Hongji Wang (jijijiang77@gmail.com)
#               2024 Shuai Wang (wsstriving@gmail.com)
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

import importlib
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Ordered prefix -> module path table. More specific prefixes come first
# (e.g. "ReDimNet2" before "ReDimNet", "U_CUBE_XI" before "ECAPA_TDNN").
_PREFIX_MODULES: Tuple[Tuple[str, str], ...] = (
    ("U_CUBE_XI", "wespeaker.models.u_cube_xi"),
    ("XVEC", "wespeaker.models.tdnn"),
    ("ECAPA_TDNN", "wespeaker.models.ecapa_tdnn"),
    ("ResNet", "wespeaker.models.resnet"),
    ("REPVGG", "wespeaker.models.repvgg"),
    ("CAMPPlus", "wespeaker.models.campplus"),
    ("ERes2Net", "wespeaker.models.eres2net"),
    ("Res2Net", "wespeaker.models.res2net"),
    ("Gemini", "wespeaker.models.gemini_dfresnet"),
    ("whisper_PMFA", "wespeaker.models.whisper_PMFA"),
    ("ReDimNet2", "wespeaker.models.redimnet2"),
    ("ReDimNet", "wespeaker.models.redimnet"),
    ("SimAM_ResNet", "wespeaker.models.samresnet"),
    ("XI_VEC", "wespeaker.models.xi_vector"),
    ("W2VBert_Adapter_MFA", "wespeaker.models.w2vbert_adapter_mfa"),
)

# Backwards-compatible aliases (e.g. config capitalization mismatches)
_EXACT_ALIASES: Dict[str, Tuple[str, str]] = {
    "Whisper_PMFA_large_v2": (
        "wespeaker.models.whisper_PMFA",
        "whisper_PMFA_large_v2",
    ),
    "Whisper_PMFA": (
        "wespeaker.models.whisper_PMFA",
        "whisper_PMFA",
    ),
}

_CUSTOM_REGISTRY: Dict[str, Callable[..., Any]] = {}


def register_speaker_model(
    name: str,
    builder: Optional[Callable[..., Any]] = None,
) -> Callable[..., Any]:
    """Register a custom speaker model class or factory under ``name``."""
    if builder is not None:
        _CUSTOM_REGISTRY[name] = builder
        return builder

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _CUSTOM_REGISTRY[name] = fn
        return fn

    return _decorator


def list_speaker_model_prefixes() -> List[str]:
    """Return all built-in model name prefixes and custom registered names."""
    return [prefix for prefix, _ in _PREFIX_MODULES] + sorted(
        _CUSTOM_REGISTRY.keys()
    )


def get_speaker_model(model_name: str) -> Callable[..., Any]:
    """Resolve a speaker model class or factory function lazily by name.

    Raises:
        ValueError: If ``model_name`` is unknown or does not exist in its
            corresponding model module.
    """
    if model_name in _CUSTOM_REGISTRY:
        return _CUSTOM_REGISTRY[model_name]

    if model_name in _EXACT_ALIASES:
        module_path, attr_name = _EXACT_ALIASES[model_name]
        module = importlib.import_module(module_path)
        return getattr(module, attr_name)

    for prefix, module_path in _PREFIX_MODULES:
        if model_name.startswith(prefix):
            module = importlib.import_module(module_path)
            if not hasattr(module, model_name):
                raise ValueError(
                    f"Speaker model '{model_name}' not found in "
                    f"'{module_path}'."
                )
            return getattr(module, model_name)

    raise ValueError(
        f"Unknown speaker model '{model_name}'. Supported prefixes: "
        f"{[p for p, _ in _PREFIX_MODULES]}"
    )


def extract_embedding_from_outputs(outputs: Any) -> Any:
    """Extract the primary speaker embedding tensor from any model output.

    WeSpeaker backbones return either a single ``Tensor`` or a tuple whose
    final element is the primary embedding (e.g. ``(embed_a, embed_b)`` or
    ``(embed_a, var_diag, embed_b)``).
    """
    if isinstance(outputs, tuple):
        return outputs[-1]
    return outputs


def build_speaker_model_from_config(
    config: Dict[str, Any],
    init_frontend: bool = True,
    model_config_override: Optional[Dict[str, Any]] = None,
) -> Any:
    """Instantiate a speaker model (and optional frontend) from a YAML config.

    Args:
        config: Parsed WeSpeaker experiment configuration dict.
        init_frontend: Whether to instantiate and attach non-fbank frontends.
        model_config_override: Optional dict of extra kwargs (e.g.
            ``model_config`` stored inside a checkpoint).

    Returns:
        Instantiated ``nn.Module`` with ``model.frontend_type`` set.
    """
    from wespeaker.frontend import frontend_class_dict

    model_args = dict(config.get('model_args', {}))
    if model_config_override:
        model_args.update(model_config_override)

    model = get_speaker_model(config['model'])(**model_args)

    dataset_args = config.get('dataset_args', {})
    frontend_type = dataset_args.get('frontend', 'fbank')
    if init_frontend and frontend_type != 'fbank':
        frontend_args_key = frontend_type + '_args'
        frontend_kwargs = dict(dataset_args.get(frontend_args_key, {}))
        if 'resample_rate' in dataset_args and (
            'sample_rate' not in frontend_kwargs
        ):
            frontend_kwargs['sample_rate'] = dataset_args['resample_rate']
        logger.info("Initializing frontend '%s' ...", frontend_type)
        frontend = frontend_class_dict[frontend_type](**frontend_kwargs)
        model.add_module('frontend', frontend)
        if hasattr(model, 'prepare_for_frontend'):
            model.prepare_for_frontend(frontend_type)

    model.frontend_type = frontend_type
    return model
