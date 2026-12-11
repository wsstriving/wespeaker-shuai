# Copyright (c) 2025 WeSpeaker Contributors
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

import logging

import fire
from peft import PeftModel
import torch

from wespeaker.frontend import frontend_class_dict
from wespeaker.models.speaker_model import get_speaker_model
from wespeaker.utils.utils import parse_config_or_kwargs

logger = logging.getLogger(__name__)


def merge(config: str, checkpoint_in: str, checkpoint_out: str) -> None:
    logger.info("Loading Stage 1 config from: %s", config)
    configs = parse_config_or_kwargs(config)

    if (
        "dataset_args" not in configs
        or "frontend" not in configs["dataset_args"]
    ):
        raise ValueError(
            f"'dataset_args.frontend' not found in config file {config}."
        )

    frontend_name = configs["dataset_args"]["frontend"]
    frontend_args_key = f"{frontend_name}_args"

    if frontend_args_key not in configs["dataset_args"]:
        raise ValueError(
            f"'dataset_args.{frontend_args_key}' not found in config "
            f"file {config}."
        )

    frontend_args = configs["dataset_args"][frontend_args_key]

    if not frontend_args.get("use_lora", False):
        logger.warning(
            "'use_lora: True' is not set in 'dataset_args.%s' of config %s. "
            "Make sure you are using the Stage 1 (LoRA) config file.",
            frontend_args_key,
            config,
        )

    logger.info("Building frontend: %s", frontend_name)
    frontend_class = frontend_class_dict[frontend_name]
    frontend = frontend_class(**frontend_args)

    logger.info("Building model: %s", configs["model"])
    model_class = get_speaker_model(configs["model"])
    model = model_class(**configs["model_args"])
    model.frontend = frontend

    logger.info("Loading LoRA checkpoint from: %s", checkpoint_in)
    checkpoint = torch.load(
        checkpoint_in, map_location="cpu", weights_only=False
    )
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]

    model.load_state_dict(checkpoint, strict=False)

    logger.info("Merging LoRA weights into the base model...")
    encoder = getattr(getattr(model, "frontend", None), "encoder", None)

    if isinstance(encoder, PeftModel):
        model.frontend.encoder = encoder.merge_and_unload()
        logger.info(
            "Merge successful. Encoder type: %s",
            type(model.frontend.encoder),
        )
    else:
        raise RuntimeError(
            "No PeftModel found to merge on model.frontend.encoder "
            f"(got {type(encoder)})."
        )

    if "projection_args" in configs:
        try:
            from wespeaker.models.projections import get_projection

            logger.info("Building projection layer...")
            projection = get_projection(configs["projection_args"])
            model.add_module("projection", projection)

            proj_state = {
                k[len("projection."):]: v
                for k, v in checkpoint.items()
                if k.startswith("projection.")
            }
            if proj_state:
                missing, unexpected = projection.load_state_dict(
                    proj_state, strict=False
                )
                logger.info(
                    "Loaded projection weights (missing=%s, unexpected=%s).",
                    missing,
                    unexpected,
                )
            else:
                logger.warning("No projection weights found in checkpoint.")
        except Exception as exc:
            logger.warning("Failed to build or load projection: %s", exc)

    logger.info("Saving merged model to: %s", checkpoint_out)
    torch.save(model.state_dict(), checkpoint_out)
    logger.info("Merged model saved successfully.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fire.Fire(merge)
