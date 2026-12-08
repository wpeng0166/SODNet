# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted to load the SODNet configuration and local checkpoint.

import logging
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate


def build_sam2(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    apply_postprocessing=True,
    **kwargs,
):
    cfg = OmegaConf.load(config_file)

    model = instantiate(cfg.model, _recursive_=True)

    _load_checkpoint(model, ckpt_path)

    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def _load_checkpoint(model, ckpt_path):
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu")["model"]
        missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)
        if missing_keys:
            logging.error(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            logging.error(f"Unexpected keys: {unexpected_keys}")
        logging.info("Loaded checkpoint sucessfully")
