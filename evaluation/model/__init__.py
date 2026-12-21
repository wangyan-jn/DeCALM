"""Load a self-contained DeCALM inference checkpoint without a model download."""

import torch

from .world import DeCALM


def load_model(path):
    """Return an evaluation-only CPU model. Call .to(device) before planning."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # The original checkpoint nested the visual modules in training wrappers.
    weights = {
        name.replace("encoder.backbone.module.", "encoder.")
            .replace("slot_attention.backbone.module.", "slot_attention.")
            .replace("initializer.backbone.", "initializer."): tensor
        for name, tensor in checkpoint["state_dict"].items()
    }
    with torch.random.fork_rng(devices=[]):
        model = DeCALM(checkpoint["task"], adjustment=checkpoint.get("adjustment", True))
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)
