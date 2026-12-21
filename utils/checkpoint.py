"""Strict checkpoint loading across wrapped and unwrapped GeomVLA models."""

from __future__ import annotations

from collections.abc import Mapping

import torch


OPTIONAL_MODEL_KEYS = frozenset({"openness_normalizer"})


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, Mapping):
        for key in ("ema_weight", "weight", "state_dict", "model_state_dict"):
            state_dict = checkpoint.get(key)
            if isinstance(state_dict, Mapping):
                return state_dict
    raise ValueError(
        "Unable to find a model state dict in the checkpoint. Expected one of: "
        "ema_weight, weight, state_dict, model_state_dict."
    )


def _canonical_key(key: str) -> str:
    for prefix in ("module.", "_orig_mod."):
        while key.startswith(prefix):
            key = key[len(prefix):]
    return key.replace("._orig_mod.", ".")


def reconcile_state_dict(state_dict, model_state_dict):
    """Match DDP/compile wrapper prefixes without changing component names."""
    model_key_by_canonical = {
        _canonical_key(key): key for key in model_state_dict
    }
    reconciled = {}
    for key, value in state_dict.items():
        canonical = _canonical_key(key)
        target = model_key_by_canonical.get(canonical, canonical)
        if target in reconciled:
            raise RuntimeError(f"Checkpoint keys collide after prefix cleanup: {target}")
        reconciled[target] = value
    return reconciled


def load_model_state_dict(model, state_dict, *, context: str) -> None:
    """Load a model state dict and reject architecture mismatches."""
    reconciled = reconcile_state_dict(state_dict, model.state_dict())
    incompatible = model.load_state_dict(reconciled, strict=False)
    missing = [
        key
        for key in incompatible.missing_keys
        if _canonical_key(key) not in OPTIONAL_MODEL_KEYS
    ]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"{context} checkpoint/model mismatch:\n"
            f"  missing: {missing}\n"
            f"  unexpected: {unexpected}"
        )

    tolerated = [
        key
        for key in incompatible.missing_keys
        if _canonical_key(key) in OPTIONAL_MODEL_KEYS
    ]
    if tolerated:
        print(
            f"[{context}] initialized optional model keys absent from checkpoint: "
            f"{tolerated}"
        )


def load_policy_checkpoint(model, checkpoint_path: str, *, benchmark: str) -> None:
    """Load policy weights from a training checkpoint."""
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    load_model_state_dict(
        model,
        _extract_state_dict(checkpoint),
        context=f"{benchmark} online evaluation ({checkpoint_path})",
    )
