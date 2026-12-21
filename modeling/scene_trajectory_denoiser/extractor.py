import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
from einops import rearrange
from torch import nn

from modeling.encoder.vision.florence2 import Florence2, Florence2ImageTransform

from .config import FlorenceFeatureExtractorConfig


def _unwrap_peft_base(module: nn.Module) -> nn.Module:
    inner = module
    while hasattr(inner, "get_base_model"):
        next_inner = inner.get_base_model()
        if next_inner is inner:
            break
        inner = next_inner
    return inner


def _is_peft_wrapped(module: nn.Module) -> bool:
    return getattr(module, "peft_config", None) is not None


def _set_trainable_lora_only(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        param.requires_grad = "lora_" in name


def _set_requires_grad_all(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def _resolve_model_path(
    model_name_or_path: Optional[str],
    env_var: str,
    default: Optional[str] = None,
) -> str:
    if model_name_or_path is not None:
        return model_name_or_path
    env_path = os.environ.get(env_var)
    if env_path:
        return env_path
    if default is not None:
        return default
    raise ValueError(
        f"No model path provided. Set {env_var} or pass model_name_or_path explicitly."
    )


def _resolve_linear_target_modules(
    module: nn.Module,
    requested_targets: str,
) -> List[str]:
    if requested_targets.strip():
        return [name.strip() for name in requested_targets.split(",") if name.strip()]

    targets: List[str] = []
    for name, child in module.named_modules():
        if not name:
            continue
        if isinstance(child, nn.Linear):
            targets.append(name)
    if not targets:
        raise RuntimeError("Could not find any linear layers for Florence LoRA.")
    return targets


def _apply_florence_lora(
    module: nn.Module,
    config: FlorenceFeatureExtractorConfig,
) -> Tuple[nn.Module, Sequence[str]]:
    if config.lora_rank <= 0:
        return module, []

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "PEFT is required for Florence backbone LoRA. Install with: pip install peft"
        ) from exc

    target_modules = _resolve_linear_target_modules(module, config.lora_target_modules)
    lora_cfg = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    wrapped = get_peft_model(module, lora_cfg)
    return wrapped, target_modules


@dataclass
class SceneTrajectoryDenoiserFeatureOutput:
    visual_grid: torch.Tensor
    visual_tokens: torch.Tensor
    text_tokens: torch.Tensor
    visual_grid_hw: Tuple[int, int]
    visual_patch_size: int



class FlorenceTraceFeatureExtractor(nn.Module):
    """
    Florence2 feature wrapper for SceneTrajectoryDenoiser.

    It mirrors the Florence VLM feature contract used in the GeomVLA stack:
      - Florence image+text encoder
      - native Florence visual tokens, without the DPT/FPN neck
      - instruction tokens from the Florence encoder output

    Training modes:
      - frozen backbone: `freeze_backbone=True`, `lora_rank=0`
      - LoRA-only finetune: `freeze_backbone=True`, `lora_rank>0`
      - full VLM finetune: `freeze_backbone=False`
    """

    def __init__(self, config: Optional[FlorenceFeatureExtractorConfig] = None):
        super().__init__()
        self.config = config or FlorenceFeatureExtractorConfig()
        model_path = _resolve_model_path(
            self.config.model_name_or_path,
            env_var="FLORENCE2_MODEL_PATH",
            default="microsoft/Florence-2-large",
        )
        self.normalize = Florence2ImageTransform()
        self.backbone = Florence2(model_name=model_path)
        if self.config.gradient_checkpointing and hasattr(
            self.backbone.vlm, "gradient_checkpointing_enable"
        ):
            self.backbone.vlm.gradient_checkpointing_enable()

        self.hidden_dim = int(self.backbone.vlm.config.text_config.d_model)
        self.resolved_lora_target_modules: Sequence[str] = []
        self._use_lora = bool(self.config.lora_rank > 0)

        if self._use_lora:
            self.backbone.vlm, self.resolved_lora_target_modules = _apply_florence_lora(
                self.backbone.vlm,
                self.config,
            )
        self._configure_backbone_trainability()

    @property
    def visual_token_dim(self) -> int:
        return self.hidden_dim

    @property
    def text_token_dim(self) -> int:
        return self.hidden_dim

    @property
    def visual_patch_size(self) -> int:
        return 32

    def estimate_visual_token_count(self, input_height: int, input_width: int) -> int:
        h_feat = math.ceil(int(input_height) / float(self.visual_patch_size))
        w_feat = math.ceil(int(input_width) / float(self.visual_patch_size))
        return h_feat * w_feat

    def _backbone_dtype(self) -> torch.dtype:
        for param in self.backbone.vlm.parameters():
            return param.dtype
        return torch.float32

    def _configure_backbone_trainability(self) -> None:
        if not self.config.freeze_backbone:
            _set_requires_grad_all(self.backbone.vlm, True)
            return

        if self._use_lora:
            _set_requires_grad_all(self.backbone.vlm, False)
            _set_trainable_lora_only(self.backbone.vlm)
        else:
            _set_requires_grad_all(self.backbone.vlm, False)

    def _backbone_needs_grad(self) -> bool:
        return self._use_lora or not self.config.freeze_backbone

    def forward(
        self,
        images: torch.Tensor,
        text_token_ids: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor] = None,
        text_valid_lens: Optional[torch.Tensor] = None,
    ) -> SceneTrajectoryDenoiserFeatureOutput:
        del text_valid_lens  # Florence does not need valid lengths explicitly.

        if images.dim() == 4:
            images = images.unsqueeze(1)
        if images.dim() != 5:
            raise ValueError(
                "images must be [B, 3, H, W] or [B, ncam, 3, H, W], got "
                f"{tuple(images.shape)}."
            )

        batch_size, num_cameras, _, height, width = images.shape
        images = self.normalize(images)
        backbone_dtype = self._backbone_dtype()
        if images.dtype != backbone_dtype:
            images = images.to(dtype=backbone_dtype)

        grad_ctx = nullcontext() if self._backbone_needs_grad() else torch.no_grad()
        with grad_ctx:
            visual_tokens, text_tokens = self.backbone(
                images,
                text_token_ids,
                output_hidden_states=False,
            )

        h_feat_rgb = math.ceil(height / 32.0)
        w_feat_rgb = math.ceil(width / 32.0)
        visual_grid = rearrange(
            visual_tokens,
            "b (nc h w) c -> b nc h w c",
            nc=num_cameras,
            h=h_feat_rgb,
            w=w_feat_rgb,
        )
        visual_tokens = visual_grid.reshape(batch_size, -1, visual_grid.shape[-1])

        if text_attention_mask is not None:
            text_tokens = text_tokens * text_attention_mask.to(
                device=text_tokens.device,
                dtype=text_tokens.dtype,
            ).unsqueeze(-1)

        return SceneTrajectoryDenoiserFeatureOutput(
            visual_grid=visual_grid,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            visual_grid_hw=(int(visual_grid.shape[-3]), int(visual_grid.shape[-2])),
            visual_patch_size=self.visual_patch_size,
        )
