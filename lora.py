"""
lora.py — LoRA (Low-Rank Adaptation) from scratch.
Improvements over v1:
  - Safer parent-module replacement (collects then replaces, avoids mid-iter mutation)
  - freeze_base_model() utility exposed
  - save_lora_weights / load_lora_weights helpers
  - count_parameters() returns trainable_pct
  - Full type hints
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LoRALinear(nn.Module):
    """
    Drop-in replacement for nn.Linear that adds LoRA adapters.

    Forward:  h = W·x  +  (B·A)·x  ×  (alpha / r)
      W  — frozen pretrained weight
      A  — trainable, Kaiming-uniform init   (r × in)
      B  — trainable, zero init              (out × r)  → ΔW = 0 at init
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        bias: bool = True,
    ):
        super().__init__()
        assert r > 0, "LoRA rank r must be a positive integer."

        self.in_features  = in_features
        self.out_features = out_features
        self.r            = r
        self.lora_alpha   = lora_alpha
        self.scaling      = lora_alpha / r

        # Frozen base weight — will be loaded from the pretrained model
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features), requires_grad=False
        )
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias_param", None)

        # LoRA adapters — the ONLY parameters that are trained
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))  # B=0 → ΔW=0 at start

        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self._reset_lora_parameters()

    def _reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B stays zero-initialised

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias_param)
        lora = F.linear(self.lora_dropout(x), self.lora_A)   # (*, r)
        lora = F.linear(lora, self.lora_B)                    # (*, out)
        return base + lora * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, alpha={self.lora_alpha}, scale={self.scaling:.3f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Injection
# ─────────────────────────────────────────────────────────────────────────────

def inject_lora(
    model: nn.Module,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
) -> nn.Module:
    """
    Walk the model and replace matching nn.Linear layers with LoRALinear.
    Preserves the original weight, device, and dtype of every replaced layer.

    Args:
        target_modules: list of leaf-name substrings to match
                        e.g. ['q_proj', 'v_proj'].
                        If None, every nn.Linear is replaced.
    """
    # Collect first — avoid mutating the module tree while iterating it
    replacements = []
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf_name = full_name.split(".")[-1]
        if target_modules is not None and not any(t in leaf_name for t in target_modules):
            continue
        replacements.append((full_name, module))

    replaced = 0
    for full_name, module in replacements:
        device = module.weight.device
        dtype  = module.weight.dtype

        lora_layer = LoRALinear(
            in_features  = module.in_features,
            out_features = module.out_features,
            r            = r,
            lora_alpha   = lora_alpha,
            lora_dropout = lora_dropout,
            bias         = module.bias is not None,
        )

        # Copy pretrained weights before moving to device
        lora_layer.weight.data = module.weight.data.clone()
        if module.bias is not None:
            lora_layer.bias_param.data = module.bias.data.clone()

        # Match original device + dtype (critical for mixed-precision)
        lora_layer = lora_layer.to(device=device, dtype=dtype)
        lora_layer.weight.requires_grad = False  # freeze base weight

        # Replace in parent
        parts       = full_name.split(".")
        parent_name = ".".join(parts[:-1])
        child_name  = parts[-1]
        parent      = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, lora_layer)
        replaced += 1

    print(f"[LoRA] Replaced {replaced} linear layer(s) with LoRALinear adapters.")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def freeze_base_model(model: nn.Module) -> None:
    """Freeze everything except LoRA A/B matrices."""
    for name, param in model.named_parameters():
        param.requires_grad = "lora_A" in name or "lora_B" in name


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total":         total,
        "trainable":     trainable,
        "frozen":        total - trainable,
        "trainable_pct": 100.0 * trainable / total if total > 0 else 0.0,
    }


def save_lora_weights(model: nn.Module, path: str) -> None:
    """Save only the trainable LoRA A/B tensors (tiny checkpoint)."""
    state   = {k: v for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}
    size_mb = sum(v.numel() * v.element_size() for v in state.values()) / 1e6
    torch.save(state, path)
    print(f"[LoRA] Saved {len(state)} tensors → {path}  ({size_mb:.2f} MB)")


def load_lora_weights(model: nn.Module, path: str) -> None:
    """Load LoRA A/B tensors into an already-injected model."""
    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[LoRA] Loaded: {path}")
    if missing:
        print(f"  Missing   : {missing[:5]}{'…' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  Unexpected: {unexpected[:5]}{'…' if len(unexpected) > 5 else ''}")