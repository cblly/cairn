"""A GPT-2 compatible transformer, trainable in full or through small LoRA adapters.

With `lora_rank > 0` the pretrained weights are frozen buffers that every node downloads once and
checks against a hash; only the adapters (and a classifier head) are trained and sent. That keeps
updates small, and fewer trained numbers also means less damage from privacy noise.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from cairn.protocol import ModelSpec

LORA_SCALE = 2.0


class _Linear(nn.Module):
    """Linear layer with an optional LoRA adapter."""

    def __init__(self, n_in: int, n_out: int, rank: int = 0, std: float = 0.02) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_out, n_in).normal_(0, std))
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.rank = rank
        if rank:
            self.lora_a = nn.Parameter(torch.empty(rank, n_in).normal_(0, 1 / math.sqrt(n_in)))
            self.lora_b = nn.Parameter(torch.zeros(n_out, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.rank:
            out = out + LORA_SCALE * F.linear(F.linear(x, self.lora_a), self.lora_b)
        return out


class _Block(nn.Module):
    def __init__(self, d: int, heads: int, layers: int, rank: int) -> None:
        super().__init__()
        self.heads = heads
        self.ln_1 = nn.LayerNorm(d)
        self.attn_in = _Linear(d, 3 * d, rank)
        self.attn_out = _Linear(d, d, rank, std=0.02 / math.sqrt(2 * layers))
        self.ln_2 = nn.LayerNorm(d)
        self.mlp_in = _Linear(d, 4 * d)
        self.mlp_out = _Linear(4 * d, d, std=0.02 / math.sqrt(2 * layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        q, k, v = (
            p.reshape(n, t, self.heads, d // self.heads).transpose(1, 2)
            for p in self.attn_in(self.ln_1(x)).split(d, dim=2)
        )
        # written out: the fused kernel has no batching rule for per-record gradients
        future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        score = (q @ k.transpose(2, 3) / math.sqrt(d // self.heads)).masked_fill(future, float("-inf"))
        a = score.softmax(dim=3) @ v
        x = x + self.attn_out(a.transpose(1, 2).reshape(n, t, d))
        return x + self.mlp_out(F.gelu(self.mlp_in(self.ln_2(x)), approximate="tanh"))


class Transformer(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        d, rank = spec.d_model, spec.lora_rank
        self.lm = spec.objective == "lm"
        self.wte = nn.Parameter(torch.empty(spec.vocab_size, d).normal_(0, 0.02))
        self.wpe = nn.Parameter(torch.empty(spec.input_shape[0], d).normal_(0, 0.02))
        self.blocks = nn.ModuleList(_Block(d, spec.n_heads, spec.n_layers, rank) for _ in range(spec.n_layers))
        self.ln_f = nn.LayerNorm(d)
        if not self.lm:
            self.head = nn.Linear(d, spec.num_classes)
        if rank:
            freeze_base(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.long()  # datasets store token ids as float32, exact up to 2**24
        h = F.embedding(tokens, self.wte) + self.wpe[: tokens.shape[1]]
        for b in self.blocks:
            h = b(h)
        h = self.ln_f(h)
        return F.linear(h, self.wte) if self.lm else self.head(h[:, -1])


def is_base_param(name: str) -> bool:
    return "lora_" not in name and not name.startswith("head.")


def freeze_base(model: nn.Module) -> None:
    """Turn pretrained weights into buffers, so that `parameters()` is only what gets trained."""
    for mod in model.modules():
        prefix = next(n for n, m in model.named_modules() if m is mod)
        for name, p in list(mod.named_parameters(recurse=False)):
            if is_base_param(f"{prefix}.{name}" if prefix else name):
                del mod._parameters[name]
                mod.register_buffer(name, p.detach())
