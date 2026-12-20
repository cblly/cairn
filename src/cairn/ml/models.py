"""Built-in architectures with a flat float32 parameter vector as the interchange format.

No BatchNorm anywhere: its running statistics break per-record gradients and leak across records.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cairn.protocol import ModelSpec


class _Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)


class _ToImage(nn.Module):
    """Accept (n, H, W) as a one-channel image."""

    def __init__(self, ndim: int) -> None:
        super().__init__()
        self.ndim = ndim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1) if self.ndim == 2 else x


def build_model(spec: ModelSpec) -> nn.Module:
    n_in = math.prod(spec.input_shape)
    if spec.arch == "logreg":
        return nn.Sequential(_Flatten(), nn.Linear(n_in, spec.num_classes))
    if spec.arch == "mlp":
        layers: list[nn.Module] = [_Flatten()]
        width = n_in
        for h in spec.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, spec.num_classes))
        return nn.Sequential(*layers)
    if spec.arch == "cnn":
        if len(spec.input_shape) not in (2, 3):
            raise ValueError("cnn needs input_shape (H, W) or (C, H, W)")
        channels = 1 if len(spec.input_shape) == 2 else spec.input_shape[0]
        h, w = spec.input_shape[-2:]
        if h < 4 or w < 4:
            raise ValueError("cnn needs images of at least 4x4")
        layers = [
            _ToImage(len(spec.input_shape)),
            nn.Conv2d(channels, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            _Flatten(),
        ]
        width = 16 * 4
        for hd in spec.hidden:
            layers += [nn.Linear(width, hd), nn.ReLU()]
            width = hd
        layers.append(nn.Linear(width, spec.num_classes))
        return nn.Sequential(*layers)
    if spec.arch == "transformer":
        from cairn.ml.transformer import Transformer

        return Transformer(spec)
    raise ValueError(f"unknown arch {spec.arch}")


@lru_cache(maxsize=256)
def _sizes(spec_json: str) -> tuple[int, int]:
    with torch.device("meta"):  # shapes only: a hostile spec costs no memory
        model = build_model(ModelSpec.model_validate_json(spec_json))
    return sum(p.numel() for p in model.parameters()), sum(b.numel() for b in model.buffers())


def num_params(spec: ModelSpec) -> int:
    """Trained parameters: the length of every weight and update vector."""
    return _sizes(spec.model_dump_json())[0]


def num_base_params(spec: ModelSpec) -> int:
    """Frozen pretrained parameters, 0 unless the job trains LoRA adapters."""
    return _sizes(spec.model_dump_json())[1]


def init_params(spec: ModelSpec, seed: int) -> np.ndarray:
    """Deterministic initial parameters (flat float32) for a seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = build_model(spec)
        if spec.lora_rank:
            # only the adapters and head count, so do not let the unused base draws influence them
            torch.manual_seed(int(seed))
            for name, p in model.named_parameters():
                if p.dim() > 1 and "lora_b" not in name:
                    nn.init.normal_(p, 0, 1 / math.sqrt(p.shape[1]) if "lora_a" in name else 0.02)
                else:
                    nn.init.zeros_(p)
    return flatten_model(model)


def flatten_model(model: nn.Module) -> np.ndarray:
    return np.concatenate(
        [p.detach().cpu().to(torch.float32).reshape(-1).numpy() for p in model.parameters()]
    ).astype(np.float32, copy=False)


def check_params(spec: ModelSpec, params: np.ndarray) -> np.ndarray:
    arr = np.asarray(params)
    if arr.ndim != 1 or arr.shape[0] != num_params(spec):
        raise ValueError(f"expected {num_params(spec)} parameters, got shape {arr.shape}")
    if arr.dtype != np.float32:
        raise ValueError(f"parameters must be float32, got {arr.dtype}")
    return arr


class FlatModel:
    """A model evaluated from a flat parameter tensor, usable under torch.func transforms."""

    def __init__(
        self,
        spec: ModelSpec,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
        base: np.ndarray | None = None,
    ):
        self.spec = spec
        with torch.device("meta"):
            self.module = build_model(spec)
        self.module.to_empty(device=device).to(dtype=dtype)
        self._load_base(spec, base)
        self._names = [n for n, _ in self.module.named_parameters()]
        self._shapes = [p.shape for _, p in self.module.named_parameters()]
        self._sizes = [p.numel() for _, p in self.module.named_parameters()]
        self.n = sum(self._sizes)
        self.dtype = dtype
        self.device = device

    def unflatten(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        parts = torch.split(flat, self._sizes)
        return {n: p.reshape(s) for n, p, s in zip(self._names, parts, self._shapes, strict=True)}

    def _load_base(self, spec: ModelSpec, base: np.ndarray | None) -> None:
        want = num_base_params(spec)
        if want == 0:
            return
        if base is None or base.ndim != 1 or base.shape[0] != want or base.dtype != np.float32:
            raise ValueError(f"this model needs its {want} frozen base weights as float32")
        pos = 0
        for buf in self.module.buffers():
            part = np.array(base[pos : pos + buf.numel()])  # copies out of a memory map
            buf.copy_(torch.from_numpy(part).reshape(buf.shape))
            pos += buf.numel()

    def logits(self, flat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(self.module, self.unflatten(flat), (x,))

    def losses(self, flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per record: (loss, accuracy). One record is one row, so for language models one sequence."""
        out = self.logits(flat, x)
        if self.spec.objective == "lm":
            target = x[:, 1:].long()
            out = out[:, :-1]
            loss = F.cross_entropy(out.transpose(1, 2), target, reduction="none").mean(dim=1)
            return loss, (out.argmax(dim=2) == target).to(out.dtype).mean(dim=1)
        return F.cross_entropy(out, y, reduction="none"), (out.argmax(dim=1) == y).to(out.dtype)
