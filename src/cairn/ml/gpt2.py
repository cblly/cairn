"""Convert published GPT-2 weights (a .safetensors file) into a Cairn base model. No pickle."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cairn.ml.data import DataError
from cairn.ml.models import num_base_params
from cairn.protocol import ModelSpec

_DTYPES = {"F32": "<f4", "F16": "<f2", "F64": "<f8"}


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Memory-mapped tensors. The format is a JSON header followed by raw bytes."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    if raw.size < 8:
        raise DataError("not a safetensors file")
    n = int.from_bytes(raw[:8].tobytes(), "little")
    if n > min(raw.size - 8, 100_000_000):
        raise DataError("not a safetensors file")
    try:
        header = json.loads(raw[8 : 8 + n].tobytes())
    except ValueError:
        raise DataError("not a safetensors file") from None
    body = raw[8 + n :]
    out = {}
    for name, t in header.items():
        if name == "__metadata__" or t["dtype"] not in _DTYPES:
            continue
        a, b = t["data_offsets"]
        dtype = np.dtype(_DTYPES[t["dtype"]])
        if not 0 <= a <= b <= body.size or b - a != math.prod(t["shape"]) * dtype.itemsize:
            raise DataError(f"{name} has a bad size")
        out[name.removeprefix("transformer.")] = np.frombuffer(body[a:b].tobytes(), dtype).reshape(t["shape"])
    return out


def convert(src: str | Path, dst: str | Path, *, seq_len: int, n_heads: int, lora_rank: int = 8,
            objective: str = "lm", num_classes: int = 2) -> ModelSpec:
    """Write the base file and return the matching model spec."""
    t = read_safetensors(src)
    if "wte.weight" not in t or "h.0.attn.c_attn.weight" not in t:
        raise DataError("this does not look like GPT-2 weights")
    vocab, d = t["wte.weight"].shape
    layers = 1 + max(int(k.split(".")[1]) for k in t if k.startswith("h."))
    if seq_len > t["wpe.weight"].shape[0]:
        raise DataError(f"the model was trained for at most {t['wpe.weight'].shape[0]} tokens")
    parts = [t["wte.weight"], t["wpe.weight"][:seq_len]]
    for i in range(layers):
        h = f"h.{i}."
        for ours in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj"):
            w = t[f"{h}{ours}.weight"]
            parts += [w.T if w.ndim == 2 else w, t[f"{h}{ours}.bias"]]  # GPT-2 stores linear weights transposed
    parts += [t["ln_f.weight"], t["ln_f.bias"]]
    digest, count = hashlib.sha256(), 0
    with open(dst, "wb") as fh:
        for p in parts:
            blob = np.ascontiguousarray(p, dtype="<f4").tobytes()
            fh.write(blob)
            digest.update(blob)
            count += len(blob) // 4
    spec = ModelSpec(arch="transformer", input_shape=[seq_len], num_classes=num_classes, objective=objective,
                     vocab_size=vocab, d_model=d, n_layers=layers, n_heads=n_heads, lora_rank=lora_rank,
                     base_sha256=digest.hexdigest())
    if count != num_base_params(spec):
        raise DataError("the weights do not fit the architecture")
    return spec
