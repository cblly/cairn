"""Coordinator settings. Every field can be overridden by a ``CAIRN_<FIELD>`` env var."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _default_data_dir() -> Path:
    try:
        from platformdirs import user_data_dir

        return Path(user_data_dir("cairn")) / "coordinator"
    except Exception:  # pragma: no cover - platformdirs is a declared dependency
        return Path.home() / ".cairn" / "coordinator"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # --- storage / network
    data_dir: Path = Field(default_factory=_default_data_dir)
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    # the local dashboard only; set CAIRN_CORS_ORIGINS for a hosted one
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # --- request authentication
    auth_window_s: int = Field(default=120, ge=1)  # clock window; nonces are kept at least this long

    # --- phase deadlines, seconds
    phase_keys_s: float = Field(default=30.0, gt=0)
    phase_shares_s: float = Field(default=30.0, gt=0)
    phase_masked_s: float = Field(default=120.0, gt=0)
    phase_unmask_s: float = Field(default=30.0, gt=0)
    phase_compute_s: float = Field(default=300.0, gt=0)
    phase_reveal_s: float = Field(default=120.0, gt=0)
    donor_grace_s: float = Field(default=30.0, ge=0)  # how long paid nodes wait for donors

    # --- lobby
    lobby_wait_s: float = Field(default=10.0, ge=0)  # grace after min_nodes is reached
    join_ttl_s: float = Field(default=30.0, gt=0)  # a lobby entry expires unless refreshed
    lobby_poll_s: float = Field(default=0.25, gt=0)
    poll_retry_after_s: float = Field(default=1.0, gt=0)  # suggested node poll interval

    # --- failed round handling
    retry_backoff_base_s: float = Field(default=2.0, ge=0)
    retry_backoff_max_s: float = Field(default=60.0, ge=0)
    max_consecutive_failures: int = Field(default=20, ge=1)  # then the job is cancelled
    chain_retry_s: float = Field(default=5.0, gt=0)
    chain_poll_s: float = Field(default=10.0, gt=0)  # re-check closing/closed while idle

    # --- limits
    max_json_body: int = Field(default=1 << 20, ge=1024)
    max_upload_bytes: int = Field(default=256 << 20, ge=1024)  # validation data and shards
    rate_limit_requests: int = Field(default=1200, ge=1)  # per client address per window
    rate_limit_window_s: float = Field(default=60.0, gt=0)
    max_params: int = Field(default=20_000_000, ge=1)
    max_base_bytes: int = Field(default=8 << 30, ge=1024)  # frozen pretrained weights
    max_donors: int = Field(default=10_000, ge=0)  # 0: take no donated compute
    max_shards: int = Field(default=10_000, ge=1)
    keep_model_versions: int = Field(default=20, ge=1)

    # --- encrypted files between nodes
    max_transfer_bytes: int = Field(default=2 << 30, ge=1024)
    max_transfers_per_node: int = Field(default=20, ge=1)
    transfer_ttl_s: float = Field(default=7 * 86400.0, gt=3600)

    # --- payouts
    payout_interval_s: float = Field(default=15.0, gt=0)
    witness_wait_s: float = Field(default=120.0, ge=0)  # then an unsigned payout is replaced by a newer one

    fallback_after_s: float = Field(default=3600.0, ge=0)  # then announce an unsigned payout on chain

    # --- checking work
    audit_device: str = Field(default="cpu", pattern="^(cpu|cuda|mps)$")  # quick first replay and scoring

    # --- node bookkeeping
    online_window_s: float = Field(default=90.0, gt=0)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, **overrides: Any) -> Settings:
        """Defaults, then CAIRN_* variables, then explicit keyword overrides."""
        env = dict(os.environ) if env is None else env
        values: dict[str, Any] = {}
        for name, field in cls.model_fields.items():
            raw = env.get(f"CAIRN_{name.upper()}")
            if raw is None or raw == "":
                continue
            if name == "cors_origins":
                values[name] = [p.strip() for p in raw.split(",") if p.strip()]
            else:
                values[name] = raw
        values.update(overrides)
        return cls.model_validate(values)

    @classmethod
    def for_tests(cls, data_dir: Path | str, **overrides: Any) -> Settings:
        base: dict[str, Any] = dict(
            data_dir=Path(data_dir),
            witness_wait_s=0.0,
            phase_keys_s=3.0,
            phase_shares_s=3.0,
            phase_masked_s=5.0,
            phase_unmask_s=3.0,
            phase_compute_s=5.0,
            phase_reveal_s=5.0,
            lobby_wait_s=0.1,
            join_ttl_s=10.0,
            lobby_poll_s=0.02,
            poll_retry_after_s=0.05,
            retry_backoff_base_s=0.05,
            retry_backoff_max_s=0.2,
            chain_retry_s=0.1,
            chain_poll_s=0.5,
            payout_interval_s=0.1,
            rate_limit_requests=1_000_000,
        )
        base.update(overrides)
        return cls.model_validate(base)
