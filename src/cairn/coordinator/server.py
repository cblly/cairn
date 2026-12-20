"""Server entry point. The CLI calls :func:`main` with a chain client and settings."""

from __future__ import annotations

import logging

from cairn.chain.base import ChainClient

from .app import create_app
from .settings import Settings


def main(
    chain: ChainClient,
    settings: Settings | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    log_level: str = "info",
) -> None:
    """Run the coordinator until interrupted. Blocking."""
    import uvicorn

    settings = settings or Settings.from_env()
    logging.basicConfig(level=log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app(chain, settings)
    uvicorn.run(
        app,
        host=host or settings.host,
        port=port or settings.port,
        log_level=log_level,
        # Rounds are time-bounded; do not let stuck keep-alives pin the worker.
        timeout_keep_alive=15,
    )


serve = main
