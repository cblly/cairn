"""The donor program: finds jobs that welcome free help and works on them, politely."""

from __future__ import annotations

import json
import logging
import os
import random
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from eth_account import Account
from eth_account.signers.local import LocalAccount

from cairn.node.agent import NodeAgent, NodeLimits, limit_threads
from cairn.node.client import CoordinatorClient
from cairn.node.errors import CairnError, SecurityViolation
from cairn.node.polite import Manners, Rules, lower_priority
from cairn.protocol import JobStatus, JobView

log = logging.getLogger("cairn.node")
LOOK_AGAIN_S = 30.0


class Donor:
    def __init__(
        self, url: str, folder: Path, rules: Rules, *, job: int | None = None, threads: int = 2, device: str = "cpu",
        say: Callable[[str], None] = print, manners: Manners | None = None,
    ) -> None:
        self.url, self.folder, self.job, self.device, self.say = url.rstrip("/"), folder, job, device, say
        self.threads = threads
        self.state = self._load()
        self.account = self._identity()
        used = self.state["days"].get(date.today().isoformat(), 0.0)
        self.manners = manners or Manners(rules, used_today=used)
        self._counted = 0.0
        host = urlsplit(self.url)
        if host.scheme == "http" and host.hostname not in ("localhost", "127.0.0.1", "::1"):
            self.say("warning: this coordinator does not use HTTPS, so others on the network can see the traffic")

    # ------------------------------------------------------------------ what is kept on disk

    def _load(self) -> dict[str, Any]:
        path = self.folder / "state.json"
        blank = {"seconds": 0.0, "rounds": 0, "days": {}, "coordinators": {}}
        return {**blank, **json.loads(path.read_text(encoding="utf-8"))} if path.exists() else blank

    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / "state.json.tmp"
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        os.replace(tmp, self.folder / "state.json")

    def _identity(self) -> LocalAccount:
        """A random name tag, not a wallet: it never holds anything, so it needs no password."""
        path = self.folder / "identity"
        if path.exists():
            return Account.from_key(path.read_text(encoding="ascii").strip())
        acct = Account.create()
        self.folder.mkdir(parents=True, exist_ok=True)
        path.write_text("0x" + bytes(acct.key).hex(), encoding="ascii")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return acct

    def totals(self) -> dict[str, Any]:
        self._count(0)
        return dict(self.state)

    def _count(self, rounds: int) -> None:
        new = self.manners.worked - self._counted
        self._counted = self.manners.worked
        today = date.today().isoformat()
        self.state["seconds"] += new
        self.state["rounds"] += rounds
        self.state["days"] = {today: self.state["days"].get(today, 0.0) + new}
        self._save()

    def _pinned(self, client: CoordinatorClient) -> str:
        """Remember who runs this address, and refuse if that changes."""
        seen = client.info().coordinator
        known = self.state["coordinators"].setdefault(self.url, seen)
        if known != seen:
            raise SecurityViolation(f"{self.url} is now run by {seen}, not {known} as before")
        self._save()
        return known

    # ------------------------------------------------------------------ work

    def open_jobs(self, client: CoordinatorClient) -> list[JobView]:
        return [
            j for j in client.jobs()
            if j.status is JobStatus.OPEN and j.spec.accepts_donations and self.job in (None, j.id)
        ]

    def stop(self, event: threading.Event) -> None:
        event.set()
        self.manners.stop.set()

    def run(self, stop: threading.Event, *, once: bool = False) -> None:
        lower_priority()
        limit_threads(self.threads)
        told = False
        while not stop.is_set():
            with CoordinatorClient(self.url) as client:
                pinned = self._pinned(client)
                jobs = self.open_jobs(client)
            if not jobs:
                if not told:
                    self.say("No job is asking for help right now. Waiting for one.")
                    told = True
                stop.wait(LOOK_AGAIN_S)
                continue
            told = False
            j = random.choice(jobs)
            self.say(f"Helping job {j.id}: {j.spec.name}" + (f". {j.spec.description}" if j.spec.description else ""))
            agent = NodeAgent(
                self.url, self.account, j.id, device=self.device, expected_coordinator=pinned, donate=True,
                manners=self.manners, allow_unverified_spec=True, limits=NodeLimits(max_base_bytes=1 << 30),
            )
            try:
                agent.run(stop)
            except SecurityViolation:
                raise
            except CairnError as e:
                if "no longer accepted" in str(e) or once:
                    raise
                log.warning("%s", e)
                stop.wait(LOOK_AGAIN_S)
            finally:
                self._count(agent.stats.rounds_trained)
            if once:
                return
