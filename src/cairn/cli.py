"""The `cairn` command line."""

import functools
import json
import os
import signal
import threading
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()
err = Console(stderr=True)

app = typer.Typer(help="Cairn: a network where people are paid to train models, privately.",
                  no_args_is_help=True, pretty_exceptions_enable=False)
wallet_app = typer.Typer(help="Create and inspect your wallet.", no_args_is_help=True)
node_app = typer.Typer(help="Run a node, manage stake, privacy budget and payouts.", no_args_is_help=True)
job_app = typer.Typer(help="Create and follow training jobs (for sponsors).", no_args_is_help=True)
coord_app = typer.Typer(help="Run a coordinator.", no_args_is_help=True)
app.add_typer(wallet_app, name="wallet")
app.add_typer(node_app, name="node")
app.add_typer(job_app, name="job")
app.add_typer(coord_app, name="coordinator")
transfer_app = typer.Typer(help="Send files to other nodes, encrypted end to end.", no_args_is_help=True)
app.add_typer(transfer_app, name="transfer")
witness_app = typer.Typer(help="Check the coordinator's claims and co-sign payouts and slashes.", no_args_is_help=True)
app.add_typer(witness_app, name="witness")

TOKEN = 10**18
DEFAULT_COORDINATOR_URL = "http://127.0.0.1:8000"
DEFAULT_DEPLOYMENT = "deployments/local.json"
DEFAULT_MAX_EPSILON = 8.0
DEFAULT_DELTA = 1e-5

KEYSTORE_OPT = typer.Option(None, "--keystore", envvar="CAIRN_KEYSTORE",
                            help="Encrypted wallet file. The password is read from $CAIRN_PASSWORD or prompted.")
DEPLOY_OPT = typer.Option(DEFAULT_DEPLOYMENT, "--deployment", envvar="CAIRN_DEPLOYMENT",
                          help="Deployment file written by the contracts deploy script.")
COORD_OPT = typer.Option(DEFAULT_COORDINATOR_URL, "--coordinator", envvar="CAIRN_COORDINATOR_URL",
                         help="Coordinator URL.")
RPC_OPT = typer.Option(None, "--rpc-url", envvar="CAIRN_RPC_URL", help="Override the RPC URL in the deployment file.")


def guarded(fn):
    """Turn expected failures into one helpful line instead of a traceback."""

    @functools.wraps(fn)
    def wrapper(*a, **k):
        from pydantic import ValidationError

        try:
            return fn(*a, **k)
        except typer.Exit:
            raise
        except KeyboardInterrupt:
            err.print("interrupted")
            raise typer.Exit(130) from None
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            _fail(f"invalid input: {msgs}")
        except Exception as e:  # noqa: BLE001
            name = e.__class__.__name__
            known = ("CairnError", "CoordinatorError", "SecurityViolation", "FatalNodeError", "ChainError",
                     "ChainRevert", "TransactionFailed", "NotConfigured", "ChainConnectionError", "DataError",
                     "AnonymisationError", "PrivacyError", "BudgetExceeded", "LedgerCorruptError",
                     "FileNotFoundError", "ValueError", "OSError")
            if name in known or any(c.__name__ in known for c in type(e).__mro__):
                _fail(f"{e}")
            if os.environ.get("CAIRN_DEBUG"):
                raise
            _fail(f"unexpected {name}: {e} (set CAIRN_DEBUG=1 for a traceback)")

    return wrapper


def _fail(msg: str) -> None:
    err.print(f"[red]error:[/red] {msg}")
    raise typer.Exit(1)


# ------------------------------------------------------------------ helpers


def _ks(path: Optional[Path]) -> Path:
    if path:
        return Path(path)
    from platformdirs import user_data_dir

    return Path(user_data_dir("cairn")) / "wallet.json"


def _account(path: Optional[Path]):
    from cairn.node import keystore

    p = _ks(path)
    if not p.exists():
        raise keystore.CairnError(f"no wallet at {p}; create one with `cairn wallet new`")
    return keystore.load_account(p, keystore.get_password())


def _deployment_path(p: str) -> Path:
    from cairn.node.errors import CairnError

    path = Path(p)
    if not path.exists():
        raise CairnError(f"deployment file {path} not found; deploy the contracts first "
                         "(contracts/scripts/deploy.ts) or pass --deployment")
    return path


def _wallet(deployment: str, account, rpc: Optional[str]):
    from cairn.chain.web3_client import Wallet

    return Wallet.from_deployment(_deployment_path(deployment), "0x" + account.key.hex().removeprefix("0x"),
                                  rpc_url=rpc)


def _read_chain(deployment: str, rpc: Optional[str]):
    from cairn.chain.web3_client import Web3Chain

    return Web3Chain.from_deployment(_deployment_path(deployment), None, rpc_url=rpc)


def _tokens(s: str) -> int:
    from cairn.node.errors import CairnError

    try:
        d = Decimal(s)
    except InvalidOperation:
        raise CairnError(f"{s!r} is not a number of tokens") from None
    wei = d * TOKEN
    if d <= 0 or wei != wei.to_integral_value():
        raise CairnError("amount must be positive, with at most 18 decimals")
    return int(wei)


def _show_tokens(wei: int) -> str:
    return f"{Decimal(wei) / TOKEN:,.6f}".rstrip("0").rstrip(".")


def _split(s: Optional[str]) -> Optional[list[str]]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def _load_csv(path: Path, features: Optional[str], label: str, classes: Optional[str]):
    import csv

    from cairn.ml.data import load_csv
    from cairn.node.errors import CairnError

    if not Path(path).exists():
        raise CairnError(f"{path} not found")
    if Path(path).suffix == ".npz":  # arrays x (float32) and y (int64), for images and token ids
        from cairn.ml.data import from_npz_bytes

        return from_npz_bytes(Path(path).read_bytes())
    feats = _split(features)
    if feats is None:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            header = next(csv.reader(fh), [])
        feats = [c for c in header if c != label]
    return load_csv(str(path), feats, label, _split(classes))


# ------------------------------------------------------------------ wallet


@wallet_app.command("new")
@guarded
def wallet_new(keystore: Optional[Path] = KEYSTORE_OPT):
    """Create a new encrypted wallet. Back up the file AND remember the password: there is no recovery."""
    from cairn.node import keystore as ks

    path = _ks(keystore)
    addr = ks.create_keystore(path, ks.get_password(confirm=True))
    console.print(f"wallet created: [bold]{addr}[/bold]\nfile: {path}\n"
                  "Keep a backup of the file and your password; nobody can recover them.")


@wallet_app.command("import")
@guarded
def wallet_import(keystore: Optional[Path] = KEYSTORE_OPT):
    """Encrypt an existing private key (read from $CAIRN_IMPORT_KEY or a hidden prompt) into a wallet file."""
    from cairn.node import keystore as ks

    key = os.environ.get("CAIRN_IMPORT_KEY") or typer.prompt("Private key", hide_input=True)
    path = _ks(keystore)
    addr = ks.import_keystore(path, key.strip(), ks.get_password(confirm=True))
    console.print(f"imported {addr} into {path}")


@wallet_app.command("show")
@guarded
def wallet_show(keystore: Optional[Path] = KEYSTORE_OPT):
    """Show the wallet address (no password needed)."""
    from cairn.node import keystore as ks

    path = _ks(keystore)
    console.print(f"address: {ks.keystore_address(path)}\nfile:    {path}")


@wallet_app.command("balance")
@guarded
def wallet_balance(keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, rpc_url: Optional[str] = RPC_OPT):
    """Token balance and stake on the chain in the deployment file."""
    acct = _account(keystore)
    w = _wallet(deployment, acct, rpc_url)
    amount, release = w.unbonding()
    console.print(f"address:   {acct.address}\ntokens:    {_show_tokens(w.balance())}\n"
                  f"staked:    {_show_tokens(w.stake_of())}")
    if amount:
        console.print(f"unbonding: {_show_tokens(amount)} (withdrawable after unix time {release})")


# ------------------------------------------------------------------ node


@node_app.command("stake")
@guarded
def node_stake(amount: Optional[str] = typer.Argument(None, help="Tokens to stake. Default: whatever is missing to reach the minimum."),
               keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT,
               rpc_url: Optional[str] = RPC_OPT):
    """Stake tokens so the coordinator lets you take part."""
    acct = _account(keystore)
    w = _wallet(deployment, acct, rpc_url)
    if amount is None:
        wei = max(_read_chain(deployment, rpc_url).min_stake() - w.stake_of(), 0)
        if wei == 0:
            console.print(f"already at the minimum. total stake: {_show_tokens(w.stake_of())}")
            return
    else:
        wei = _tokens(amount)
    w.stake(wei)
    console.print(f"staked {_show_tokens(wei)}. total stake: {_show_tokens(w.stake_of())}")


@node_app.command("unstake")
@guarded
def node_unstake(amount: str = typer.Argument(...), keystore: Optional[Path] = KEYSTORE_OPT,
                 deployment: str = DEPLOY_OPT, rpc_url: Optional[str] = RPC_OPT):
    """Start unbonding stake. It stays slashable until `cairn node withdraw` after the delay."""
    w = _wallet(deployment, _account(keystore), rpc_url)
    w.request_unstake(_tokens(amount))
    amt, release = w.unbonding()
    console.print(f"unbonding {_show_tokens(amt)}; withdraw after unix time {release}")


@node_app.command("withdraw")
@guarded
def node_withdraw(keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT,
                  rpc_url: Optional[str] = RPC_OPT):
    """Withdraw stake whose unbonding period has passed."""
    w = _wallet(deployment, _account(keystore), rpc_url)
    w.withdraw()
    console.print(f"withdrawn. token balance: {_show_tokens(w.balance())}")


def _ledger_path(p: Optional[Path]) -> Path:
    if p:
        return Path(p)
    from platformdirs import user_data_dir

    return Path(user_data_dir("cairn")) / "privacy-ledger.json"


@node_app.command("run")
@guarded
def node_run(
    job: int = typer.Option(..., "--job", help="Job id to work on."),
    keystore: Optional[Path] = KEYSTORE_OPT,
    deployment: str = DEPLOY_OPT,
    coordinator: str = COORD_OPT,
    rpc_url: Optional[str] = RPC_OPT,
    data: Optional[Path] = typer.Option(None, "--data", help="Your own data, CSV or npz (private jobs). It never leaves this machine."),
    features: Optional[str] = typer.Option(None, help="Comma-separated feature columns (default: all but the label)."),
    label: str = typer.Option("label", help="Label column."),
    classes: Optional[str] = typer.Option(None, help="Comma-separated class names, in the job's order."),
    max_epsilon: float = typer.Option(DEFAULT_MAX_EPSILON, help="Lifetime privacy budget for your data."),
    delta: float = typer.Option(DEFAULT_DELTA, help="Delta for the privacy accounting."),
    min_noise: float = typer.Option(0.5, help="Refuse private jobs with a lower DP noise multiplier."),
    ledger: Optional[Path] = typer.Option(None, help="Privacy ledger file."),
    threads: int = typer.Option(2, help="CPU threads to use."),
    max_base_mb: int = typer.Option(4096, help="Largest pretrained model to download, in MB."),
    device: str = typer.Option("cpu", help="cpu, cuda or mps. cuda needs the GPU build of PyTorch, see the README."),
):
    """Join a job and train until it finishes or you press Ctrl-C."""
    import logging

    from cairn.node.agent import DPLimits, NodeAgent, NodeLimits, limit_threads
    from cairn.privacy.accountant import PrivacyLedger

    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("--device must be cpu, cuda or mps")
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("this PyTorch build cannot use a GPU; install it with `uv sync --no-group cpu --group cuda`")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per poll would bury the useful ones
    acct = _account(keystore)
    limit_threads(threads)
    dep = _deployment_path(deployment)
    from cairn.chain.web3_client import Deployment

    pinned = Deployment.load(dep).coordinator
    chain = _read_chain(deployment, rpc_url)
    dataset = _load_csv(data, features, label, classes) if data else None
    led = PrivacyLedger(_ledger_path(ledger), max_epsilon, delta) if dataset is not None else None
    agent = NodeAgent(coordinator, acct, job, dataset, led, device, expected_coordinator=pinned,
                      chain=chain, dp_limits=DPLimits(min_noise_multiplier=min_noise),
                      limits=NodeLimits(max_base_bytes=max_base_mb << 20), receipts_path=_receipts_path(acct.address))
    stop = threading.Event()
    result: list = []

    def work():
        try:
            result.append(agent.run(stop))
        except BaseException as e:  # noqa: BLE001
            result.append(e)

    console.print(f"node {acct.address} working on job {job} via {coordinator}; Ctrl-C to stop")
    th = threading.Thread(target=work, name="node")
    th.start()
    try:
        while th.is_alive():
            th.join(0.3)
    except KeyboardInterrupt:
        console.print("stopping after the current step (Ctrl-C again to force)...")
        stop.set()
        signal.signal(signal.SIGINT, lambda *_: os._exit(130))
        th.join()
    outcome = result[0] if result else "stopped"
    if isinstance(outcome, BaseException):
        raise outcome
    msg = {"job_done": "job finished.", "budget_exhausted": "privacy budget used up; stopping so your data stays protected.",
           "stopped": "stopped."}.get(outcome, outcome)
    console.print(f"{msg} rounds trained: {agent.stats.rounds_trained}")
    if led is not None:
        from cairn.node.agent import NODE_LEDGER_KEY

        console.print(f"privacy spent: epsilon {led.spent(NODE_LEDGER_KEY):.2f} of {max_epsilon}")


def _receipts_path(address: str) -> Path:
    from platformdirs import user_data_dir

    return Path(user_data_dir("cairn")) / f"receipts-{address.lower()}.json"


@node_app.command("dispute")
@guarded
def node_dispute(job: int = typer.Option(..., "--job"), keystore: Optional[Path] = KEYSTORE_OPT,
                 deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT, rpc_url: Optional[str] = RPC_OPT):
    """Prove on chain that you delivered work the coordinator denies. Costs a little gas."""
    from cairn.chain.web3_client import Deployment, Web3Chain
    from cairn.node.client import CoordinatorClient, json_bytes
    from cairn.protocol import Complaint, Receipt
    from cairn.receipts import why_not_owed

    acct, dep = _account(keystore), Deployment.load(_deployment_path(deployment))
    path = _receipts_path(acct.address)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    chain = Web3Chain(dep, "0x" + acct.key.hex().removeprefix("0x"), rpc_url=rpc_url)
    sent = 0
    with CoordinatorClient(coordinator, acct, audience=dep.coordinator) as c:
        spec = c.job(job).spec
        fixed = {(x.round_id, x.node) for x in c.corrections(job)}
        for r in c.rounds(job):
            if r.id not in saved or (r.id, acct.address.lower()) in fixed:
                continue
            claim = Complaint(round_id=r.id, node=acct.address, receipts=[Receipt.model_validate(x) for x in saved[r.id]])
            if not why_not_owed(spec, r, claim, dep.coordinator):
                chain.complain(job, json_bytes(claim))
                sent += 1
                console.print(f"proof for round {r.id} is on chain; witnesses will refuse payouts that ignore it")
    if not sent:
        console.print("nothing to dispute: every finished round credits the work you have receipts for")


@node_app.command("privacy")
@guarded
def node_privacy(max_epsilon: float = typer.Option(DEFAULT_MAX_EPSILON), delta: float = typer.Option(DEFAULT_DELTA),
                 ledger: Optional[Path] = typer.Option(None, help="Privacy ledger file.")):
    """Show how much of your privacy budget is spent."""
    from cairn.node.agent import NODE_LEDGER_KEY
    from cairn.privacy.accountant import PrivacyLedger

    path = _ledger_path(ledger)
    spent = PrivacyLedger(path, max_epsilon, delta).spent(NODE_LEDGER_KEY)
    console.print(f"ledger:    {path}\nspent:     epsilon {spent:.3f} (delta {delta})\n"
                  f"remaining: epsilon {max(max_epsilon - spent, 0):.3f} of {max_epsilon}")


@node_app.command("claim")
@guarded
def node_claim(job: int = typer.Option(..., "--job"), keystore: Optional[Path] = KEYSTORE_OPT,
               deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT, rpc_url: Optional[str] = RPC_OPT):
    """Collect finalised rewards for a job onto your wallet."""
    from cairn.chain.web3_client import Deployment
    from cairn.node.client import CoordinatorClient

    acct = _account(keystore)
    w = _wallet(deployment, acct, rpc_url)
    pinned = Deployment.load(_deployment_path(deployment)).coordinator
    with CoordinatorClient(coordinator, acct, audience=pinned) as c:
        info = c.info()
        if info.coordinator != pinned:
            from cairn.node.errors import SecurityViolation

            raise SecurityViolation(f"coordinator reports {info.coordinator}, deployment says {pinned}")
        claims = [x for x in c.payouts(acct.address) if x.job_id == job]
    if not claims:
        console.print("nothing earned on this job yet")
        return
    for x in claims:
        done = w.claimed(job, acct.address)
        if x.cumulative_amount > done:
            w.claim(job, acct.address, x.cumulative_amount, list(x.proof))
            console.print(f"claimed {_show_tokens(x.cumulative_amount - done)} tokens")
        elif x.held and not x.allocated:
            console.print(f"{_show_tokens(x.held)} tokens are held until the job can tell who contributed")
        elif x.allocated > x.cumulative_amount:
            console.print(f"earned {_show_tokens(x.allocated)}, but only {_show_tokens(x.cumulative_amount)} is "
                          "covered by a finalised payout root; try again after the challenge period")
        else:
            console.print("nothing new to claim")


# ------------------------------------------------------------------ donate


@app.command("donate")
@guarded
def donate(
    coordinator: str = COORD_OPT,
    job: Optional[int] = typer.Option(None, "--job", help="Help only this job. Default: any job that takes donations."),
    share: int = typer.Option(50, help="Percent of the time to work while the computer is idle."),
    threads: int = typer.Option(2, help="CPU threads to use."),
    idle: float = typer.Option(5, help="Minutes without keyboard or mouse before starting. 0: also while you work."),
    battery: bool = typer.Option(False, "--on-battery", help="Also run on battery."),
    hours: Optional[str] = typer.Option(None, help="Only between these hours, for example 22-7."),
    daily: float = typer.Option(0, help="At most this many minutes a day. 0: no limit."),
    device: str = typer.Option("cpu", help="cpu, cuda or mps."),
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation."),
    once: bool = typer.Option(False, "--once", help="Stop after one job instead of looking for the next."),
):
    """Give spare computing power to training jobs. No wallet, no tokens, no pay."""
    import logging

    from cairn.node.donor import Donor
    from cairn.node.polite import Rules, parse_hours

    rules = Rules(share=share, idle_minutes=idle, battery=battery, hours=parse_hours(hours) if hours else None,
                  daily_minutes=daily)
    when = "while the computer is idle" if idle else "also while you use the computer"
    console.print(f"This trains machine learning models on your computer, {when}, for up to {share}% of the time on "
                  f"{threads} CPU threads{'' if device == 'cpu' else f' and {device}'}. It uses electricity and downloads "
                  "training data from the jobs you help. You are not paid. It only runs while this window is open.")
    if not yes and not typer.confirm("Start?"):
        raise typer.Exit(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from platformdirs import user_data_dir

    d = Donor(coordinator, Path(user_data_dir("cairn")) / "donor", rules, job=job, threads=threads, device=device,
              say=console.print)
    stop = threading.Event()
    result: list = []

    def work():
        try:
            result.append(d.run(stop, once=once))
        except BaseException as e:  # noqa: BLE001
            result.append(e)

    th = threading.Thread(target=work, name="donor")
    th.start()
    try:
        while th.is_alive():
            th.join(0.3)
    except KeyboardInterrupt:
        console.print("stopping...")
        d.stop(stop)
        th.join()
    if result and isinstance(result[0], BaseException):
        raise result[0]
    t = d.totals()
    minutes = t["seconds"] / 60
    given = f"{minutes / 60:.1f} hours" if minutes >= 90 else f"{minutes:.0f} minutes" if minutes >= 1.5 else "a minute"
    console.print(f"Thank you. You have given {given} and {t['rounds']} training rounds so far.")


# ------------------------------------------------------------------ jobs


@job_app.command("init")
@guarded
def job_init(out: Path = typer.Argument(Path("job.json")), mode: str = typer.Option("private", help="private or compute"),
             rounds: int = typer.Option(10), reward_per_round: str = typer.Option("100", help="Tokens per round."),
             donations: bool = typer.Option(False, "--accept-donations", help="Compute jobs: let anyone help for free. Anyone can then download the shards."),
             min_nodes: int = typer.Option(4), features: int = typer.Option(8), classes: int = typer.Option(2)):
    """Write a job spec template to edit. Data hashes are filled in by `cairn job create`."""
    from cairn.node.errors import CairnError

    if mode not in ("private", "compute"):
        raise CairnError("--mode must be private or compute")
    z = "0" * 64
    spec = {
        "name": "my job", "description": "", "mode": mode,
        "model": {"arch": "logreg", "input_shape": [features], "num_classes": classes, "hidden": []},
        "train": {"learning_rate": 0.5, "local_steps": 20, "batch_size": 32, "sample_rate": 0.05},
        "rounds": rounds, "reward_per_round": str(_tokens(reward_per_round)),
        "min_nodes": min_nodes, "max_nodes": max(min_nodes, 10), "group_size": 4 if min_nodes >= 4 else 3,
        "audit_rate": 0.2, "max_val_loss_increase": 0.5, "init_seed": 0, "validation_sha256": z,
        "shard_sha256s": [z] if mode == "compute" else [],
    }
    if donations:
        spec["accepts_donations"] = True
    if mode == "private":
        spec["dp"] = {"noise_multiplier": 1.0, "clip_norm": 1.0, "delta": 1e-5}
    from cairn.protocol import JobSpec

    JobSpec.model_validate(spec)
    if out.exists():
        raise CairnError(f"{out} already exists")
    out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    console.print(f"wrote {out}. Edit it, then run `cairn job create {out} --validation val.csv ...`")


@job_app.command("import-gpt2")
@guarded
def job_import_gpt2(
    weights: Path = typer.Argument(..., help="model.safetensors of a GPT-2 model you downloaded."),
    out: Path = typer.Argument(Path("job.json"), help="Job spec to write; base weights go next to it."),
    seq_len: int = typer.Option(128, help="Tokens per record."),
    heads: int = typer.Option(12, help="Attention heads (12 for gpt2, 16 for gpt2-medium, 20 for large)."),
    lora_rank: int = typer.Option(8), mode: str = typer.Option("private", help="private or compute"),
    classes: int = typer.Option(0, help="Train a classifier with this many classes. 0: language model."),
    rounds: int = typer.Option(10), reward_per_round: str = typer.Option("100"), min_nodes: int = typer.Option(9),
):
    """Write a job that fine-tunes GPT-2 through small LoRA adapters."""
    from cairn.ml.gpt2 import convert
    from cairn.ml.models import num_base_params, num_params
    from cairn.node.errors import CairnError

    if out.exists():
        raise CairnError(f"{out} already exists")
    base = out.with_suffix(".base.f32")
    model = convert(weights, base, seq_len=seq_len, n_heads=heads, lora_rank=lora_rank,
                    objective="classify" if classes else "lm", num_classes=classes or 2)
    job_init(out=out, mode=mode, rounds=rounds, reward_per_round=reward_per_round, min_nodes=min_nodes,
             features=8, classes=2)
    spec = json.loads(out.read_text(encoding="utf-8"))
    spec["model"] = model.model_dump(mode="json")
    spec["train"].update(learning_rate=0.1, batch_size=8)
    out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    console.print(f"{num_params(model):,} trainable and {num_base_params(model):,} frozen parameters.\n"
                  f"Create the job with: cairn job create {out} --base {base} --validation tokens.npz")


@job_app.command("create")
@guarded
def job_create(
    spec_file: Path = typer.Argument(..., help="Spec from `cairn job init`."),
    validation: Path = typer.Option(..., help="CSV used to score updates (de-identified)."),
    train: Optional[Path] = typer.Option(None, help="Compute mode: CSV to split into shards (run `cairn anonymise` first)."),
    shards: int = typer.Option(0, help="Compute mode: number of shards."),
    base: Optional[Path] = typer.Option(None, help="Frozen base weights, for jobs from `cairn job import-gpt2`."),
    features: Optional[str] = typer.Option(None), label: str = typer.Option("label"),
    classes: Optional[str] = typer.Option(None), workdir: Path = typer.Option(Path("jobs")),
    keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT,
    rpc_url: Optional[str] = RPC_OPT,
):
    """Lock the budget in escrow and register the job. Then run `cairn job upload`."""
    import hashlib
    import shutil

    import numpy as np

    from cairn.chain.web3_client import Deployment
    from cairn.coordinator.rewards import cheating_unprofitable
    from cairn.ml.data import Dataset, to_npz_bytes
    from cairn.node.client import CoordinatorClient, file_sha256
    from cairn.node.errors import CairnError, SecurityViolation
    from cairn.protocol import CreateJobRequest, JobMode, JobSpec

    raw = json.loads(Path(spec_file).read_text(encoding="utf-8"))
    draft = JobSpec.model_validate(raw)
    if draft.model.base_sha256 and (base is None or file_sha256(base) != draft.model.base_sha256):
        raise CairnError("this job needs --base with the weights file its spec was made from")
    val = _load_csv(validation, features, label, classes)
    val_bytes = to_npz_bytes(val)
    update = {"validation_sha256": hashlib.sha256(val_bytes).hexdigest()}
    shard_bytes: list[bytes] = []
    if draft.mode is JobMode.COMPUTE:
        if train is None or shards < 1:
            raise CairnError("compute jobs need --train CSV and --shards N")
        full = _load_csv(train, features, label, classes)
        order = np.random.default_rng(draft.init_seed).permutation(len(full))
        for part in np.array_split(order, shards):
            if len(part) == 0:
                raise CairnError("more shards than rows")
            shard_bytes.append(to_npz_bytes(Dataset(x=full.x[part], y=full.y[part])))
        update["shard_sha256s"] = [hashlib.sha256(b).hexdigest() for b in shard_bytes]
    spec = JobSpec.model_validate({**draft.model_dump(mode="json"), **update})
    acct = _account(keystore)
    w = _wallet(deployment, acct, rpc_url)
    pinned = Deployment.load(_deployment_path(deployment)).coordinator
    with CoordinatorClient(coordinator, acct, audience=pinned) as c:
        if c.info().coordinator != pinned:
            raise SecurityViolation("coordinator address does not match the deployment file")
        if spec.mode is JobMode.COMPUTE:  # the coordinator refuses these; find out before paying
            if len(shard_bytes) < spec.min_nodes:
                raise CairnError(f"need at least min_nodes ({spec.min_nodes}) shards")
            stake = _read_chain(deployment, rpc_url).min_stake()
            if not cheating_unprofitable(spec.audit_rate, stake, spec.reward_per_round // spec.min_nodes):
                raise CairnError("with this reward and audit_rate, cheating would pay off; "
                                 "raise audit_rate or lower reward_per_round")
        job_id = w.create_job(spec.spec_hash(), spec.reward_per_round, spec.rounds,
                              Deployment.load(_deployment_path(deployment)).job_authority)
        # The budget is locked from here on, so save everything before anything else can fail.
        d = Path(workdir) / f"job-{job_id}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (d / "validation.npz").write_bytes(val_bytes)
        if draft.model.base_sha256:
            shutil.copyfile(base, d / "base.f32")
        for i, b in enumerate(shard_bytes):
            (d / f"shard-{i}.npz").write_bytes(b)
        try:
            c.create_job(CreateJobRequest(onchain_job_id=job_id, spec=spec))
        except CairnError as e:
            raise CairnError(f"job {job_id} is funded on-chain but the coordinator did not accept it: {e}. "
                             f"To get the budget back, run `cairn job close {job_id}`, then again with "
                             "--finish after the close delay") from e
    console.print(f"job {job_id} created and funded. Data saved in {d}. "
                  f"Next: cairn job upload {job_id} --workdir {workdir}")


@job_app.command("upload")
@guarded
def job_upload(job_id: int = typer.Argument(...), workdir: Path = typer.Option(Path("jobs")),
               keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT,
               coordinator: str = COORD_OPT):
    """Upload validation data and shards saved by `cairn job create`. The job opens when all are in."""
    from cairn.chain.web3_client import Deployment
    from cairn.node.client import CoordinatorClient
    from cairn.node.errors import CairnError

    d = Path(workdir) / f"job-{job_id}"
    if not (d / "validation.npz").exists():
        raise CairnError(f"{d}/validation.npz not found; run `cairn job create` first")
    pinned = Deployment.load(_deployment_path(deployment)).coordinator
    with CoordinatorClient(coordinator, _account(keystore), audience=pinned) as c:
        c.put_validation(job_id, (d / "validation.npz").read_bytes())
        if (d / "base.f32").exists():
            c.put_base(job_id, d / "base.f32")
        n = 0
        while (d / f"shard-{n}.npz").exists():
            c.put_shard(job_id, n, (d / f"shard-{n}.npz").read_bytes())
            n += 1
        job = c.job(job_id)
    console.print(f"uploaded validation data and {n} shards; job is {job.status.value}")


@job_app.command("status")
@guarded
def job_status(job_id: int = typer.Argument(...), coordinator: str = COORD_OPT):
    """Progress of a job."""
    from cairn.node.client import CoordinatorClient

    with CoordinatorClient(coordinator) as c:
        j = c.job(job_id)
        rounds = c.rounds(job_id)
    s = j.spec
    console.print(f"job {j.id}: {s.name} [{s.mode.value}] status {j.status.value}\n"
                  f"rounds {j.rounds_completed}/{s.rounds}, model version {j.model_version}, "
                  f"waiting nodes {j.waiting_nodes}, paid so far {_show_tokens(j.paid_total)} tokens")
    if j.latest_val_accuracy is not None:
        console.print(f"latest validation accuracy {j.latest_val_accuracy:.1%}, loss {j.latest_val_loss:.4f}")
    t = Table("round", "phase", "participants", "accuracy")
    for r in rounds[:10]:
        t.add_row(str(r.index), r.phase.value, str(r.participants),
                  f"{r.val_accuracy:.1%}" if r.val_accuracy is not None else "-")
    if rounds:
        console.print(t)


@job_app.command("close")
@guarded
def job_close(job_id: int = typer.Argument(...), finish: bool = typer.Option(False, "--finish", help="Complete the close after the delay and take back the unused budget."),
              keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, rpc_url: Optional[str] = RPC_OPT):
    """Ask to close a job (stops new rounds); with --finish, refund the unspent escrow."""
    w = _wallet(deployment, _account(keystore), rpc_url)
    if finish:
        w.close(job_id)
        console.print("closed; unused budget refunded. Earned rewards stay claimable.")
    else:
        w.request_close(job_id)
        console.print("close requested. After the close delay run this again with --finish.")


@job_app.command("download-model")
@guarded
def job_download(job_id: int = typer.Argument(...), out: Path = typer.Option(Path("model.npz")),
                 version: Optional[int] = typer.Option(None), coordinator: str = COORD_OPT):
    """Download trained parameters (float32) and the model spec into an .npz file."""
    import numpy as np

    from cairn.ml.models import num_params
    from cairn.node.client import CoordinatorClient

    with CoordinatorClient(coordinator) as c:
        j = c.job(job_id)
        n = num_params(j.spec.model) * 4
        raw, ver = c.model_bytes(job_id, n, version)
    if len(raw) != n:
        from cairn.node.errors import SecurityViolation

        raise SecurityViolation(f"model has {len(raw)} bytes, expected {n}")
    params = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    np.savez(out, params=params, spec=np.array(j.spec.model.model_dump_json()), version=np.array(ver))
    console.print(f"saved model version {ver} ({len(params)} parameters) to {out}")


# ------------------------------------------------------------------ anonymise


@app.command("anonymise")
@guarded
def anonymise(src: Path = typer.Argument(...), dst: Path = typer.Argument(...),
              drop: str = typer.Option("", help="Columns to remove (names, ids)."),
              quasi: str = typer.Option(..., help="Columns that could identify someone in combination (age, zip...)."),
              k: int = typer.Option(5, help="Every combination must match at least k rows."),
              sensitive: Optional[str] = typer.Option(None, help="Sensitive column for l-diversity."),
              l: int = typer.Option(1, "--l", help="Distinct sensitive values required per group.")):
    """Write a k-anonymous copy of a CSV before it is uploaded in compute mode."""
    from cairn.privacy.anonymise import anonymise_csv

    rep = anonymise_csv(src, dst, drop=_split(drop) or [], quasi=_split(quasi) or [], k=k, sensitive=sensitive, l=l)
    console.print(rep.summary())
    console.print(f"written to {dst}. Anonymised shards can still be re-identified with outside data; "
                  "keep sensitive data for private mode.")


# ------------------------------------------------------------------ coordinator


@coord_app.command("run")
@guarded
def coordinator_run(
    keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, rpc_url: Optional[str] = RPC_OPT,
    in_memory: bool = typer.Option(False, "--in-memory", help="No blockchain: API exploration only."),
    host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8000),
    data_dir: Optional[Path] = typer.Option(None),
):
    """Run a coordinator. It needs the wallet of the coordinator address named in the deployment."""
    from cairn.coordinator.server import main
    from cairn.coordinator.settings import Settings

    overrides = {"data_dir": data_dir} if data_dir else {}
    settings = Settings.from_env(host=host, port=port, **overrides)
    if in_memory:
        from cairn.chain.memory import InMemoryChain
        from cairn.chain.web3_client import hardhat_account

        chain = InMemoryChain()
        for i in range(2, 8):
            chain.fund(hardhat_account(i).address, 100_000 * TOKEN)
        console.print("[yellow]in-memory chain: nothing is persisted and there is no way to create jobs from "
                      "other processes. For a full demo run `cairn simulate`.[/yellow]")
    else:
        from cairn.chain.web3_client import Web3Chain

        acct = _account(keystore)
        chain = Web3Chain.from_deployment(_deployment_path(deployment), "0x" + acct.key.hex().removeprefix("0x"),
                                          rpc_url=rpc_url)
        console.print(f"coordinator {acct.address} listening on http://{host}:{port}")
    main(chain, settings, host=host, port=port)


# ------------------------------------------------------------------ encrypted transfers


def _transfer_setup(keystore: Optional[Path], deployment: str, coordinator: str):
    """Wallet, key ring (next to the keystore), and a client pinned to the deployment's coordinator."""
    from cairn.chain.web3_client import Deployment
    from cairn.node import keystore as ks
    from cairn.node.client import CoordinatorClient
    from cairn.protocol import RegisterNodeRequest
    from cairn.transfer import KeyRing

    path = _ks(keystore)
    password = ks.get_password()
    acct = ks.load_account(path, password)
    ring = KeyRing(path.with_suffix(".transfer"), acct.address, password)
    client = CoordinatorClient(coordinator, acct, audience=Deployment.load(_deployment_path(deployment)).coordinator)
    client.register(RegisterNodeRequest())
    client.put_transfer_key(ring.published(_signer(acct)))
    return acct, ring, client


def _signer(acct):
    from eth_account.messages import encode_defunct

    return lambda text: "0x" + bytes(acct.sign_message(encode_defunct(text=text)).signature).hex()


@transfer_app.command("setup")
@guarded
def transfer_setup(
    keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT,
    rotate: bool = typer.Option(False, "--rotate", help="Replace your key. The one before your current key is deleted."),
):
    """Publish your transfer key so that other nodes can send you files."""
    acct, ring, client = _transfer_setup(keystore, deployment, coordinator)
    if rotate:
        ring.rotate()
        client.put_transfer_key(ring.published(_signer(acct)))
    console.print(f"{acct.address} can now receive encrypted files")


@transfer_app.command("send")
@guarded
def transfer_send(
    file: Path = typer.Argument(...),
    to: str = typer.Option(..., help="Wallet address of the receiving node. Get it from them directly."),
    keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT,
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation."),
):
    """Encrypt a file on this computer and send it to one node. The coordinator cannot read it."""
    import tempfile

    from cairn.transfer import seal

    if not file.is_file():
        raise FileNotFoundError(f"{file} is not a file")
    err.print("The receiver gets the full, readable file. If it is training data, its records are then in two places, "
              "and the privacy spent by both nodes adds up.")
    if not yes and not typer.confirm(f"Send {file.name} ({file.stat().st_size:,} bytes) to {to}?"):
        raise typer.Exit(1)
    acct, _, client = _transfer_setup(keystore, deployment, coordinator)
    with tempfile.TemporaryDirectory(prefix="cairn-") as tmp:
        sealed = Path(tmp) / "sealed"
        manifest = seal(file, sealed, acct.address, _signer(acct), client.transfer_key(to), to)
        tid = client.send_file(manifest, sealed)
    console.print(f"sent, id {tid[:12]}. It waits until the other node collects it, or expires.")


@transfer_app.command("inbox")
@guarded
def transfer_inbox(keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT):
    """List files waiting for you. Nothing is downloaded until you ask."""
    from cairn.transfer import TransferError, open_manifest

    _, ring, client = _transfer_setup(keystore, deployment, coordinator)
    t = Table("id", "from", "name", "bytes", "")
    for v in client.transfers():
        try:
            d = open_manifest(v.manifest, ring)
            t.add_row(v.id[:12], v.manifest.sender, d.name, f"{d.size:,}", "already received" if v.id in ring.received else "")
        except TransferError as e:
            t.add_row(v.id[:12], v.manifest.sender, "?", "?", str(e))
    console.print(t if t.row_count else "nothing waiting")


@transfer_app.command("receive")
@guarded
def transfer_receive(
    transfer: str = typer.Argument(..., help="Id from `cairn transfer inbox` (the first characters are enough)."),
    out: Path = typer.Option(Path("."), help="Folder to save into."),
    sender: Optional[str] = typer.Option(None, "--from", help="Refuse it unless this wallet sent it."),
    keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT,
):
    """Download, verify and decrypt one file, then remove it from the coordinator."""
    import tempfile

    from cairn.transfer import TransferError, open_manifest, unseal

    _, ring, client = _transfer_setup(keystore, deployment, coordinator)
    found = [v for v in client.transfers() if len(transfer) >= 6 and v.id.startswith(transfer)]
    if len(found) != 1:
        raise TransferError("no single waiting transfer has that id")
    v = found[0]
    if sender and v.manifest.sender != sender.lower():
        raise TransferError(f"this was sent by {v.manifest.sender}, not {sender}")
    d = open_manifest(v.manifest, ring)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cairn-") as tmp:
        client.fetch_transfer(v, Path(tmp) / "sealed")
        unseal(d, Path(tmp) / "sealed", out / d.name)
    ring.mark_received(v.id)
    client.delete_transfer(v.id)
    console.print(f"saved {out / d.name} ({d.size:,} bytes) from {v.manifest.sender}")


# ------------------------------------------------------------------ witness


@witness_app.command("run")
@guarded
def witness_run(
    keystore: Optional[Path] = KEYSTORE_OPT, deployment: str = DEPLOY_OPT, coordinator: str = COORD_OPT,
    rpc_url: Optional[str] = RPC_OPT,
    state: Optional[Path] = typer.Option(None, help="Where to remember what was checked."),
    interval: float = typer.Option(10.0, help="Seconds between checks."),
    device: str = typer.Option("cpu", help="cpu, cuda or mps."),
):
    """Recompute payouts and replay slashes; sign only what holds up. Ctrl-C to stop."""
    import logging

    from platformdirs import user_data_dir

    from cairn.chain.web3_client import Deployment, Web3Chain
    from cairn.witness import Witness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    acct = _account(keystore)
    path = state or Path(user_data_dir("cairn")) / f"witness-{acct.address.lower()}.json"
    dep = Deployment.load(_deployment_path(deployment))
    own = Web3Chain(dep, "0x" + acct.key.hex().removeprefix("0x"), rpc_url=rpc_url)  # to object to unsigned payouts
    w = Witness(coordinator, acct, _read_chain(deployment, rpc_url), dep.coordinator, path, device=device,
                object_root=own.object_root)
    console.print(f"witness {acct.address} checking {coordinator}")
    w.run(threading.Event(), interval)


# ------------------------------------------------------------------ simulate


@app.command("simulate")
@guarded
def simulate(mode: str = typer.Option("private", help="private or compute"),
             nodes: int = typer.Option(6, help="Number of nodes."), rounds: int = typer.Option(5),
             dropout: bool = typer.Option(False, "--dropout", help="One node goes offline mid-round once."),
             cheater: bool = typer.Option(False, "--cheater", help="One node submits harmful or fake work."),
             donors: int = typer.Option(0, help="Extra nodes that help for free (compute mode)."),
             threads: int = typer.Option(1, help="CPU threads."), seed: int = typer.Option(0)):
    """Run a whole network on this machine: no blockchain, synthetic data, real HTTP."""
    from cairn.node.simulate import print_report, run_simulation

    rep = run_simulation(mode, nodes, rounds, dropout=dropout, cheater=cheater, threads=threads, seed=seed, donors=donors,
                         say=console.print)
    print_report(rep, console.print)


if __name__ == "__main__":
    app()
