"""Encrypted JSON keystores (Ethereum Web3 Secret Storage, via eth-account).

Passwords come from an environment variable or an interactive prompt, never from argv.
Private keys are never printed or logged.
"""

from __future__ import annotations

import getpass
import json
import os
import stat
import sys
from pathlib import Path

from eth_account import Account
from eth_account.signers.local import LocalAccount

from cairn.node.errors import CairnError

PASSWORD_ENV = "CAIRN_PASSWORD"


def get_password(*, confirm: bool = False, env_var: str = PASSWORD_ENV) -> str:
    """Password from `env_var` if set, otherwise a hidden prompt (needs a terminal)."""
    pw = os.environ.get(env_var)
    if pw:
        return pw
    if not sys.stdin or not sys.stdin.isatty():
        raise CairnError(f"no terminal to ask for a password; set the {env_var} environment variable")
    pw = getpass.getpass("Keystore password: ")
    if not pw:
        raise CairnError("empty password")
    if confirm and getpass.getpass("Repeat password: ") != pw:
        raise CairnError("passwords do not match")
    return pw


def create_keystore(path: str | Path, password: str, *, scrypt_n: int | None = None) -> str:
    """Generate a new key, write it encrypted to `path`, return the checksum address."""
    path = Path(path)
    if path.exists():
        raise CairnError(f"{path} already exists; refusing to overwrite a keystore")
    if not password:
        raise CairnError("empty password")
    acct = Account.create()
    _write(path, acct.key, password, scrypt_n)
    return acct.address


def import_keystore(path: str | Path, private_key: str, password: str, *, scrypt_n: int | None = None) -> str:
    """Encrypt an existing key (for example a Hardhat dev key in tests) into a keystore."""
    path = Path(path)
    if path.exists():
        raise CairnError(f"{path} already exists; refusing to overwrite a keystore")
    acct = Account.from_key(private_key)
    _write(path, acct.key, password, scrypt_n)
    return acct.address


def _write(path: Path, key: bytes, password: str, scrypt_n: int | None) -> None:
    kwargs = {}
    if scrypt_n is not None:
        kwargs["iterations"] = scrypt_n
    data = Account.encrypt(key, password, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    try:
        tmp.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(tmp, path)


def keystore_address(path: str | Path) -> str:
    """Address of a keystore without decrypting it."""
    data = _read(Path(path))
    addr = data.get("address")
    if not addr:
        raise CairnError(f"{path} has no address field")
    return "0x" + addr.lower().removeprefix("0x")


def load_account(path: str | Path, password: str) -> LocalAccount:
    data = _read(Path(path))
    try:
        key = Account.decrypt(data, password)
    except ValueError as e:
        raise CairnError("wrong password or corrupt keystore") from e
    return Account.from_key(key)


def _read(path: Path) -> dict:
    if not path.exists():
        raise CairnError(f"keystore {path} not found; create one with `cairn wallet new`")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CairnError(f"cannot read keystore {path}: {e}") from e
