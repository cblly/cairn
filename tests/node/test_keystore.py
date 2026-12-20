import json

import pytest

from cairn.node import keystore
from cairn.node.errors import CairnError

HARDHAT_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
HARDHAT_ADDR = "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"


def test_roundtrip_and_no_plaintext_key(tmp_path):
    p = tmp_path / "ks.json"
    addr = keystore.import_keystore(p, HARDHAT_KEY, "pw", scrypt_n=2**4)
    assert addr == HARDHAT_ADDR
    assert HARDHAT_KEY[2:] not in p.read_text()
    assert keystore.keystore_address(p) == HARDHAT_ADDR.lower()
    assert keystore.load_account(p, "pw").address == HARDHAT_ADDR


def test_wrong_password(tmp_path):
    p = tmp_path / "ks.json"
    keystore.create_keystore(p, "right", scrypt_n=2**4)
    with pytest.raises(CairnError, match="wrong password"):
        keystore.load_account(p, "wrong")


def test_refuses_overwrite_and_missing(tmp_path):
    p = tmp_path / "ks.json"
    keystore.create_keystore(p, "x", scrypt_n=2**4)
    with pytest.raises(CairnError, match="already exists"):
        keystore.create_keystore(p, "x", scrypt_n=2**4)
    with pytest.raises(CairnError, match="not found"):
        keystore.load_account(tmp_path / "nope.json", "x")
    json.loads(p.read_text())


def test_password_from_env(monkeypatch):
    monkeypatch.setenv("CAIRN_PASSWORD", "from-env")
    assert keystore.get_password() == "from-env"


def test_no_tty_no_env(monkeypatch):
    monkeypatch.delenv("CAIRN_PASSWORD", raising=False)
    monkeypatch.setattr("sys.stdin", None)
    with pytest.raises(CairnError, match="CAIRN_PASSWORD"):
        keystore.get_password()
