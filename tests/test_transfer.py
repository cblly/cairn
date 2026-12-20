import os

import pytest
from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.node.client import CoordinatorClient
from cairn.node.errors import CoordinatorError
from cairn.protocol import RegisterNodeRequest
from cairn.transfer import (
    CHUNK,
    TAG,
    KeyRing,
    TransferError,
    ciphertext_size,
    manifest_text,
    open_manifest,
    padded,
    safe_name,
    seal,
    unseal,
    verify_key,
)

from .test_witness import TOKEN, Net


class Party:
    def __init__(self, tmp, name):
        self.acct = Account.create()
        self.address = self.acct.address.lower()
        self.path = tmp / f"{name}.transfer"
        self.ring = KeyRing(self.path, self.address, "pw", scrypt_n=1 << 12)

    def sign(self, text):
        return "0x" + bytes(self.acct.sign_message(encode_defunct(text=text)).signature).hex()

    @property
    def key(self):
        return self.ring.published(self.sign)


@pytest.fixture
def pair(tmp_path):
    return Party(tmp_path, "a"), Party(tmp_path, "b")


def send(tmp, a, b, data, name="data.csv"):
    src, box = tmp / name, tmp / "sealed"
    src.write_bytes(data)
    return seal(src, box, a.address, a.sign, b.key, b.address), box


@pytest.mark.parametrize("n", [0, 1, 100, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK, 200_001])
def test_roundtrip(tmp_path, pair, n):
    a, b = pair
    data = os.urandom(n)
    m, box = send(tmp_path, a, b, data)
    assert box.stat().st_size == m.size == ciphertext_size(padded(n))
    d = open_manifest(m, b.ring)
    unseal(d, box, tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == data and d.name == "data.csv"


def test_the_relay_learns_neither_name_nor_content(tmp_path, pair):
    a, b = pair
    m, box = send(tmp_path, a, b, b"patient 17 " * 1000, "diagnoses.csv")
    seen = box.read_bytes() + m.model_dump_json().encode()
    assert b"patient" not in seen and b"diagnoses" not in seen
    assert len({send(tmp_path, a, b, b"x" * k)[0].size for k in range(10_300, 10_400, 10)}) == 1
    assert all(n <= padded(n) <= n * 1.12 + 1 for n in (3, 99, 12_345, 10**9 + 7))


def test_any_change_to_the_ciphertext_is_caught(tmp_path, pair):
    a, b = pair
    m, box = send(tmp_path, a, b, os.urandom(3 * CHUNK))
    d, good, step = open_manifest(m, b.ring), box.read_bytes(), CHUNK + TAG
    flipped = bytearray(good)
    flipped[step + 5] ^= 1
    swapped = good[step : 2 * step] + good[:step] + good[2 * step :]
    for bad in (bytes(flipped), good[:-1], good[: 2 * step], good + b"x", swapped, b""):
        box.write_bytes(bad)
        with pytest.raises(TransferError):
            unseal(d, box, tmp_path / "out")
        assert not list(tmp_path.glob("*out*"))  # nothing half-written is left behind


def test_only_the_recipient_can_open_and_the_sender_is_proven(tmp_path, pair):
    a, b = pair
    eve = Party(tmp_path, "eve")
    m, _ = send(tmp_path, a, b, b"hi")
    with pytest.raises(TransferError, match="someone else"):
        open_manifest(m, eve.ring)
    other = send(tmp_path, a, b, b"hi")[0].wrapped
    for change in ({"sender": eve.address}, {"sha256": "0" * 64}, {"created_at": m.created_at + 1}, {"wrapped": other}):
        with pytest.raises(TransferError, match="not signed"):
            open_manifest(m.model_copy(update=change), b.ring)
    # Eve re-signs the same file as her own: the wrapped key is bound to the real sender
    stolen = m.model_copy(update={"sender": eve.address})
    stolen = stolen.model_copy(update={"signature": eve.sign(manifest_text(stolen))})
    with pytest.raises(TransferError, match="does not open"):
        open_manifest(stolen, b.ring)


def test_the_relay_cannot_substitute_a_key(tmp_path, pair):
    a, b = pair
    eve = Party(tmp_path, "eve")
    (tmp_path / "f").write_bytes(b"x")
    fake = eve.key.model_copy(update={"address": b.address})
    assert not verify_key(fake)
    for k in (fake, eve.key):
        with pytest.raises(TransferError, match="not signed by that wallet"):
            seal(tmp_path / "f", tmp_path / "s", a.address, a.sign, k, b.address)


def test_key_ring_is_encrypted_and_rotation_forgets(tmp_path, pair):
    a, b = pair
    m, _ = send(tmp_path, a, b, b"x")
    b.ring.rotate()
    assert open_manifest(m, KeyRing(b.path, b.address, "pw")).size == 1  # still on its way: opens
    b.ring.rotate()
    with pytest.raises(TransferError, match="since deleted"):
        open_manifest(m, b.ring)
    with pytest.raises(TransferError, match="wrong password"):
        KeyRing(b.path, b.address, "other")
    with pytest.raises(TransferError, match="belongs to"):
        KeyRing(b.path, a.address, "pw")


@pytest.mark.parametrize(
    "bad", ["../../etc/passwd", "C:\\Windows\\x.dll", "nul", "CON.txt", "", "..", "a\x00b", "x\u202egpj.exe", "a:b"]
)
def test_hostile_names_stay_in_the_folder(tmp_path, bad):
    name = safe_name(bad)
    assert (tmp_path / name).resolve().parent == tmp_path.resolve() and not set(name) & set("/\\:\x00\u202e")
    assert name.lower() not in ("nul", "con.txt", "", "..")


def test_existing_files_are_never_overwritten(tmp_path, pair):
    a, b = pair
    m, box = send(tmp_path, a, b, b"new")
    with pytest.raises(TransferError, match="already exists"):
        unseal(open_manifest(m, b.ring), box, tmp_path / "data.csv")


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    n = Net(tmp_path_factory.mktemp("relay"))
    yield n
    n.close()


def join(net, p):
    net.chain.fund(p.address, 2000 * TOKEN)
    net.chain.wallet(p.address).stake(1000 * TOKEN)
    c = CoordinatorClient(net.url, p.acct, audience=net.chain.coordinator_address)
    c.register(RegisterNodeRequest())
    c.put_transfer_key(p.key)
    return c


def refused(status, call):
    with pytest.raises(CoordinatorError) as e:
        call()
    assert e.value.status in status


def test_over_the_network(net, tmp_path, pair):
    a, b = pair
    ca, cb, data = join(net, a), join(net, b), os.urandom(300_000)
    (tmp_path / "d.bin").write_bytes(data)
    m = seal(tmp_path / "d.bin", tmp_path / "s", a.address, a.sign, ca.transfer_key(b.address), b.address)
    tid = ca.send_file(m, tmp_path / "s")
    [v] = cb.transfers()
    assert v.id == tid and ca.transfers() == [] and [x.id for x in ca.transfers("out")] == [tid]
    ce = join(net, Party(tmp_path, "eve"))
    refused([404], lambda: ce.fetch_transfer(v, tmp_path / "e"))
    refused([404], lambda: ce.delete_transfer(tid))
    refused([409], lambda: ca.send_file(m, tmp_path / "s"))
    cb.fetch_transfer(v, tmp_path / "got")
    unseal(open_manifest(v.manifest, b.ring), tmp_path / "got", tmp_path / "plain")
    assert (tmp_path / "plain").read_bytes() == data
    cb.delete_transfer(tid)
    assert cb.transfers() == [] and not (net.rt.data_dir / "transfers" / tid).exists()


def test_relay_limits(net, tmp_path, pair):
    a, b = pair
    ca = join(net, a)
    stranger = CoordinatorClient(net.url, Account.create(), audience=net.chain.coordinator_address)
    refused([403], lambda: stranger.put_transfer_key(b.key))
    refused([404], lambda: ca.transfer_key(b.address))
    cb = join(net, b)
    (tmp_path / "f").write_bytes(b"x" * 100)

    def sealed(key):
        return seal(tmp_path / "f", tmp_path / "s", a.address, a.sign, key, b.address)

    m = sealed(ca.transfer_key(b.address))
    (tmp_path / "other").write_bytes(b"y" * m.size)
    refused([400, 401], lambda: ca.send_file(m, tmp_path / "other"))  # wrong bytes never reach the recipient
    assert cb.transfers() == []
    old = b.key
    b.ring.rotate()
    cb.put_transfer_key(b.key)
    refused([409], lambda: cb.put_transfer_key(old))
    refused([409], lambda: ca.send_file(sealed(old), tmp_path / "s"))
    assert ca.send_file(sealed(b.key), tmp_path / "s")

    def flood():
        for _ in range(net.rt.settings.max_transfers_per_node + 1):
            ca.send_file(sealed(b.key), tmp_path / "s")

    refused([429], flood)
    net.rt.store.run("UPDATE transfers SET expires=0")
    assert cb.transfers() == [] and not list((net.rt.data_dir / "transfers").iterdir())
