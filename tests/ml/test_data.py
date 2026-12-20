import io
import zipfile

import numpy as np
import pytest
from numpy.lib import format as npformat

from cairn.ml.data import (
    DataError,
    Dataset,
    fingerprint,
    from_npz_bytes,
    load_csv,
    to_npz_bytes,
)
from cairn.protocol import ModelSpec

SPEC = ModelSpec(arch="mlp", input_shape=[3], num_classes=4, hidden=[8])


def make_ds(n=20, d=3, seed=0, classes=4):
    r = np.random.default_rng(seed)
    return Dataset(
        x=r.normal(size=(n, d)).astype(np.float32), y=r.integers(0, classes, n).astype(np.int64)
    )


def npy(arr) -> bytes:
    b = io.BytesIO()
    npformat.write_array(b, arr, allow_pickle=False)
    return b.getvalue()


def zipped(members: dict[str, bytes], compress=zipfile.ZIP_STORED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compress) as zf:
        for k, v in members.items():
            zf.writestr(k, v)
    return out.getvalue()


def raw_header(descr: str, shape: tuple, fortran=False) -> bytes:
    h = f"{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': {shape!r}, }}"
    h = h.encode("latin1")
    pad = (64 - (10 + len(h) + 1) % 64) % 64
    h = h + b" " * pad + b"\n"
    return b"\x93NUMPY\x01\x00" + len(h).to_bytes(2, "little") + h


def test_roundtrip_and_determinism():
    ds = make_ds()
    raw = to_npz_bytes(ds)
    assert raw == to_npz_bytes(Dataset(ds.x.copy(), ds.y.copy()))
    back = from_npz_bytes(raw, SPEC)
    assert np.array_equal(back.x, ds.x) and np.array_equal(back.y, ds.y)
    assert back.x.dtype == np.float32 and back.y.dtype == np.int64
    assert fingerprint(back) == fingerprint(ds)


def test_fingerprint_sensitive():
    ds = make_ds()
    x2 = ds.x.copy()
    x2[0, 0] += 1e-6
    assert fingerprint(ds) != fingerprint(Dataset(x2, ds.y))
    y2 = ds.y.copy()
    y2[0] = (y2[0] + 1) % 4
    assert fingerprint(ds) != fingerprint(Dataset(ds.x, y2))
    assert len(fingerprint(ds)) == 64
    assert fingerprint(Dataset(ds.x.reshape(20, 3, 1), ds.y)) != fingerprint(ds)


def test_dataset_validates_types():
    with pytest.raises(DataError):
        Dataset(np.zeros((3, 2), dtype=np.float64), np.zeros(3, dtype=np.int64))
    with pytest.raises(DataError):
        Dataset(np.zeros((3, 2), dtype=np.float32), np.zeros(4, dtype=np.int64))


def test_spec_checks():
    ds = make_ds()
    with pytest.raises(DataError, match="shape"):
        from_npz_bytes(to_npz_bytes(ds), ModelSpec(arch="logreg", input_shape=[4], num_classes=4))
    with pytest.raises(DataError, match="label"):
        from_npz_bytes(to_npz_bytes(ds), ModelSpec(arch="logreg", input_shape=[3], num_classes=2))


def test_rejects_pickle_object_arrays():
    obj = np.array([{"a": 1}, {"b": 2}], dtype=object)
    buf = io.BytesIO()
    npformat.write_array(buf, obj, allow_pickle=True)
    raw = zipped({"x.npy": buf.getvalue(), "y.npy": npy(np.zeros(2, dtype=np.int64))})
    with pytest.raises(DataError):
        from_npz_bytes(raw)


@pytest.mark.parametrize(
    "x,y",
    [
        (np.zeros((4, 3), dtype=np.float64), np.zeros(4, dtype=np.int64)),
        (np.zeros((4, 3), dtype=np.float32), np.zeros(4, dtype=np.int32)),
        (np.zeros((4, 3), dtype=np.float32), np.zeros((4, 1), dtype=np.int64)),
        (np.zeros((4, 3), dtype=np.float32), np.zeros(5, dtype=np.int64)),
        (np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.int64)),
        (np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.int64)),
        (np.full((4, 3), np.nan, dtype=np.float32), np.zeros(4, dtype=np.int64)),
        (np.full((4, 3), np.inf, dtype=np.float32), np.zeros(4, dtype=np.int64)),
        (np.zeros((4, 3), dtype=np.float32), np.array([0, 1, -1, 2], dtype=np.int64)),
    ],
)
def test_rejects_bad_arrays(x, y):
    with pytest.raises(DataError):
        from_npz_bytes(zipped({"x.npy": npy(x), "y.npy": npy(y)}))


def test_rejects_structure_problems():
    x, y = npy(np.zeros((2, 3), dtype=np.float32)), npy(np.zeros(2, dtype=np.int64))
    for bad in (
        b"",
        b"not a zip",
        zipped({"x.npy": x}),
        zipped({"x.npy": x, "y.npy": y, "z.npy": y}),
        zipped({"x.npy": x, "../y.npy": y}),
        zipped({"x.npy": b"garbage", "y.npy": y}),
        zipped({"x.npy": x[:40], "y.npy": y}),  # truncated data
        zipped({"x.npy": x, "y.npy": y})[:-30],  # truncated archive
    ):
        with pytest.raises(DataError):
            from_npz_bytes(bad)
    with pytest.raises(DataError):
        from_npz_bytes("string")  # type: ignore[arg-type]


def test_rejects_header_lying_about_shape():
    huge = raw_header("<f4", (10**12, 3)) + b"\x00" * 12
    with pytest.raises(DataError):
        from_npz_bytes(zipped({"x.npy": huge, "y.npy": npy(np.zeros(1, dtype=np.int64))}))
    # header claims more than the member holds
    lie = raw_header("<f4", (1000, 3)) + b"\x00" * 24
    with pytest.raises(DataError):
        from_npz_bytes(zipped({"x.npy": lie, "y.npy": npy(np.zeros(1000, dtype=np.int64))}))
    # header claims fewer than the member holds
    short = raw_header("<f4", (1, 3)) + b"\x00" * 48
    with pytest.raises(DataError):
        from_npz_bytes(zipped({"x.npy": short, "y.npy": npy(np.zeros(1, dtype=np.int64))}))
    with pytest.raises(DataError):
        from_npz_bytes(
            zipped({"x.npy": raw_header("<f4", (2, 3), fortran=True) + bytes(24), "y.npy": npy(np.zeros(2, dtype=np.int64))})
        )


def test_zip_bomb_rejected_without_allocating():
    n = 30_000_000  # 120 MB of float32 zeros deflates to ~120 KB
    bomb_x = raw_header("<f4", (n // 3, 3)) + bytes(4 * n)
    raw = zipped({"x.npy": bomb_x, "y.npy": npy(np.zeros(n // 3, dtype=np.int64))}, zipfile.ZIP_DEFLATED)
    assert len(raw) < 2_000_000
    with pytest.raises(DataError, match="compression ratio"):
        from_npz_bytes(raw)


def test_oversized_archive_rejected(monkeypatch):
    import cairn.ml.data as d

    monkeypatch.setattr(d, "MAX_NPZ_BYTES", 100)
    with pytest.raises(DataError, match="too large"):
        from_npz_bytes(to_npz_bytes(make_ds()))


def test_declared_size_cap(monkeypatch):
    import cairn.ml.data as d

    raw = to_npz_bytes(make_ds())
    monkeypatch.setattr(d, "MAX_ARRAY_BYTES", 100)
    with pytest.raises(DataError):
        from_npz_bytes(raw)


def test_load_csv(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("a,b,lab\n1,2.5,cat\n3,4,dog\n5,6,cat\n")
    ds = load_csv(str(p), ["a", "b"], "lab")
    assert ds.x.dtype == np.float32 and ds.x.shape == (3, 2)
    assert ds.y.tolist() == [0, 1, 0]
    ds2 = load_csv(str(p), ["a"], "lab", classes=["dog", "cat"])
    assert ds2.y.tolist() == [1, 0, 1]
    with pytest.raises(DataError):
        load_csv(str(p), ["a"], "lab", classes=["dog"])
    with pytest.raises(DataError):
        load_csv(str(p), ["zzz"], "lab")
    with pytest.raises(DataError):
        load_csv(str(p), ["lab"], "lab")
    bad = tmp_path / "bad.csv"
    bad.write_text("a,lab\nnan,x\n")
    with pytest.raises(DataError):
        load_csv(str(bad), ["a"], "lab")
    bad.write_text("a,lab\nfoo,x\n")
    with pytest.raises(DataError):
        load_csv(str(bad), ["a"], "lab")
    bad.write_text("a,lab\n1,\n")
    with pytest.raises(DataError):
        load_csv(str(bad), ["a"], "lab")
