"""Datasets: construction, deterministic serialisation and hostile-input parsing."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import zipfile
from dataclasses import dataclass

import numpy as np
from numpy.lib import format as npformat

from cairn.protocol import ModelSpec

MAX_NPZ_BYTES = 256 * 1024 * 1024  # compressed/stored size of the whole archive
MAX_ARRAY_BYTES = 512 * 1024 * 1024  # declared size of any one array
MAX_TOTAL_BYTES = 768 * 1024 * 1024  # declared size of all arrays together
MAX_RECORDS = 50_000_000
MAX_COMPRESSION_RATIO = 200  # zip-bomb guard
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
_MAX_HEADER = 4096


class DataError(ValueError):
    """Raised for any malformed or hostile dataset."""


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray  # float32 (n, *input_shape)
    y: np.ndarray  # int64 (n,)

    def __post_init__(self) -> None:
        if not isinstance(self.x, np.ndarray) or not isinstance(self.y, np.ndarray):
            raise DataError("x and y must be numpy arrays")
        if self.x.dtype != np.float32:
            raise DataError(f"x must be float32, got {self.x.dtype}")
        if self.y.dtype != np.int64:
            raise DataError(f"y must be int64, got {self.y.dtype}")
        if self.x.ndim < 2 or self.y.ndim != 1 or self.x.shape[0] != self.y.shape[0]:
            raise DataError("x must be (n, ...) and y must be (n,) with matching n")

    def __len__(self) -> int:
        return int(self.y.shape[0])


def check_tokens(spec: ModelSpec, x: np.ndarray) -> None:
    """Token ids are stored as float32. Anything else would index outside the embedding table."""
    if not (x == np.floor(x)).all() or float(x.min()) < 0 or float(x.max()) >= spec.vocab_size:
        raise DataError("token ids must be whole numbers from 0 to vocab_size - 1")


# ----------------------------------------------------------------------- serialisation


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    npformat.write_array(buf, np.ascontiguousarray(arr), version=(1, 0), allow_pickle=False)
    return buf.getvalue()


def to_npz_bytes(ds: Dataset) -> bytes:
    """Byte-for-byte deterministic: fixed member order, timestamps and no compression."""
    x = np.ascontiguousarray(ds.x, dtype="<f4")
    y = np.ascontiguousarray(ds.y, dtype="<i8")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for name, arr in (("x.npy", x), ("y.npy", y)):
            info = zipfile.ZipInfo(name, date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            info.create_system = 3
            zf.writestr(info, _npy_bytes(arr))
    return out.getvalue()


def _read_member(zf: zipfile.ZipFile, name: str, want_dtype: str) -> np.ndarray:
    try:
        info = zf.getinfo(name)
    except KeyError:
        raise DataError(f"archive is missing {name}") from None
    if info.file_size > MAX_ARRAY_BYTES:
        raise DataError(f"{name} is too large")
    if info.compress_size > 0 and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
        raise DataError(f"{name} has a suspicious compression ratio")
    if info.flag_bits & 0x1:
        raise DataError("encrypted archive members are not allowed")
    with zf.open(info) as f:
        try:
            version = npformat.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = npformat.read_array_header_1_0(f, max_header_size=_MAX_HEADER)
            elif version == (2, 0):
                shape, fortran, dtype = npformat.read_array_header_2_0(f, max_header_size=_MAX_HEADER)
            else:
                raise DataError(f"unsupported npy version {version}")
        except DataError:
            raise
        except Exception as e:  # numpy raises ValueError/SyntaxError on garbage headers
            raise DataError(f"bad npy header in {name}") from e
        if dtype.hasobject or dtype.str != want_dtype:
            raise DataError(f"{name} must have dtype {want_dtype}, got {dtype.str}")
        if fortran:
            raise DataError(f"{name} must be C-ordered")
        if len(shape) < 1 or len(shape) > 4 or any((not isinstance(d, int)) or d < 0 for d in shape):
            raise DataError(f"{name} has an invalid shape")
        count = 1
        for d in shape:
            count *= d
            if count > MAX_ARRAY_BYTES:
                raise DataError(f"{name} is too large")
        nbytes = count * dtype.itemsize
        if nbytes > MAX_ARRAY_BYTES or nbytes > info.file_size:
            raise DataError(f"{name} declares more data than the archive holds")
        data = f.read(nbytes)
        if len(data) != nbytes or f.read(1):
            raise DataError(f"{name} has the wrong amount of data")
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def from_npz_bytes(raw: bytes, spec: ModelSpec | None = None) -> Dataset:
    """Parse untrusted bytes. Never unpickles; every bound is checked before allocation."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise DataError("expected bytes")
    raw = bytes(raw)
    if len(raw) > MAX_NPZ_BYTES:
        raise DataError("archive too large")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except (zipfile.BadZipFile, OSError, ValueError) as e:
        raise DataError("not a valid npz archive") from e
    with zf:
        names = [i.filename for i in zf.infolist()]
        if sorted(names) != ["x.npy", "y.npy"]:
            raise DataError("archive must contain exactly x.npy and y.npy")
        if sum(i.file_size for i in zf.infolist()) > MAX_TOTAL_BYTES:
            raise DataError("archive too large when decompressed")
        x = _read_member(zf, "x.npy", "<f4")
        y = _read_member(zf, "y.npy", "<i8")
    if y.ndim != 1:
        raise DataError("y must be one-dimensional")
    if x.ndim < 2:
        raise DataError("x must have shape (n, ...)")
    n = y.shape[0]
    if x.shape[0] != n:
        raise DataError("x and y have different lengths")
    if n < 1 or n > MAX_RECORDS:
        raise DataError("record count out of range")
    if not np.isfinite(x).all():
        raise DataError("x contains NaN or infinity")
    if int(y.min()) < 0:
        raise DataError("labels must be non-negative")
    if spec is not None:
        if tuple(x.shape[1:]) != tuple(spec.input_shape):
            raise DataError(f"x has shape {x.shape[1:]}, model expects {tuple(spec.input_shape)}")
        if int(y.max()) >= spec.num_classes:
            raise DataError("label outside [0, num_classes)")
        if spec.arch == "transformer":
            check_tokens(spec, x)
    return Dataset(x=x.astype(np.float32, copy=False), y=y.astype(np.int64, copy=False))


# ----------------------------------------------------------------------------- csv


def load_csv(
    path: str, features: list[str], label: str, classes: list[str] | None = None
) -> Dataset:
    """Numeric feature columns plus a label column mapped to class indices.

    With `classes`, labels must be among them (index = position). Without, classes are the
    sorted distinct labels.
    """
    if not features:
        raise DataError("need at least one feature column")
    if label in features:
        raise DataError("label column cannot also be a feature")
    if len(set(features)) != len(features):
        raise DataError("duplicate feature columns")
    rows_x: list[list[float]] = []
    labels: list[str] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in [*features, label] if c not in (reader.fieldnames or [])]
        if missing:
            raise DataError(f"columns not in csv: {missing}")
        for lineno, row in enumerate(reader, start=2):
            try:
                vals = [float(row[c]) for c in features]
            except (TypeError, ValueError):
                raise DataError(f"line {lineno}: non-numeric feature value") from None
            if not all(math.isfinite(v) for v in vals):
                raise DataError(f"line {lineno}: non-finite feature value")
            lab = row[label]
            if lab is None or lab == "":
                raise DataError(f"line {lineno}: missing label")
            rows_x.append(vals)
            labels.append(lab)
    if not rows_x:
        raise DataError("csv has no rows")
    cls = list(classes) if classes is not None else sorted(set(labels))
    if len(set(cls)) != len(cls):
        raise DataError("duplicate classes")
    index = {c: i for i, c in enumerate(cls)}
    try:
        y = np.array([index[v] for v in labels], dtype=np.int64)
    except KeyError as e:
        raise DataError(f"label {e.args[0]!r} not among classes") from None
    return Dataset(x=np.asarray(rows_x, dtype=np.float32), y=y)


def fingerprint(ds: Dataset) -> str:
    """sha256 over shapes, dtypes and the raw bytes; equal data gives an equal fingerprint."""
    h = hashlib.sha256()
    h.update(b"cairn-dataset-v1")
    for arr, dt in ((ds.x, "<f4"), (ds.y, "<i8")):
        h.update(repr((arr.shape, dt)).encode())
        h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    return h.hexdigest()
