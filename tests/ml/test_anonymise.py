import csv
import random
from collections import Counter, defaultdict

import pytest

import cairn.privacy.anonymise as anon
from cairn.privacy.anonymise import AnonymisationError, anonymise_csv


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        r = list(csv.reader(fh))
    return r[0], r[1:]


def class_sizes(path, quasi):
    header, rows = read_csv(path)
    idx = [header.index(c) for c in quasi]
    return Counter(tuple(r[i] for i in idx) for r in rows)


def synthetic(path, n=600, seed=1, sensitive=True):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        age = rnd.randint(18, 90)
        zipc = f"{rnd.choice(['SW1', 'SW2', 'E1', 'E2', 'N1', 'N2', 'W1'])}{rnd.randint(1, 9)}"
        sex = rnd.choice(["F", "M", "X"] if rnd.random() < 0.02 else ["F", "M"])
        disease = rnd.choice(["flu", "cold", "asthma", "diabetes"])
        rows.append(
            [f"Person {i}", f"person{i}@example.com", f"07700 9{i:05d}", age, zipc, sex, disease, rnd.randint(0, 10**6)]
        )
    write_csv(path, ["name", "email", "phone", "age", "zip", "sex", "disease", "member_no"], rows)


def test_basic_k_anonymity(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    synthetic(src)
    rep = anonymise_csv(src, dst, drop=["name", "email", "phone", "member_no"], quasi=["age", "zip", "sex"], k=5)
    header, rows = read_csv(dst)
    assert header == ["age", "zip", "sex", "disease"]
    assert rep.verified and rep.rows_in == 600 and rep.rows_out == len(rows)
    assert rep.rows_suppressed == 600 - len(rows)
    assert rep.rows_suppressed <= 0.05 * 600
    sizes = class_sizes(dst, ["age", "zip", "sex"])
    assert min(sizes.values()) >= 5 and rep.smallest_class == min(sizes.values())
    assert rep.classes == len(sizes)
    text = dst.read_text()
    assert "@" not in text and "Person" not in text and "07700" not in text
    assert set(rep.generalisation) == {"age", "zip", "sex"}
    assert rep.summary()


def test_numeric_binning_labels(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(src, ["age", "d"], [[20 + i % 40, "x"] for i in range(400)])
    rep = anonymise_csv(src, dst, drop=[], quasi=["age"], k=10)
    _, rows = read_csv(dst)
    vals = {r[0] for r in rows}
    assert all(v.startswith("[") or v in ("*", "?") or v.isdigit() for v in vals)
    assert min(class_sizes(dst, ["age"]).values()) >= 10
    assert "age" in rep.generalisation


def test_raw_values_kept_when_already_anonymous(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(src, ["sex", "v"], [["F", i] for i in range(20)] + [["M", i] for i in range(20)])
    rep = anonymise_csv(src, dst, drop=[], quasi=["sex"], k=5)
    assert rep.rows_suppressed == 0 and rep.generalisation["sex"] == "unchanged"
    assert read_csv(dst)[1][0][0] in ("F", "M")


def test_categorical_rare_values_grouped_or_suppressed(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    rows = [["common_a"]] * 60 + [["common_b"]] * 60 + [[f"rare{i}"] for i in range(10)]
    write_csv(src, ["job"], rows)
    anonymise_csv(src, dst, drop=[], quasi=["job"], k=5)
    _, out = read_csv(dst)
    vals = Counter(r[0] for r in out)
    assert all(v >= 5 for v in vals.values())
    assert not any(k.startswith("rare") for k in vals)


def test_small_classes_suppressed_not_leaked(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    rows = [["A", "1"]] * 50 + [["B", "2"]] * 50 + [["C", "3"]]  # one unique person
    write_csv(src, ["g", "v"], rows)
    rep = anonymise_csv(src, dst, drop=[], quasi=["g"], k=5)
    assert rep.rows_suppressed == 1
    assert "C" not in dst.read_text()


def test_l_diversity(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    rnd = random.Random(3)
    rows = []
    for g in "ABCD":
        for i in range(40):
            rows.append([g, rnd.choice(["flu", "cold", "hiv"]) if g != "D" else "hiv"])  # D is homogeneous
    write_csv(src, ["g", "dx"], rows)
    # default: generalising (merging all groups) is preferred to deleting 25% of the rows
    rep = anonymise_csv(src, dst, drop=[], quasi=["g"], k=5, sensitive="dx", l=2)
    _, out = read_csv(dst)
    by = defaultdict(set)
    for r in out:
        by[r[0]].add(r[1])
    assert all(len(v) >= 2 for v in by.values()) and rep.min_sensitive_diversity >= 2
    # with a generous suppression budget the homogeneous group is removed instead
    dst2 = tmp_path / "out2.csv"
    rep2 = anonymise_csv(src, dst2, drop=[], quasi=["g"], k=5, sensitive="dx", l=2, max_suppression=0.3)
    _, out2 = read_csv(dst2)
    by2 = defaultdict(set)
    for r in out2:
        by2[r[0]].add(r[1])
    assert set(by2) == {"A", "B", "C"} and all(len(v) >= 2 for v in by2.values())
    assert rep2.rows_suppressed == 40 and rep2.generalisation["g"] == "unchanged"
    with pytest.raises(AnonymisationError, match="sensitive"):
        anonymise_csv(src, tmp_path / "o2.csv", drop=[], quasi=["g"], k=5, l=2)


def test_l_diversity_impossible(tmp_path):
    src = tmp_path / "in.csv"
    write_csv(src, ["g", "dx"], [["A", "hiv"]] * 100)
    dst = tmp_path / "o.csv"
    with pytest.raises(AnonymisationError):
        anonymise_csv(src, dst, drop=[], quasi=["g"], k=5, sensitive="dx", l=2)
    assert not dst.exists()


def test_warnings_for_undeclared_identifiers(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    synthetic(src)
    rep = anonymise_csv(src, dst, drop=[], quasi=["sex"], k=5)  # forgot to drop everything
    joined = " | ".join(rep.warnings)
    assert "'email'" in joined and "email" in joined.lower()
    assert "'phone'" in joined
    assert "'name'" in joined  # nearly unique
    assert "'member_no'" in joined
    assert not any("'disease'" in w for w in rep.warnings)
    assert not any("'sex'" in w for w in rep.warnings)


def test_no_warnings_when_clean(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    synthetic(src)
    rep = anonymise_csv(src, dst, drop=["name", "email", "phone", "member_no"], quasi=["age", "zip", "sex"], k=5)
    assert rep.warnings == []


def test_missing_values(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    rows = [[("" if i % 7 == 0 else 30 + i % 10), "F" if i % 2 else ""] for i in range(210)]
    write_csv(src, ["age", "sex"], rows)
    rep = anonymise_csv(src, dst, drop=[], quasi=["age", "sex"], k=5)
    assert rep.verified
    assert min(class_sizes(dst, ["age", "sex"]).values()) >= 5


def test_impossible_k_raises_and_writes_nothing(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(src, ["a"], [[i] for i in range(4)])
    with pytest.raises(AnonymisationError):
        anonymise_csv(src, dst, drop=[], quasi=["a"], k=5)
    assert not dst.exists()


def test_verification_failure_aborts_and_keeps_existing_output(tmp_path, monkeypatch):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    synthetic(src, n=200)
    dst.write_text("precious\n")
    monkeypatch.setattr(anon, "_bad_rows", lambda *a, **k: set())  # sabotage the suppression step
    with pytest.raises(AnonymisationError, match="verification failed"):
        anonymise_csv(src, dst, drop=["name", "email", "phone"], quasi=["age", "zip", "member_no"], k=50)
    assert dst.read_text() == "precious\n"
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


@pytest.mark.parametrize(
    "kw",
    [
        dict(drop=[], quasi=["g"], k=1),
        dict(drop=[], quasi=["g"], k=2.5),
        dict(drop=[], quasi=["g"], k=True),
        dict(drop=[], quasi=[], k=3),
        dict(drop=["nope"], quasi=["g"], k=3),
        dict(drop=["g"], quasi=["g"], k=3),
        dict(drop=[], quasi=["g"], k=3, sensitive="nope"),
        dict(drop=[], quasi=["g"], k=3, sensitive="g"),
        dict(drop=[], quasi=["g", "g"], k=3),
        dict(drop=[], quasi=["g"], k=3, l=0),
        dict(drop=[], quasi=["g"], k=3, max_suppression=1.5),
        dict(drop=[], quasi={"g": "weird"}, k=3),
    ],
)
def test_bad_arguments(tmp_path, kw):
    src = tmp_path / "in.csv"
    write_csv(src, ["g", "v"], [["a", 1]] * 20)
    with pytest.raises(AnonymisationError):
        anonymise_csv(src, tmp_path / "o.csv", **kw)


def test_same_path_and_ragged_rows(tmp_path):
    src = tmp_path / "in.csv"
    write_csv(src, ["g"], [["a"]] * 10)
    with pytest.raises(AnonymisationError):
        anonymise_csv(src, src, drop=[], quasi=["g"], k=2)
    src.write_text("g,h\na,1\nb\n")
    with pytest.raises(AnonymisationError, match="fields"):
        anonymise_csv(src, tmp_path / "o.csv", drop=[], quasi=["g"], k=2)
    src.write_text("")
    with pytest.raises(AnonymisationError):
        anonymise_csv(src, tmp_path / "o.csv", drop=[], quasi=["g"], k=2)


def test_forced_treatment(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(src, ["code"], [[str(i % 3)] for i in range(90)])
    anonymise_csv(src, dst, drop=[], quasi={"code": "categorical"}, k=5)
    with pytest.raises(AnonymisationError, match="not numeric"):
        write_csv(src, ["code"], [["a"]] * 20)
        anonymise_csv(src, dst, drop=[], quasi={"code": "numeric"}, k=5)


def test_property_random_tables_always_verify(tmp_path):
    rnd = random.Random(11)
    for trial in range(12):
        src, dst = tmp_path / f"in{trial}.csv", tmp_path / f"out{trial}.csv"
        n = rnd.randint(30, 300)
        rows = [
            [rnd.randint(0, 100) if rnd.random() > 0.05 else "", rnd.choice("abcdefgh"), rnd.random() * 1000, rnd.choice(["u", "v", "w"])]
            for _ in range(n)
        ]
        write_csv(src, ["a", "b", "c", "s"], rows)
        k = rnd.choice([2, 3, 5, 10])
        try:
            rep = anonymise_csv(src, dst, drop=[], quasi=["a", "b", "c"], k=k, sensitive="s", l=rnd.choice([1, 2]))
        except AnonymisationError:
            assert not dst.exists()
            continue
        assert min(class_sizes(dst, ["a", "b", "c"]).values()) >= k
        assert rep.verified
