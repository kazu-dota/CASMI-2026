import json
import time

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from competition import pop_fill
from competition.kaggle.pop_fill import build as pf_build


def key(s: str) -> str | None:
    return s.lower() if s else None


def test_merge_keeps_head_inserts_then_old_tail():
    old = ["A", "B", "C", "D"]
    assert pop_fill.merge(old, ["X", "Y", "Z"], keep=1, k=2, key=key) == [
        "A",
        "X",
        "Y",
        "B",
        "C",
        "D",
    ]
    assert pop_fill.merge(old, ["X", "Y"], keep=2, k=5, key=key) == ["A", "B", "X", "Y", "C", "D"]


def test_merge_never_repeats_a_key_and_cuts_at_25():
    # "b" is the old "B" by key: it takes the probe position and is not repeated in the tail
    assert pop_fill.merge(["A", "B", "C"], ["b", "X", "a"], keep=1, k=5, key=key) == [
        "A",
        "b",
        "X",
        "C",
    ]
    old = [f"o{i}" for i in range(25)]
    out = pop_fill.merge(old, [f"x{i}" for i in range(20)], keep=1, k=12, key=key)
    assert len(out) == 25 and out[0] == "o0" and out[1:13] == [f"x{i}" for i in range(12)]
    assert len(set(out)) == 25


def test_merge_unparsable_smiles_is_its_own_identity():
    assert pop_fill.merge(
        ["A", "zz"], ["zz", "Q"], keep=1, k=2, key=lambda s: None if s == "zz" else s
    ) == [
        "A",
        "zz",
        "Q",
    ]


def test_apply_only_changes_weak_lists_unless_asked():
    final = {"w": ["A", "B", "C"], "n": ["A", "B", "C"], "e": ["A"]}
    extra = {"w": ["X"], "n": ["X"], "e": []}
    out = pop_fill.apply(final, extra, {"w"}, key)
    assert out == {"w": ["A", "X", "B", "C"]}
    out = pop_fill.apply(final, extra, {"w"}, key, other_keep=2, other_k=3)
    assert out == {"w": ["A", "X", "B", "C"], "n": ["A", "B", "X", "C"]}


def test_apply_keeps_the_leader_everywhere():
    final = {m: [f"{m}{i}" for i in range(25)] for m in "ab"}
    extra = {m: [f"x{m}{i}" for i in range(30)] for m in "ab"}
    out = pop_fill.apply(final, extra, {"a"}, key, other_keep=3)
    assert all(v[0] == final[m][0] and len(v) == 25 for m, v in out.items())


def test_cell_source_has_no_placeholders_and_compiles():
    for v in pf_build.VARIANTS.values():
        src = pf_build.cell_source(**v["params"])
        assert "#" not in "".join(
            ln for ln in src.splitlines() if ln.rstrip().endswith("#WEAK_KEEP#")
        )
        for tag in (
            "#POP_PROBE_SRC#",
            "#POP_FILL_SRC#",
            "#WEAK_KEEP#",
            "#WEAK_K#",
            "#OTHER_KEEP#",
            "#OTHER_K#",
        ):
            assert tag not in src
        compile(src, "cell", "exec")


def _mass(smiles: str) -> float:
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles))


def test_cell_runs_end_to_end_on_a_toy_table(tmp_path):
    isomers = {"CC(C)CO": 20, "CCCCO": 10, "CCC(C)O": 5, "CC(C)(C)O": 1}  # all C4H10O
    table = pd.DataFrame(
        {
            "ik14": [f"K{i}" for i in range(len(isomers))],
            "smiles": list(isomers),
            "mono_mass": [_mass(s) for s in isomers],
            "pubchem_substances": list(isomers.values()),
        }
    )
    kt = tmp_path / "input" / "datasets" / "x" / "casmi26-natural-product-knowledge-table"
    kt.mkdir(parents=True)
    table.to_parquet(kt / "natural_products.parquet")
    comp, work = tmp_path / "comp", tmp_path / "work"
    comp.mkdir()
    work.mkdir()
    m = _mass("CCCCO")
    pd.DataFrame(
        {
            "molecule_id": ["w", "n"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "precursor_mz": [m + 1.007276, m + 1.007276],
        }
    ).to_parquet(comp / "test.parquet")
    old = "CCCCO;CCOCC;C"
    pd.DataFrame({"molecule_id": ["w", "n"], "smiles": [old, old]}).to_csv(
        work / "submission.csv", index=False
    )
    (work / "frozen_candidate_evidence.parquet").write_bytes(b"x")  # only its existence is read

    src = pf_build.cell_source(weak_keep=1, weak_k=12, other_keep=None, other_k=8)
    src = src.replace("/kaggle/input", (tmp_path / "input").as_posix())
    src = src.replace("work='/kaggle/working'", f"work={work.as_posix()!r}")
    ns = {
        "IS_RERUN": True,
        "NB_T0": time.time(),
        "COMP": comp,
        "_weak_group": lambda work: {"w"},
    }
    exec(compile(src, "fill_cell", "exec"), ns)  # noqa: S102

    res = pd.read_csv(work / "submission.csv", dtype=str)
    got = dict(zip(res.molecule_id, res.smiles, strict=True))
    assert got["w"] == "CCCCO;CC(C)CO;CCC(C)O;CC(C)(C)O;CCOCC;C"
    assert got["n"] == old
    assert (work / "submission_pre_popfill.csv").is_file()
    audit = json.loads((work / "pop_fill_audit.json").read_text())
    assert audit["written"] == 1 and audit["n_weak"] == 1 and audit["reason"] is None


def test_cell_dry_run_never_writes_submission(tmp_path):
    comp, work = tmp_path / "comp", tmp_path / "work"
    comp.mkdir()
    work.mkdir()
    pd.DataFrame({"molecule_id": ["a"], "adduct": ["[M+H]+"], "precursor_mz": [75.08]}).to_parquet(
        comp / "test.parquet"
    )
    pd.DataFrame({"molecule_id": ["a"], "smiles": ["CCO"]}).to_csv(
        work / "submission.csv", index=False
    )
    src = pf_build.cell_source(weak_keep=1, weak_k=12, other_keep=None, other_k=8)
    src = src.replace("/kaggle/input", (tmp_path / "input").as_posix()).replace(
        "work='/kaggle/working'", f"work={work.as_posix()!r}"
    )
    ns = {"IS_RERUN": False, "NB_T0": time.time(), "COMP": comp}
    exec(compile(src, "fill_cell", "exec"), ns)  # noqa: S102
    # no pipeline evidence and no table: a dry run that records why and leaves the file as it was
    assert (work / "submission.csv").read_text().splitlines() == ["molecule_id,smiles", "a,CCO"]
    audit = json.loads((work / "pop_fill_audit.json").read_text())
    assert audit["written"] == 0 and "natural_products" in audit["reason"]
    assert audit["weak_source"].startswith("dry run")
    assert not (work / "submission_pre_popfill.csv").exists()
