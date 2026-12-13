"""固定した公開 Notebook の照合段階を同じ入力で再実行する。"""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem

from competition.kaggle.promotion.build import load_original, overlay

EXP = "93-promotion-audit"
DEST = Path("experiments") / EXP


def replay(base, libs, source, label):
    if label not in {"ext", "ext_restored", "val_np", "val_np_restored"}:
        raise ValueError("unknown replay")
    _, nb = load_original(base)
    _, code = overlay(nb)
    dest = DEST / "artifacts" / label
    dest.mkdir(parents=True, exist_ok=True)
    query = "cv_test.parquet" if label.startswith("ext") else "test.parquet"
    shutil.copyfile(source / query, dest / "effective_query_spectra.parquet")
    frozen = "frozen_candidate_evidence.parquet"
    shutil.copyfile(source / frozen, dest / frozen)
    shutil.copyfile(source / "submission_pre_apex_extlib.csv", dest / "submission.csv")
    excluded = set()
    if not label.endswith("_restored"):
        truth = pd.read_csv(source / "truth.csv")
        excluded.update(truth.inchikey14)
        excluded.update(
            Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in truth.normalized_smiles
        )
    # Keep row numbers aligned with both GNPS arrays, as in the CV notebooks.
    code = (
        code.replace(
            "mz_all = np.load(mz_hits[0]",
            "meta_df.loc[meta_df.inchikey14.isin(excluded), 'precursor_mz'] = -1e4\n"
            "      mz_all = np.load(mz_hits[0]",
        )
        .replace("columns=['smiles', 'exact_mass'", "columns=['inchikey', 'smiles', 'exact_mass'")
        .replace(
            "mb_df = mb_df[(",
            "mb_df.loc[mb_df.inchikey.str[:14].isin(excluded), 'exact_mass'] = -1.0\n"
            "      mb_df = mb_df[(",
        )
    )
    context = dict(ROOT=dest, INPUT=libs, excluded=excluded)
    (dest / "trace.json").unlink(missing_ok=True)
    (dest / "apex_extlib_audit.json").unlink(missing_ok=True)
    exec(compile(code, "cv_overlay", "exec"), context)
    audit = json.loads((dest / "apex_extlib_audit.json").read_bytes())
    trace = context["_promotions93"]
    assert audit["promoted"] == len(trace)
    if excluded:
        expected = json.loads((source / "apex_extlib_audit.json").read_bytes())
        assert all(audit[k] == v for k, v in expected.items() if k != "elapsed_s"), audit
    (dest / "trace.json").write_text(json.dumps(trace))


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:4]), sys.argv[4])
