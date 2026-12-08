# Popularity probe (Issue #76): no MS2 peaks are read. Each test molecule gets the documented natural
# products (LOTUS + NPAtlas knowledge table) within 10 ppm of its neutral mass, ordered by PubChem
# substance count. CPU only, a few minutes. The Public score tells whether the test answers are popular
# standards (as val_np's are) or rarely documented compounds.
import glob
import json
import os

import numpy as np  # noqa: F401  (used by the inlined module)
import pandas as pd

# ==== competition/pop_probe.py (inlined by build.py) ====
#POP_PROBE#
# ==== end pop_probe ====

OUT = os.environ.get("PROBE_OUT", "/kaggle/working")
INPUT = os.environ.get("PROBE_INPUT", "/kaggle/input")
test_path = sorted(glob.glob(f"{INPUT}/**/test.parquet", recursive=True), key=len)[0]
COMP = os.path.dirname(test_path)
(table_path,) = glob.glob(f"{INPUT}/**/natural_products.parquet", recursive=True)
print("competition:", COMP, "| table:", table_path, flush=True)

test = pd.read_parquet(test_path, columns=["molecule_id", "adduct", "precursor_mz"])
table = prepare_table(pd.read_parquet(table_path, columns=TABLE_COLUMNS))
masses = neutral_masses(test)
ranked = rank(masses, table)

sub = pd.read_csv(os.path.join(COMP, "sample_submission.csv"), dtype=str, keep_default_na=False)
assert set(sub.molecule_id) == set(test.molecule_id), "sample_submission and test disagree"
filled = []
for mid, fallback in zip(sub.molecule_id, sub.smiles):
    cands = ranked.get(mid) or []
    filled.append(";".join(cands) if cands else fallback)
sub["smiles"] = filled
sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)

n_c = [len(ranked.get(m) or []) for m in sub.molecule_id]
diag = {
    "molecules": len(sub),
    "with_neutral_mass": int(len(masses)),
    "empty_fallback": int(sum(c == 0 for c in n_c)),
    "median_candidates": float(np.median(n_c)),
    "table_rows": int(len(table)),
    "adducts_unknown": sorted(set(test.adduct) - set(ADDUCT_SHIFT)),
}
json.dump(diag, open(os.path.join(OUT, "probe-diagnostics.json"), "w"), indent=2)
print(json.dumps(diag, indent=2))
