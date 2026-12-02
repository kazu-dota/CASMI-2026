"""Compare the extended transform table (Issue #49) with the #43 run, molecule by molecule.

    uv run --with rdkit python experiments/49-more-transforms/compare.py NEW OLD CV_OUT [ART]

Both runs are the same kernel (template.py) on val_np, open scenario; only siteloc.TRANSFORMS
differs. Each run directory holds c2.json and fwd_scores.json. The arms and tie handling are
those of analyze.py (copied from #43). Nothing is learned.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402


def load(kdir: Path) -> tuple[dict, dict]:
    c2 = json.loads((kdir / "c2.json").read_text(encoding="utf-8"))
    fp = kdir / "fwd_scores.json"
    return c2, (json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {})


def main(new: Path, old: Path, cv: Path, art: Path | None) -> dict:
    tr = pd.read_csv(cv / "truth.csv", dtype=str)
    truth = {
        r.molecule_id: (r.mkey, A.std_key(r.normalized_smiles)) for r in tr.itertuples(index=False)
    }
    smiles = dict(zip(tr.molecule_id, tr.normalized_smiles, strict=True))
    (c2n, fn), (c2o, fo) = load(new), load(old)
    dn, firsts = A.evaluate(c2n, fn, truth)
    do, _ = A.evaluate(c2o, fo, truth)
    df = dn.merge(do, on="mid", suffixes=("", "_old"))
    out = dict(n=len(df))
    for tag, d in (("new", dn), ("old", do)):
        out[tag] = dict(
            recall_all=float(d.in_all.mean()),
            recall_written=float(d.in_written.mean()),
            recall_fwd=float(d.in_fwd.mean()),
            median_candidates=float(d.n_cands.median()),
            median_parents=float(d.n_parents.median()),
            arms={a: dict(mrr=float(d[a].mean()), hit1=float(d[a + "_h1"].mean())) for a in A.ARMS},
        )
    for a in A.ARMS:
        out[f"diff_{a}"] = A.paired(df, a, a + "_old")
        out[f"diff_{a}_hit1"] = A.paired(df, a + "_h1", a + "_h1_old")
    out["gained_in_all"] = int((df.in_all & ~df.in_all_old).sum())
    out["lost_in_all"] = int((~df.in_all & df.in_all_old).sum())
    out["gained_in_fwd"] = int((df.in_fwd & ~df.in_fwd_old).sum())
    out["lost_in_fwd"] = int((~df.in_fwd & df.in_fwd_old).sum())
    # which transforms made the answers that only the new table reaches
    tfs = Counter()
    for mid, (mkey, _) in truth.items():
        m = c2n.get(mid)
        if m and m["cands"]:
            for x in m["cands"]:
                if x["key"] == mkey:
                    tfs[x["tf"]] += 1
                    break
    out["answer_transform"] = dict(tfs.most_common())
    # top-1 hit rate by parent cosine (the submission cell inserts when cos >= 0.5)
    rows = []
    for mid, f in firsts.items():
        c = f["ps_fwd"][0]
        rows.append(dict(cos=c["cos"], hit=c["key"] == truth[mid][0]))
    t = pd.DataFrame(rows)
    out["top1_by_cos"] = {
        lab: dict(n=int(len(g)), hit=float(g.hit.mean()) if len(g) else None)
        for lab, g in t.groupby(pd.cut(t.cos, [-1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.01]), observed=False)
        for lab in [str(lab)]
    }
    if art:
        A.write_harness(firsts, c2n, fn, truth, smiles, art)
    return out


if __name__ == "__main__":
    a = [Path(x) for x in sys.argv[1:]]
    res = main(a[0], a[1], a[2], a[3] if len(a) > 3 else None)
    dst = Path(__file__).resolve().parent / "compare_table.json"
    dst.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
