"""#87 の生成器だけを比較する。正解は参照から除外し、採点時だけ照合する。"""

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from competition.chem import inchikey14
from competition.kaggle.generation.parents import find_parents
from competition.kaggle.generation.propose import Observation, block_index, proposals
from harness.eval.run import main as evaluate

EXP = "87-spectrum-generation"


def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol else None


def mask(train, truth, path):
    # 全クエリの標準キーと、同一式で互変異性体を正規化したキーを照合。
    excluded = set(truth.inchikey14) | set(truth.mkey)
    formulas = {formula(s) for s in truth.normalized_smiles}
    data = pd.read_parquet(train, columns=["ingest_lib", "inchikey14", "normalized_smiles"])
    src = data[~data.ingest_lib.isin(["enveda-np-examples", "enveda-180"])]
    for r in src.drop_duplicates("normalized_smiles").itertuples():
        if r.inchikey14 not in excluded and formula(r.normalized_smiles) in formulas:
            if inchikey14(r.normalized_smiles) in excluded:
                excluded.add(r.inchikey14)
    pf = pq.ParquetFile(train)
    with pq.ParquetWriter(path, pf.schema_arrow) as writer:
        for batch in pf.iter_batches(batch_size=65536):
            ok = ~batch.column("ingest_lib").to_pandas().isin(["enveda-180", "enveda-np-examples"])
            ok &= ~batch.column("inchikey14").to_pandas().isin(excluded)
            if ok.any():
                writer.write_batch(batch.filter(ok.to_numpy()))


def audit(train, source, filename, label, out, edits):
    truth = pd.read_csv(source / "truth.csv", dtype=str)
    test = pd.read_parquet(source / filename)
    dst = out / label
    dst.mkdir(exist_ok=True, parents=True)
    masked = dst / "masked.parquet"
    mask(train, truth, masked)
    print("masked", label, flush=True)
    parents = find_parents(masked, test)
    blocks = block_index(masked)
    targets = truth.set_index("molecule_id").normalized_smiles.to_dict()
    assert set(targets) == set(test.molecule_id)
    rules = edits.transform_deltas()
    report = []
    with (dst / "pred.csv").open("w", newline="") as pred:
        w = csv.writer(pred)
        w.writerow(["id", "rank", "candidate"])
        for mid, q in test.groupby("molecule_id"):
            obs = Observation(q)
            source_parents = parents.get(mid, [])
            rows = proposals(obs, source_parents, blocks=blocks)
            ref = set()
            for sm, _ in source_parents:
                mol = Chem.MolFromSmiles(sm)
                if not mol:
                    continue
                mass = edits.Descriptors.ExactMolWt(mol)
                names = {name for name, delta in rules.items() if obs.matches(mass + delta)}
                if names:
                    for group in edits.derivatives(mol, lambda s: s, only=names).values():
                        ref.update(group)

            target = inchikey14(targets[mid])
            target_formula = formula(targets[mid])

            def correct(smiles, target=target, target_formula=target_formula):
                return formula(smiles) == target_formula and inchikey14(smiles) == target

            rec = {
                "id": mid,
                "n": len(rows),
                "old_n": len(ref),
                "old": any(correct(s) for s in ref),
            }
            for route in ["acyl", "exchange", "two_step"]:
                subset = [r["smiles"] for r in rows if route in r["routes"]]
                rec[route + "_n"] = len(subset)
                rec[route] = any(correct(s) for s in subset)
            rec["any"] = any(rec[x] for x in ["acyl", "exchange", "two_step"])
            report.append(rec)
            for i, r in enumerate(rows[:25], 1):
                w.writerow([mid, i, r["smiles"]])
    frame = pd.DataFrame(report)
    frame.to_csv(dst / "reach.csv", index=False)
    stats = frame.drop(columns="id").sum().to_dict()
    stats.update(
        n_queries=len(frame),
        generated=int((frame.n > 0).sum()),
        new_only=int((frame["any"] & ~frame.old).sum()),
        old_only=int((~frame["any"] & frame.old).sum()),
    )
    print(label, stats, flush=True)
    dest = Path("experiments") / EXP / label
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "reach.json").write_text(json.dumps(stats, indent=2) + "\n")
    truth[["molecule_id", "normalized_smiles"]].to_csv(
        dst / "truth.csv", index=False, header=["id", "answer"]
    )
    evaluate(
        [
            "--pred",
            str(dst / "pred.csv"),
            "--truth",
            str(dst / "truth.csv"),
            "--exp-id",
            EXP + "/artifacts/" + label,
            "--note",
            "generator alone, first 25, no neural reranking; masked " + label,
        ]
    )


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    base, cv, val = map(Path, sys.argv[1:4])
    sys.path.insert(0, str(base.resolve()))
    import siteloc

    label = sys.argv[4]
    if label == "ext":
        audit(base / "train.parquet", cv, "cv_test.parquet", label, base, siteloc)
    elif label == "val_np":
        audit(base / "train.parquet", val, "test.parquet", label, base, siteloc)
    else:
        raise ValueError(label)
