"""Issue #8: assemble O-glycoside candidates and measure recall where the answer is in no DB.

Scenario `glyco-absent` (review conditions): for every O-glycoside answer of val_np + val_big
(the denominator, fixed), drop from the candidate pool every tautomer alias of the answer and
every O-glycoside in the answer's 10 ppm window that has the same aglycone, and hide the
reference spectra of all dropped structures. The aglycone itself stays in the pool.

Arms (same scorer = AnalogRanker's neighbour voting, same cap of 50 generated structures per
molecule, same insertion: ranks 1-2 untouched, generated + base ranks 3.. merged by score):
  base : no generation (recall 0 by construction)
  B    : one-step monosaccharide O-glycosylation of pool structures one residue lighter
         (what the public pipeline's virtual tier already does: hexose_O, pentose_O,
         deoxyhexose_O, glucuronyl_O)
  A    : neutral-loss trigger -> parent = pool structures at (precursor mass - detected
         residues) -> attach all detected sugars (positions, ring forms, disaccharides)

Also reported: the funnel of arm A, the split by number of sugars, and the dilution check on
the normal scenarios (lib-present / lib-absent) when arm A runs on every triggered molecule.

Usage: python -m competition.analysis.glyco_experiment --cv data/cv --exp-id 8-glycoside-assembly
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from competition.chem import inchikey14, neutral_mass
from competition.cv_data import metric_keys
from competition.cv_suite import PRIMARY_SET, SCENARIOS, SETS, ExclusionPolicy
from competition.eval_impl import METRIC
from competition.glyco.sugars import RESIDUE, aglycone_smiles, glycosylate
from competition.glyco.trigger import detect
from competition.local_baseline import AnalogRanker
from harness.eval.run import ROOT, load_truth, write_metrics

PPM = 10.0
CAP = 50
TOP_PARENTS = 5
GLYCO = "glyco-absent"


class GlycoPolicy:
    """lib-absent rows + rows of the extra dropped structures; extra pool drops."""

    def __init__(self, base: ExclusionPolicy, rows: dict[str, np.ndarray], keys: dict[str, set]):
        self.base, self.rows, self.keys = base, rows, keys

    def rows_to_mask(self, mkey, query_lib, scenario):
        if scenario == GLYCO:
            r = self.base.rows_to_mask(mkey, query_lib, "lib-absent")
            extra = self.rows.get(mkey)
            return np.union1d(r, extra) if extra is not None and len(extra) else r
        return self.base.rows_to_mask(mkey, query_lib, scenario)

    def pool_keys_to_drop(self, mkey, scenario):
        if scenario == GLYCO:
            return frozenset(self.keys.get(mkey, ()))
        return self.base.pool_keys_to_drop(mkey, scenario)


class Experiment:
    def __init__(self, cv: Path):
        self.cv = cv
        self.r = AnalogRanker(cv)
        self.key_of = {v: k for k, v in self.r.smiles_of.items()}
        self.base_policy = ExclusionPolicy.from_cv_dir(cv)
        pm = pd.read_parquet(cv / "pool_mkeys.parquet")
        self.pool_mkey = dict(zip(pm.key14, pm.mkey, strict=True))
        meta = pd.read_parquet(cv / "meta.parquet", columns=["inchikey14", "ingest_lib"])
        meta["mkey"] = metric_keys(meta, cv)
        self.rows_of = meta.groupby("mkey").indices

    # --- scoring shared by every arm ------------------------------------------------------

    def _fp_smiles(self, smi: str):
        mol = Chem.MolFromSmiles(smi)
        return self.r._gen.GetFingerprint(mol) if mol is not None else None

    def score_fps(self, fps: list, neigh: dict[str, float]) -> np.ndarray:
        score = np.zeros(len(fps))
        ok = [i for i, f in enumerate(fps) if f is not None]
        if not ok:
            return score
        for nkey, sim in sorted(neigh.items(), key=lambda kv: -kv[1])[: self.r.K]:
            nfp = self.r.fp(nkey)
            if nfp is None:
                continue
            tan = DataStructs.BulkTanimotoSimilarity(nfp, [fps[i] for i in ok])
            score[ok] = np.maximum(score[ok], sim * np.asarray(tan))
        return score

    def parents(self, mass: float, drop: frozenset, neigh: dict) -> list[tuple[str, str]]:
        keys, _ = self.r.candidates(mass)
        keys = [k for k in keys if k not in drop]
        if not keys:
            return []
        s = self.score_fps([self.r.fp(k) for k in keys], neigh)
        order = np.argsort(-s, kind="stable")[:TOP_PARENTS]
        return [(keys[i], self.r.smiles_of[keys[i]]) for i in order]

    # --- arms ---------------------------------------------------------------------------------

    def arm_a(self, mass, combos, drop, neigh):
        """Returns (products, parent mkeys used)."""
        prods, used = [], set()
        for kinds in sorted(combos, key=lambda k: (-len(k), k)):
            pmass = mass - sum(RESIDUE[k] for k in kinds)
            for pkey, psmi in self.parents(pmass, drop, neigh):
                used.add(self.pool_mkey.get(pkey, pkey))
                for p in glycosylate(psmi, kinds, mass, PPM, CAP - len(prods)):
                    prods.append(p)
                if len(prods) >= CAP:
                    return prods, used
        return prods, used

    def arm_b(self, mass, drop, neigh):
        prods = []
        for kind in ("Hex", "dHex", "Pen", "HexA"):
            for _, psmi in self.parents(mass - RESIDUE[kind], drop, neigh):
                prods += glycosylate(psmi, (kind,), mass, PPM, CAP - len(prods))
                if len(prods) >= CAP:
                    return prods
        return prods

    def merge(self, base_keys: list[str], prods: list[str], neigh: dict) -> list[str]:
        base_smi = [self.r.smiles_of[k] for k in base_keys[:25]]
        if not prods:
            return base_smi
        have = {inchikey14(s) for s in base_smi}
        new = []
        for p in prods:
            k = inchikey14(p)
            if k and k not in have:
                have.add(k)
                new.append(p)
        tail = base_smi[2:]
        s_tail = self.score_fps([self.r.fp(k) for k in base_keys[2:25]], neigh)
        s_new = self.score_fps([self._fp_smiles(p) for p in new], neigh)
        pool = [(s, 0, i, smi) for i, (s, smi) in enumerate(zip(s_tail, tail, strict=True))]
        pool += [(s, 1, i, smi) for i, (s, smi) in enumerate(zip(s_new, new, strict=True))]
        pool.sort(key=lambda x: (-x[0], x[1], x[2]))
        return base_smi[:2] + [x[3] for x in pool[:23]]

    # --- data -----------------------------------------------------------------------------------

    def queries(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.cv / "sets" / f"{name}_queries.parquet")

    @staticmethod
    def spectra(grp: pd.DataFrame):
        return [
            (np.asarray(m, float), np.asarray(i, float), float(p), md)
            for m, i, p, md in zip(
                grp.ms2_mzs,
                grp.ms2_normalized_intensities,
                grp.precursor_mz,
                grp.ionization_mode,
                strict=True,
            )
        ]

    @staticmethod
    def mass_of(grp: pd.DataFrame) -> float | None:
        ms = [neutral_mass(a, b) for a, b in zip(grp.precursor_mz, grp.adduct, strict=True)]
        ms = [x for x in ms if x]
        return float(np.median(ms)) if ms else None

    def neighbours(self, grp: pd.DataFrame, scenario: str, policy) -> dict[str, float]:
        best: dict[str, float] = {}
        q = grp.reset_index(drop=True)
        for _, _, keys, sims in self.r.neighbours(q, [scenario], policy):
            for k, s in zip(keys, sims, strict=True):
                if k is not None and s > best.get(k, 0.0):
                    best[k] = float(s)
        return best

    def glyco_drops(self, answer: str, mass: float) -> set[str]:
        amkey = inchikey14(answer)
        agl = aglycone_smiles(answer)
        agl_key = inchikey14(agl) if agl else None
        drop = set(self.base_policy.pool_keys_to_drop(amkey, "pool-absent"))
        keys, _ = self.r.candidates(mass)
        for k in keys:
            smi = self.r.smiles_of.get(k)
            a = aglycone_smiles(smi) if smi else None
            if a and inchikey14(a) == agl_key:
                drop.add(k)
        return drop


def rr(lst: list[str], answer: str) -> float:
    r = METRIC.rank_of_answer(lst, answer)
    return 1.0 / r if r else 0.0


def n_sugars(smiles: str) -> int:
    from competition.glyco.sugars import glycosidic_bonds

    mol = Chem.MolFromSmiles(smiles)
    return len(glycosidic_bonds(mol)[1]) if mol is not None else 0


def bootstrap(d: np.ndarray, n: int = 5000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), float(m.std())


def run_targets(ex: Experiment, limit: int | None):
    rows = []
    for name in SETS:
        q = ex.queries(name)
        truth = load_truth(ex.cv / "sets" / f"{name}_truth.csv")
        for mol, grp in q.groupby("molecule_id", sort=True):
            ans = truth[mol]
            if aglycone_smiles(ans) is None:
                continue
            if limit and sum(r["set"] == name for r in rows) >= limit:
                break
            mass = ex.mass_of(grp)
            mkey = grp.mkey.iloc[0]
            drop = ex.glyco_drops(ans, mass)
            drop_rows = np.concatenate(
                [ex.rows_of.get(ex.pool_mkey.get(k, k), np.empty(0, int)) for k in drop]
                + [np.empty(0, int)]
            ).astype(np.int64)
            pol = GlycoPolicy(ex.base_policy, {mkey: drop_rows}, {mkey: drop})
            neigh = ex.neighbours(grp, GLYCO, pol)
            base_keys = [ex.key_of[x] for x in ex.r._score(mass, neigh, frozenset(drop))]
            combos = detect(ex.spectra(grp))
            a_prods, used = (
                ex.arm_a(mass, combos, frozenset(drop), neigh) if combos else ([], set())
            )
            b_prods = ex.arm_b(mass, frozenset(drop), neigh)
            agl = aglycone_smiles(ans)
            agl_key = inchikey14(agl) if agl else None
            ans_key = inchikey14(ans)
            final_a = ex.merge(base_keys, a_prods, neigh)
            final_b = ex.merge(base_keys, b_prods, neigh)
            final_base = [ex.r.smiles_of[k] for k in base_keys[:25]]
            rows.append(
                {
                    "set": name,
                    "molecule_id": mol,
                    "n_sugars": n_sugars(ans),
                    "triggered": bool(combos),
                    "aglycone_in_parents": agl_key in used,
                    "answer_enumerated": ans_key in {inchikey14(p) for p in a_prods},
                    "rr_base": rr(final_base, ans),
                    "rr_a": rr(final_a, ans),
                    "rr_b": rr(final_b, ans),
                    "n_a": len(a_prods),
                    "n_b": len(b_prods),
                    "n_dropped": len(drop),
                }
            )
            print(
                f"[glyco] {name} {mol} trig={bool(combos)} A={rows[-1]['rr_a']:.2f} "
                f"B={rows[-1]['rr_b']:.2f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def run_dilution(ex: Experiment, limit: int | None) -> dict[str, float]:
    """Arm A on every triggered molecule in the normal scenarios: does it push answers down?"""
    out = {}
    for name in SETS:
        q = ex.queries(name)
        truth = load_truth(ex.cv / "sets" / f"{name}_truth.csv")
        mols = sorted(q.molecule_id.unique())[: limit or None]
        for sc in SCENARIOS:
            base_rr, a_rr, changed = [], [], 0
            for mol in mols:
                grp = q[q.molecule_id == mol]
                mass = ex.mass_of(grp)
                combos = detect(ex.spectra(grp))
                neigh = ex.neighbours(grp, sc, ex.base_policy) if combos else None
                if not combos:
                    continue
                base_keys = [ex.key_of[x] for x in ex.r._score(mass, neigh, frozenset())]
                prods, _ = ex.arm_a(mass, combos, frozenset(), neigh)
                b = [ex.r.smiles_of[k] for k in base_keys[:25]]
                a = ex.merge(base_keys, prods, neigh)
                base_rr.append(rr(b, truth[mol]))
                a_rr.append(rr(a, truth[mol]))
                changed += 1
            n = len(mols)
            d = (np.sum(a_rr) - np.sum(base_rr)) / n if n else 0.0
            out[f"{name}/{sc}/triggered"] = float(changed)
            out[f"{name}/{sc}/delta_mrr_all_molecules"] = float(d)
            print(
                f"[dilution] {name} {sc}: triggered {changed}/{n}, delta MRR {d:+.4f}", flush=True
            )
    return out


def summarise(df: pd.DataFrame, dil: dict[str, float]) -> tuple[str, dict[str, float]]:
    s: dict[str, float] = {}
    L = ["## glyco-absent(O-配糖体の正解。分母は全対象分子で固定)\n"]
    L.append(
        "| 範囲 | n | recall@25 base | recall@25 B(1段階) | recall@25 A(組み立て) | "
        "A−B [95%区間] | MRR A | MRR B |"
    )
    L.append("|---|---:|---:|---:|---:|---|---:|---:|")
    groups = {"全体": df, "糖1個": df[df.n_sugars == 1], "糖2個以上": df[df.n_sugars >= 2]}
    for nm in SETS:
        groups[nm] = df[df.set == nm]
    for g, d in groups.items():
        if len(d) == 0:
            continue
        ra, rb, r0 = (d.rr_a > 0).astype(float), (d.rr_b > 0).astype(float), (d.rr_base > 0)
        lo, hi, _ = bootstrap((ra - rb).values)
        L.append(
            f"| {g} | {len(d)} | {r0.mean():.3f} | {rb.mean():.3f} | {ra.mean():.3f} | "
            f"{(ra - rb).mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {d.rr_a.mean():.3f} | "
            f"{d.rr_b.mean():.3f} |"
        )
        s[f"glyco/{g}/n"] = float(len(d))
        s[f"glyco/{g}/recall_a"] = float(ra.mean())
        s[f"glyco/{g}/recall_b"] = float(rb.mean())
        s[f"glyco/{g}/recall_diff"] = float((ra - rb).mean())
    n = len(df)
    f1, f2 = int(df.triggered.sum()), int((df.triggered & df.aglycone_in_parents).sum())
    f3 = int((df.triggered & df.answer_enumerated).sum())
    f4 = int((df.rr_a > 0).sum())
    L.append("\n## 漏斗(腕 A、分母 = 全対象分子)\n")
    L.append("| 段 | 分子数 | 割合 |\n|---|---:|---:|")
    for lab, k in [
        ("対象(O-配糖体の正解)", n),
        ("引き金が引けた", f1),
        ("正解のアグリコンが親の上位に入った", f2),
        ("正解が列挙に入った", f3),
        ("正解が25位以内", f4),
    ]:
        L.append(f"| {lab} | {k} | {k / n:.1%} |" if n else f"| {lab} | 0 | - |")
    s.update(
        {
            "funnel/trigger": f1 / n,
            "funnel/aglycone": f2 / n,
            "funnel/enumerated": f3 / n,
            "funnel/top25": f4 / n,
        }
        if n
        else {}
    )
    L.append("\n## 希釈の確認(通常シナリオ、引き金が引けた全分子に腕 A を適用)\n")
    L.append("| セット | シナリオ | 引き金が引けた分子 | ΔMRR(セット全体) |\n|---|---|---:|---:|")
    for nm in SETS:
        for sc in SCENARIOS:
            k = f"{nm}/{sc}"
            if f"{k}/triggered" in dil:
                L.append(
                    f"| {nm} | {sc} | {int(dil[k + '/triggered'])} | "
                    f"{dil[k + '/delta_mrr_all_molecules']:+.4f} |"
                )
    s.update({f"dilution/{k}": v for k, v in dil.items()})
    return "\n".join(L), s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv", type=Path, default=Path("data/cv"))
    p.add_argument("--exp-id", default="8-glycoside-assembly")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip-dilution", action="store_true")
    args = p.parse_args(argv)
    ex = Experiment(args.cv)
    df = run_targets(ex, args.limit)
    dil = {} if args.skip_dilution else run_dilution(ex, args.limit)
    text, scores = summarise(df, dil)
    out = ROOT / "experiments" / args.exp_id
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "artifacts" / "per_molecule.csv", index=False)
    (out / "results.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    if not args.limit:
        base_cv = json.loads(
            (ROOT / "experiments" / "3-local-cv-baseline" / "metrics.json").read_text("utf-8")
        )["cv"]
        cv = base_cv + float(
            np.mean(
                [dil.get(f"{PRIMARY_SET}/{sc}/delta_mrr_all_molecules", 0.0) for sc in SCENARIOS]
            )
        )
        if math.isfinite(cv):
            write_metrics(
                args.exp_id,
                METRIC,
                cv,
                scores,
                "cv = baseline cv + arm A dilution delta on val_big; glyco-absent in scores",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
