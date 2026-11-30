"""CASMI 2026 local metric: MRR@25 on tautomer-canonical InChIKey14.

PROTECTED FILE: changes require the human-only label `approved:eval-change`.
Assumptions not yet confirmed against the official scorer are marked "要確認" in COMPETITION.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from competition.chem import inchikey14


@dataclass(frozen=True)
class MrrAtK:
    k: int = 25
    dedupe: bool = True  # 要確認: keep only the first occurrence of each InChIKey14
    higher_is_better: bool = True

    @property
    def name(self) -> str:
        return f"mrr@{self.k}"

    def rank_of_answer(self, candidates: Sequence[str], answer: str) -> int | None:
        target = inchikey14(answer)
        if target is None:
            raise ValueError(f"unparsable ground-truth SMILES: {answer!r}")
        seen: set[str] = set()
        rank = 0
        for smi in candidates:
            key = inchikey14(smi)
            if self.dedupe:
                if key is not None and key in seen:
                    continue
                if key is not None:
                    seen.add(key)
            rank += 1
            if rank > self.k:
                return None
            if key == target:
                return rank
        return None

    def __call__(
        self,
        predictions: Mapping[str, Sequence[str]],
        truth: Mapping[str, str],
    ) -> dict[str, float]:
        if not truth:
            raise ValueError("truth is empty")
        rr_sum = 0.0
        hits = {1: 0, 5: 0, 10: 0, self.k: 0}
        missing = 0
        for qid, answer in truth.items():
            cands = predictions.get(qid)
            if not cands:
                missing += 1
                continue
            rank = self.rank_of_answer(cands, answer)
            if rank is None:
                continue
            rr_sum += 1.0 / rank
            for cutoff in hits:
                if rank <= cutoff:
                    hits[cutoff] += 1
        n = len(truth)
        scores = {self.name: rr_sum / n, "n": float(n), "n_missing": float(missing)}
        scores.update({f"hit@{c}": h / n for c, h in sorted(hits.items())})
        return scores


METRIC = MrrAtK()
