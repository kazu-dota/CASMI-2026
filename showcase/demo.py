"""#83 の順位計算だけを架空の数値で試す。上流モデルの推論は省略する。"""

from math import isfinite, log
from typing import NamedTuple


class Candidate(NamedTuple):
    name: str
    fusion: float
    group8: float
    group4: float


EXAMPLE = (
    Candidate("A", -1.0, -1.0, -1.0),
    Candidate("B", 0.35, 1.2, -0.1),
    Candidate("C", 0.30, 1.6, 1.6),
    Candidate("D", -0.40, -0.5, 0.1),
)


def rerank(candidates, dual_support):
    """全モデルの揃った例で、1位を固定して残りを安定ソートする。"""
    scores = []
    for rank, candidate in enumerate(candidates, start=1):
        score = -log(rank) + 0.31 * candidate.fusion
        if dual_support and isfinite(candidate.group8) and isfinite(candidate.group4):
            joint = min(candidate.group8, candidate.group4)
            score += 0.31 * max(0.0, min(2.0, joint))
        scores.append((candidate.name, score))
    return scores[:1] + sorted(scores[1:], key=lambda row: -row[1])


if __name__ == "__main__":
    for label, enabled in [("#80", False), ("#83", True)]:
        order = [name for name, _ in rerank(EXAMPLE, enabled)]
        print(label, " > ".join(order))
        for answer in ("C", "B"):
            rank = order.index(answer) + 1
            print(f"  正解が {answer} なら {rank} 位、得点 {1 / rank:.3f}")
