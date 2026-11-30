"""Competition-agnostic evaluation interface.

Each competition provides `competition/eval_impl.py` exposing `METRIC`, an object that
satisfies `Metric`. The harness never knows competition details beyond this protocol.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol


class Metric(Protocol):
    name: str
    higher_is_better: bool

    def __call__(
        self,
        predictions: Mapping[str, Sequence[str]],
        truth: Mapping[str, str],
    ) -> dict[str, float]:
        """Return a dict that contains at least `self.name` as the primary score."""
        ...
