"""Fill the free slots of a final answer list with candidates from an independent source (#81).

The rank-1 candidate is never touched. For a molecule in `weak`, the slots after the first `keep`
entries are given to the first `k` entries of `extra` (the popularity probe of #76); the old entries
follow, and the list is cut to 25. Candidates are compared by a metric key (tautomer-normalised
InChIKey14), so a probe candidate that the list already holds is not repeated and no key appears
twice.

The module has no RDKit import: `key` is passed in, so that it can be inlined into a Kaggle cell and
tested without a chemistry toolkit.
"""

from __future__ import annotations

from collections.abc import Callable

MAX_LEN = 25


def merge(
    old: list[str],
    extra: list[str],
    keep: int,
    k: int,
    key: Callable[[str], str | None],
) -> list[str]:
    """`old[:keep]` stays; then up to `k` new entries of `extra`; then the rest of `old`."""
    ident = lambda s: key(s) or s  # noqa: E731  (an unparsable SMILES is its own identity)
    head = list(old[:keep])
    seen = {ident(s) for s in head}
    new: list[str] = []
    for s in extra:
        if len(new) >= k:
            break
        i = ident(s)
        if i not in seen:
            seen.add(i)
            new.append(s)
    tail: list[str] = []
    for s in old[keep:]:
        i = ident(s)
        if i not in seen:
            seen.add(i)
            tail.append(s)
    return (head + new + tail)[:MAX_LEN]


def apply(
    final: dict[str, list[str]],
    extra: dict[str, list[str]],
    weak: set[str],
    key: Callable[[str], str | None],
    weak_keep: int = 1,
    weak_k: int = 12,
    other_keep: int | None = None,
    other_k: int = 8,
) -> dict[str, list[str]]:
    """New lists for the molecules whose list changes; the others are not returned.

    weak molecules: keep `weak_keep` (1 = only the leader), insert `weak_k` entries.
    other molecules: only when `other_keep` is given, keep that many, insert `other_k` entries.
    """
    out: dict[str, list[str]] = {}
    for mid, old in final.items():
        cands = extra.get(mid) or []
        if not cands or not old:
            continue
        if mid in weak:
            new = merge(old, cands, weak_keep, weak_k, key)
        elif other_keep is not None:
            new = merge(old, cands, other_keep, other_k, key)
        else:
            continue
        if new != old:
            out[mid] = new
    return out
