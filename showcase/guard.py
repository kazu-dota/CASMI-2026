"""12モデルの再順位付けを検査し、異常時には直前の予測を保つ。"""

import csv
import io
from collections import Counter


def read_candidates(data):
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if rows.fieldnames != ["molecule_id", "smiles"]:
        raise ValueError("unexpected submission columns")
    result = {}
    for row in rows:
        mid = row["molecule_id"]
        candidates = (row["smiles"] or "").split(";")
        if None in row or not mid.strip() or mid in result:
            raise ValueError("invalid or duplicate molecule_id")
        if len(candidates) > 25 or not all(s.strip() for s in candidates):
            raise ValueError("invalid candidate list")
        result[mid] = candidates
    if not result:
        raise ValueError("empty submission")
    return result


def check_fusion(before, path, rerun):
    original = read_candidates(before)
    try:
        current = read_candidates(path.read_bytes())
        if original.keys() != current.keys():
            raise ValueError("molecule IDs changed")
        for mid, old in original.items():
            new = current[mid]
            if old[0] != new[0] or Counter(old) != Counter(new):
                raise ValueError("rank 1 or candidate set changed")
    except (ValueError, csv.Error, OSError):
        tmp = path.with_suffix(".restore")
        tmp.write_bytes(before)
        tmp.replace(path)
        if not rerun:
            raise
        print("Invalid fusion output. Restored pre-fusion predictions.")
        return
    print(
        "Checked molecules:",
        len(original),
        "reranked:",
        sum(old != current[mid] for mid, old in original.items()),
    )
