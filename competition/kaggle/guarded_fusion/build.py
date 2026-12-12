"""公開 Notebook の12モデル融合を検査付きで非公開実行する。"""

import hashlib
import json
import sys
from pathlib import Path

SOURCE = "mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion"
SHA256 = "54592c9cede44613a608e6f454817f1193777844b8cba787f6f26fc49be3ae1a"
SLUG = "casmi26-guarded-fusion-1212"


def build(base, out, *, slug=SLUG, modify=None):
    meta = json.loads((base / "kernel-metadata.json").read_text(encoding="utf8"))
    data = (base / meta["code_file"]).read_bytes()
    if meta["id"] != SOURCE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("review upstream changes before rebuilding")
    nb = json.loads(data)
    (cell,) = [c for c in nb["cells"] if "".join(c["source"]).startswith("# Bridge _C2_E160_STATE")]
    guard = "from pathlib import Path\n" + Path(__file__).with_name("guard.py").read_text(
        encoding="utf8"
    )
    cell["source"] = (
        guard + '\n_guard_path = Path("/kaggle/working/submission.csv")\n'
        "_guard_before = _guard_path.read_bytes()\n"
        + "".join(cell["source"])
        + '\ncheck_fusion(_guard_before, _guard_path, globals().get("IS_RERUN", False))\n'
    )
    if modify is not None:
        cell["source"] = modify(cell["source"])
    compile(cell["source"], "fusion", "exec")
    nb["cells"].insert(
        0,
        dict(
            cell_type="markdown",
            metadata={},
            source=(
                f"Based on https://www.kaggle.com/code/{SOURCE} . "
                "Added a rank-1 and candidate integrity check with rollback on scoring reruns."
            ),
        ),
    )
    meta.pop("id_no", None)
    meta.update(
        id=f"kazu02/{slug}",
        title="CASMI26 Guarded Fusion 1212" if slug == SLUG else slug,
        code_file=f"{slug}.ipynb",
        is_private=True,
        enable_internet=False,
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [(meta["code_file"], nb), ("kernel-metadata.json", meta)]:
        (out / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
