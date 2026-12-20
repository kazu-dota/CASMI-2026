"""公開 Notebook の12モデル融合を検査付きで非公開実行する。"""

import hashlib
import json
import sys
from pathlib import Path

SOURCE = "mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion"
SHA256 = "54592c9cede44613a608e6f454817f1193777844b8cba787f6f26fc49be3ae1a"
ANCHOR = "        sc = -np.log1p(ix) + w_log * sig"
BONUS = """
        if len(model_names) == 8 and len(jn_cols) == 4 and jn_wsum > 0 and alpha_jn > 0:
            joint = np.clip(np.minimum(sig_self, jn4_z), 0.0, 2.0)
            sc += w_log * np.where(valid & np.isfinite(joint), joint, 0.0)
"""


def augment(source):
    if source.count(ANCHOR) != 1:
        raise ValueError("fusion scoring code changed")
    return source.replace(ANCHOR, ANCHOR + BONUS)


def prepare(source: Path, output: Path):
    """検証済みの原本から別ファイルを作る。Notebook は実行しない。"""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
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
    cell["source"] = augment(cell["source"])
    compile(cell["source"], "fusion", "exec")
    nb["cells"].insert(
        0,
        dict(
            cell_type="markdown",
            metadata={},
            source=(
                f"Based on https://www.kaggle.com/code/{SOURCE} . "
                "Added dual support scoring and checked rank 1 and candidate integrity. "
                "Invalid output is rolled back on scoring reruns."
            ),
        ),
    )
    with output.open("x", encoding="utf8") as stream:
        json.dump(nb, stream, ensure_ascii=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python prepare.py original.ipynb dual-support.ipynb")
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
