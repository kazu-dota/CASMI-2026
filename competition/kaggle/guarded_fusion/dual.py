"""#83 既存4モデルと追加8モデルが共に支持する候補を優先する。"""

import sys
from pathlib import Path

from competition.kaggle.guarded_fusion import build, replay

SLUG = "casmi26-dual-support-83"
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


def prepare(base, out, validation):
    build.build(base, out, slug=SLUG, modify=augment)
    replay.replay(out, validation, slug=SLUG + "-cv")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
