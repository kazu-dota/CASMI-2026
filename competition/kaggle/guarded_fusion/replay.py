"""#78 の保存済み候補を使い、融合だけの差を検証する非公開 Notebook を作る。"""

import base64
import json
import re
import sys
import zlib
from pathlib import Path

SLUG = "casmi26-replay-1212"
SETUP = """
import shutil
from pathlib import Path
import pandas as pd
import subprocess, sys
abi = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel = next(Path('/kaggle/input').rglob(f'rdkit*{abi}*.whl'))
cmd = [sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', str(wheel)]
subprocess.check_call(cmd)
IS_RERUN = True
COMP = Path('/tmp/replay')
COMP.mkdir(exist_ok=True)
cv, = Path('/kaggle/input').rglob('cv_out/cv_test.parquet')
root = cv.parent.parent
shutil.copyfile(cv, COMP / 'test.parquet')
for name in ['frozen_candidate_evidence.parquet', 'analog_cands.json']:
    shutil.copyfile(root / name, name)
shutil.copyfile(root / 'submission_pre_e160.csv', 'submission.csv')
assert len(pd.read_csv('submission.csv')) == 186
"""
RESTORE = """
for key in ['_v10_out','_v9_out','_cp_out','_v11_out']:
    assert len(_C2_E160_STATE[key]) == 186, key
shutil.copyfile(root / 'submission.csv', 'submission.csv')
"""
VERIFY = """
audit = json.loads(Path('neon17_e160_12arch_fdb_audit.json').read_text())
assert audit['all_eight_self_ok'] and audit['n_jn4_full4'] > 0 and audit['r1_moved'] == 0
assert Path('submission.csv').read_bytes() != (root / 'submission.csv').read_bytes()
"""


def replay(src, out, *, slug=SLUG):
    meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf8"))
    nb = json.loads((src / meta["code_file"]).read_text(encoding="utf8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    (packed,) = [s for s in cells if "_E160_CELL35_Z = '" in s]
    (fusion,) = [s for s in cells if "_guard_before =" in s]
    data = re.search("_E160_CELL35_Z = '([^']+)'", packed)[1]
    code = zlib.decompress(base64.b64decode(data)).decode()
    # 4モデルの推論までを再現し、finally で各モデルの出力を取り出す。
    code = (
        code[: code.index("        # 4. Virtual-Aware")]
        + "        return\n"
        + code[code.rindex("    finally:") :]
    )
    nb["cells"] = []
    for s in [SETUP, code, RESTORE, fusion, "import json\n" + VERIFY]:
        compile(s, "replay", "exec")
        nb["cells"].append(
            dict(cell_type="code", source=s, outputs=[], metadata={}, execution_count=None)
        )
    meta.update(id="kazu02/" + slug, title=slug, code_file=slug + ".ipynb")
    meta["kernel_sources"].append("kazu02/casmi26-f531-cv")
    out.mkdir(exist_ok=True, parents=True)
    for name, obj in [(meta["code_file"], nb), ("kernel-metadata.json", meta)]:
        (out / name).write_text(json.dumps(obj), encoding="utf8")


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:]))
