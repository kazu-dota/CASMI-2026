# Run the local CV (competition.cv_data + competition.cv_suite, Issue #3) on Kaggle, where the competition data
# and the two public pool tables are available as inputs. The first cell unpacks this repository's code into
# /kaggle/working/repo (REPO_FILES, written by build.py). Rankers and experiment ids come from RUNS.
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
REPO = "/kaggle/working/repo"
OUT = "/kaggle/working/out"
RUNS = __RUNS__  # [(exp_id, "module:Class")]
COMPARE = __COMPARE__  # [(exp_id_a, exp_id_b)]

try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    _whl = [w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if _tag in w]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whl[0]], check=True)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def run(*args):
    print(f"[{time.time() - T0:7.0f}s] $", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", *args], cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-6000:], flush=True)
    r.check_returncode()
    return r.stdout


os.makedirs(f"{REPO}/data/ext", exist_ok=True)
os.makedirs(OUT, exist_ok=True)
os.symlink(find("train.parquet"), f"{REPO}/data/train.parquet")
os.symlink(find("pool_meta.parquet"), f"{REPO}/data/ext/pool_meta.parquet")
os.symlink(find("natural_products.parquet"), f"{REPO}/data/ext/natural_products.parquet")
run("competition.cv_data", "--data", "data", "--out", "data/cv")
for exp_id, ranker in RUNS:
    run("competition.cv_suite", "--cv", "data/cv", "--exp-id", exp_id, "--ranker", ranker, "--note", f"Kaggle run of {ranker}")
    shutil.copytree(f"{REPO}/experiments/{exp_id}", f"{OUT}/{exp_id}", dirs_exist_ok=True)
for a, b in COMPARE:
    txt = run("competition.analysis.paired_compare", "--cv", "data/cv",
              "--a", f"experiments/{a}/artifacts", "--b", f"experiments/{b}/artifacts")
    open(f"{OUT}/paired_{a}_vs_{b}.md", "w").write(txt)
print(f"done in {time.time() - T0:.0f}s")
