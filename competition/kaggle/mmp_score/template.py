# Issue #63: ICEBERG 2.1 + GLACIER scores for the candidates that #49 did not score (rule candidates of #61 and the
# #49 candidates ranked 31-60). The list of (molecule, SMILES) is need.json, written by the first cell; the spectra are
# the pipeline-CV run's test.parquet (val_np). Nothing else is computed here; the ranking is done offline.
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    _whl = [
        w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if _tag in w
    ]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whl[0]],
        check=True,
    )

OUT = "/kaggle/working"
T0 = time.time()
P = 1.007276
WAT = 18.010565
ADDUCT_SHIFT = {
    "[M+H]+": P,
    "[M-H]-": -P,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": P - WAT,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}
print("python", sys.version, flush=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


CV = os.path.dirname(
    sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0]
)
TEST = pd.read_parquet(f"{CV}/test.parquet")
TEST = TEST[TEST.adduct.astype(str).isin(ADDUCT_SHIFT)]
NEED = json.load(open(f"{OUT}/need.json"))
log("need", len(NEED), "molecules", sum(map(len, NEED.values())), "smiles")
REPORT = {}

# ---------- ICEBERG + GLACIER on the first candidates ----------
try:
    import torch
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

    gl_hits = sorted(
        [
            p
            for p in glob.glob("/kaggle/input/**/gl_runner.py", recursive=True)
            if "glacier" in p.lower()
        ],
        key=len,
    )
    ice_hits = sorted(
        [
            p
            for p in glob.glob("/kaggle/input/**/fuse.py", recursive=True)
            if "iceberg" in p.lower()
        ],
        key=len,
    )
    gl_pkg, ice_pkg = os.path.dirname(gl_hits[0]), os.path.dirname(ice_hits[0])

    def preseed_site(pkg, site):
        """install the package wheels with the rdkit 2025.3.6 build that matches this interpreter (pipeline's fix)"""
        srcs = sorted(
            glob.glob(os.path.join(pkg, "wheels", "*.whl.ice"))
            + glob.glob(os.path.join(pkg, "wheels", "*.whl"))
        )
        keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")]
        tags = set(sys_tags())
        cand = sorted(
            glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*"))
            + glob.glob("/kaggle/input/**/rdkit-2025.3.6-*.whl*", recursive=True)
        )
        rd = [
            w
            for w in cand
            if tags.intersection(parse_wheel_filename(os.path.basename(w).removesuffix(".ice"))[3])
        ]
        keep += rd[:1]
        wdir = os.path.join(site, ".wheels")
        os.makedirs(wdir, exist_ok=True)
        whl = []
        for w in keep:
            dst = os.path.join(wdir, os.path.basename(w).removesuffix(".ice"))
            shutil.copyfile(w, dst)
            whl.append(dst)
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-index",
            "--no-deps",
            "--no-compile",
        ]
        cmd += ["--disable-pip-version-check", "--upgrade", "--target", site] + whl
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log("[fwd] preseed rc", r.returncode, (r.stdout or "")[-400:])
        shutil.rmtree(wdir, ignore_errors=True)
        open(os.path.join(site, ".ice_site_ok"), "w").write(
            chr(10).join(os.path.basename(w) for w in srcs)
        )

    preseed_site(ice_pkg, f"{OUT}/ice_site")
    sys.path.insert(0, gl_pkg)
    sys.path.insert(0, ice_pkg)
    import fuse as ice_fuse
    import gl_fuse

    cands = {mid: list(v) for mid, v in NEED.items() if len(v) >= 1}
    log("[fwd] molecules to score", len(cands), "candidates", sum(map(len, cands.values())))
    items = ice_fuse.build_ice_input(TEST, cands, covered_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ice = ice_fuse.run_ice(
        ice_pkg,
        items,
        workdir=f"{OUT}/ice_work",
        device=dev,
        budget_s=7000.0,
        site=f"{OUT}/ice_site",
    )
    gl = gl_fuse.run_gl(
        gl_pkg,
        items,
        workdir=f"{OUT}/gl_work",
        device=dev,
        budget_s=7000.0,
        site=f"{OUT}/ice_site",
        wheels=os.path.join(ice_pkg, "wheels"),
    )
    log(f"[fwd] ice={len(ice)} gl={len(gl)}")
    fwd = {mid: {"cands": L, "ice": ice.get(mid), "gl": gl.get(mid)} for mid, L in cands.items()}
    json.dump(fwd, open(f"{OUT}/fwd_scores.json", "w"), default=float)
    REPORT["fwd_molecules"] = len(cands)
except Exception as exc:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    REPORT["fwd_error"] = repr(exc)

for d in ("ice_work", "gl_work", "ice_site"):
    shutil.rmtree(f"{OUT}/{d}", ignore_errors=True)
REPORT["seconds"] = time.time() - T0
json.dump(REPORT, open(f"{OUT}/score_report.json", "w"), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
