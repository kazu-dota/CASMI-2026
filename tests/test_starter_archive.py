import hashlib
import json
import subprocess
import sys
from zipfile import ZipFile

import yaml

from scripts.build_starter import NAME, SHARED, STARTER, build


def test_starter_archive(tmp_path):
    first = build(tmp_path)
    assert first.read_bytes() == build(tmp_path / "second").read_bytes()
    digest = hashlib.sha256(first.read_bytes()).hexdigest()
    assert first.with_suffix(".zip.sha256").read_text().split() == [digest, first.name]
    with ZipFile(first) as archive:
        expected = {f"{NAME}/{path}" for path in (*SHARED, *STARTER, "scripts/launch-agent.sh")}
        assert set(archive.namelist()) == expected
        for info in archive.infolist():
            body = archive.read(info).decode("utf8").lower()
            for term in ("casmi", "enveda", "mrr@25", "rdkit", "kazu-dota", "val_np"):
                assert term not in body, info.filename
            if info.filename.endswith(".sh"):
                assert info.external_attr >> 16 & 0o111
                assert "\r" not in body
        archive.extractall(tmp_path)
    root = tmp_path / NAME
    roles = yaml.safe_load((root / "agents.yml").read_text(encoding="utf8"))["roles"]
    for role in roles.values():
        assert (root / role["role_file"]).is_file()
    for path in (root / ".github").rglob("*.yml"):
        yaml.safe_load(path.read_text(encoding="utf8"))
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "harness.eval.run",
            "--pred",
            "examples/pred.csv",
            "--truth",
            "examples/truth.csv",
            "--exp-id",
            "demo",
        ],
        cwd=root,
        check=True,
    )
    result = json.loads((root / "experiments/demo/metrics.json").read_bytes())
    assert result["metric"] == "accuracy"
    assert result["cv"] == 0.75
    assert not (root / "wiki/Research").exists()
