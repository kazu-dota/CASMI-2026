"""Build a standalone ZIP from explicitly selected infrastructure and starter files."""

import hashlib
import stat
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = "experiment-loop"
SHARED = (
    ".gitattributes",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/research.yml",
    ".github/labels.yml",
    ".github/pull_request_template.md",
    ".github/workflows/agent-dispatch.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/labels.yml",
    ".github/workflows/lifecycle.yml",
    ".github/workflows/pr-policy.yml",
    "CLAUDE.md",
    "agents.yml",
    "harness/__init__.py",
    "harness/eval/__init__.py",
    "harness/eval/api.py",
    "harness/eval/run.py",
    "harness/tracking/__init__.py",
    "harness/tracking/metrics.schema.json",
    "scripts/gpu-run.sh",
    "scripts/guard_files.py",
    "scripts/idea-review.sh",
    "scripts/idea_review.py",
    "scripts/kaggle-push.sh",
    "scripts/lifecycle.py",
    "scripts/policy.py",
    "scripts/pr_policy.py",
    "tests/test_idea_review.py",
)
STARTER = (
    ".agents/protocols/idea-review.md",
    ".agents/roles/data-scientist.md",
    ".agents/roles/ideator.md",
    ".agents/roles/prioritizer.md",
    ".agents/roles/researcher.md",
    ".agents/roles/reviewer.md",
    ".agents/roles/scientist.md",
    ".github/ISSUE_TEMPLATE/idea.yml",
    ".github/ISSUE_TEMPLATE/submission.yml",
    ".gitignore",
    "AGENTS.md",
    "COMPETITION.md",
    "README.md",
    "competition/__init__.py",
    "competition/eval_impl.py",
    "examples/pred.csv",
    "examples/truth.csv",
    "pyproject.toml",
    "scripts/check_plan.py",
    "scripts/run-agent.sh",
    "tests/test_starter.py",
    "wiki/Experiment-Log.md",
)


def build(destination: Path) -> Path:
    sources = {name: ROOT / name for name in SHARED}
    sources.update({name: ROOT / "starter" / name for name in STARTER})
    sources["scripts/launch-agent.sh"] = ROOT / "scripts/run-agent.sh"
    if len(sources) != len(SHARED) + len(STARTER) + 1:
        raise ValueError("duplicate archive path")

    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{NAME}.zip"
    with ZipFile(output, "w") as archive:
        for name, path in sorted(sources.items()):
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError(f"expected a regular file: {name}")
            data = path.read_text(encoding="utf-8").encode("utf-8")
            info = ZipInfo(f"{NAME}/{name}")
            info.create_system = 3
            mode = 0o755 if name.endswith(".sh") else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(
        f"{digest}  {output.name}\n", encoding="ascii", newline="\n"
    )
    return output


if __name__ == "__main__":
    print(build(ROOT / "dist"))
