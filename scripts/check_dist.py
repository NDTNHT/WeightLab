"""Check the exact WeightLab distributions before promoting the CI artifact."""

import os
import re
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path


def check(directory: Path, tag: str | None = None) -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    version = project["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a stable X.Y.Z project version")
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"Tag must match the project version: v{version}")

    prefix = f"neural_weight_lab-{version}"
    wheel = directory / f"{prefix}-py3-none-any.whl"
    source = directory / f"{prefix}.tar.gz"
    if set(directory.glob("*.whl")) | set(directory.glob("*.tar.gz")) != {
        wheel,
        source,
    }:
        raise ValueError("Expected exactly one matching wheel and source archive")

    with zipfile.ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(
            archive.read(f"{prefix}.dist-info/METADATA")
        )
        if metadata["Name"] != project["name"] or metadata["Version"] != version:
            raise ValueError("Inconsistent wheel metadata")
        entry_points = archive.read(f"{prefix}.dist-info/entry_points.txt").decode()
        for name, target in project["scripts"].items():
            if f"{name} = {target}" not in entry_points.splitlines():
                raise ValueError(f"Missing console script: {name}")
        for member in (
            "weightlab/jobs.py",
            "weightlab/job_worker.py",
            "weightlab/skills/neural-weight-analysis/SKILL.md",
            f"{prefix}.dist-info/licenses/LICENSE",
        ):
            archive.getinfo(member)
        if archive.testzip() is not None:
            raise ValueError("Corrupt wheel")

    with tarfile.open(source, "r:gz") as archive:
        for member in (
            "LICENSE",
            "uv.lock",
            "pyproject.toml",
            "scripts/check_mcp_jobs.py",
            "tests/test_jobs_stdio.py",
            "weightlab/server.py",
        ):
            if not archive.getmember(f"{prefix}/{member}").isfile():
                raise ValueError(f"Expected regular file: {member}")
    print(f"Verified {wheel.name} and {source.name}")


if __name__ == "__main__":
    tag = (
        os.environ["GITHUB_REF_NAME"] if os.getenv("GITHUB_REF_TYPE") == "tag" else None
    )
    check(Path(sys.argv[1]), tag)
