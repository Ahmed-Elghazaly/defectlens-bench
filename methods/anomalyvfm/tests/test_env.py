"""The run environment is the official pin list minus two proven-irrelevant packages, and the hashed lock is current (S3)."""

import importlib.metadata as md
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DROPPED = {"opencv-contrib-python", "diffusers"}  # DECISIONS 2026-11-29 S3: duplicate cv2; generation-only


def norm(name: str) -> str:
    """PEP 503 normalised project name (ADEval == adeval, scikit_learn == scikit-learn)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def official_pins() -> dict[str, str]:
    lines = (REPO / "third_party/AnomalyVFM/requirements.txt").read_text().split()
    return {norm(n): v for n, v in (line.split("==") for line in lines)}


def our_pins() -> dict[str, str]:
    # Python 3.10 has no tomllib, so the dependency block is read with a regex (it is a flat list of strings)
    text = (REPO / "pyproject.toml").read_text()
    block = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    return {norm(n): v for n, v in re.findall(r'"([A-Za-z0-9_.-]+)==([^"]+)"', block)}


def test_pins_are_the_official_list_minus_the_two_dropped():
    official = official_pins()
    assert len(official) == 15
    assert DROPPED <= set(official)
    expected = {n: v for n, v in official.items() if n not in DROPPED}
    assert our_pins() == expected


def test_requires_python_310():
    assert 'requires-python = "==3.10.*"' in (REPO / "pyproject.toml").read_text()
    assert sys.version_info[:2] == (3, 10)


def test_exported_lock_is_current_and_fully_hashed():
    exported = subprocess.run(
        ["uv", "export", "--format", "requirements-txt", "--no-dev", "--no-emit-project", "--locked"],
        cwd=REPO, check=True, capture_output=True, text=True,
    ).stdout
    committed = (REPO / "env/requirements.lock.txt").read_text()
    # the first two lines are uv's comment naming the command (it includes the -o path when written to a file)
    assert exported.splitlines()[2:] == committed.splitlines()[2:]
    packages = re.findall(r"^([a-z0-9][a-z0-9._-]*)==(\S+)", committed, flags=re.M)
    assert len(packages) > 40
    for name, _ in packages:  # every requirement block carries at least one sha256 hash
        block = committed.split(f"\n{name}==", 1)[1].split("\n", 1)[1]
        assert block.lstrip().startswith("--hash=sha256:"), name
    locked = dict(packages)
    for name, version in our_pins().items():
        assert locked[name] == version
    assert not DROPPED & set(locked)
    assert locked["certifi"] >= "2026.10.18"  # GHSA-6q48-6c7w-9gw2 fixed version


def test_installed_versions_match_the_pins():
    for name, version in our_pins().items():
        assert md.version(name) == version, name


def test_exactly_one_distribution_provides_cv2():
    providers = [d.metadata["Name"] for d in md.distributions()
                 if any(str(f).startswith("cv2/") for f in (d.files or []))]
    assert providers == ["opencv-python"]
    import cv2
    assert cv2.__version__ == "4.11.0"


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac-only wheel choice")
def test_mac_scipy_is_the_loadable_wheel():
    import scipy.sparse.linalg  # noqa: F401  # fails to load with the macOS-14 wheel on macOS 27 (K§4.1)
    wheel = md.distribution("scipy").read_text("WHEEL")
    assert "macosx_12_0_arm64" in wheel
