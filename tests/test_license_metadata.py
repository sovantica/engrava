"""Pins the licence metadata in ``pyproject.toml`` and what a build makes of it.

Setuptools deprecates ``license = {text = ...}`` and the ``License ::``
classifier and stops supporting them after 2027-02-18. The metadata is the SPDX
string ``license = "MIT"`` with ``license-files`` so the wheel still carries
``LICENSE``. An SPDX string needs setuptools 77.0.3 or later, so the build
requirement is raised to that and an older setuptools in the old range cannot
be asked to read a field it rejects.

The structure tests read ``pyproject.toml``. The build test builds a wheel from a
copy of the tree with the setuptools of the running environment and shows what the
build prints and what the wheel carries. The floor test does the same with
setuptools pinned at the build requirement's floor, in a throwaway venv; that needs
the network (a package index), so it runs only when ``ENGRAVA_RUN_BUILD_FLOOR_CHECK=1``
is set.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
RUN_FLOOR_CHECK = "ENGRAVA_RUN_BUILD_FLOOR_CHECK"
SPDX_FLOOR = (77, 0, 3)
_BUILD_WHEEL = "import setuptools.build_meta as b; b.build_wheel('dist')"


def _pyproject() -> dict[str, Any]:
    with PYPROJECT_PATH.open("rb") as handle:
        return tomllib.load(handle)


def _setuptools_floor() -> tuple[int, ...]:
    requires = _pyproject()["build-system"]["requires"]
    floors = [r for r in requires if r.startswith("setuptools")]
    assert len(floors) == 1
    matched = re.fullmatch(r"setuptools\s*>=\s*(\d+(?:\.\d+)*)", floors[0])
    assert matched is not None, f"cannot read a setuptools floor from {floors[0]!r}"
    return tuple(int(part) for part in matched.group(1).split("."))


def test_the_licence_is_an_spdx_string_and_the_wheel_is_told_to_carry_the_file() -> None:
    project = _pyproject()["project"]

    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert "MIT License" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")


def test_no_licence_classifier_is_declared() -> None:
    classifiers = _pyproject()["project"]["classifiers"]

    assert classifiers
    assert [c for c in classifiers if c.startswith("License ::")] == []


def test_the_build_requirement_is_a_setuptools_that_reads_an_spdx_licence() -> None:
    assert _setuptools_floor() >= SPDX_FLOOR


def _build_wheel(python: str, tree: Path) -> tuple[str, Path]:
    """Build the wheel of a copy of the tree with *python*'s setuptools.

    Returns the build's combined output and the wheel it made.
    """
    shutil.copytree(
        REPO_ROOT / "src", tree / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
    )
    for name in ("pyproject.toml", "LICENSE", "README.md", "MANIFEST.in", "CHANGELOG.md"):
        shutil.copy(REPO_ROOT / name, tree / name)
    shutil.copytree(REPO_ROOT / "docs", tree / "docs")
    completed = subprocess.run(  # noqa: S603
        [python, "-c", _BUILD_WHEEL],
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    wheel = next((tree / "dist").glob("engrava-*.whl"))
    return output, wheel


def _assert_wheel_is_built_with_the_spdx_licence(output: str, wheel: Path) -> None:
    assert "deprecat" not in output.lower(), output
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")
    assert "License-Expression: MIT" in metadata.splitlines()
    assert "License-File: LICENSE" in metadata.splitlines()
    assert not [line for line in metadata.splitlines() if line.startswith("Classifier: License")]
    assert any(n.endswith(".dist-info/licenses/LICENSE") for n in names)


def _setuptools_version(python: str) -> tuple[int, ...] | None:
    """Return the setuptools version *python* has, or ``None`` when it has none installed."""
    completed = subprocess.run(  # noqa: S603
        [python, "-c", "import setuptools; print(setuptools.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return tuple(int(part) for part in re.findall(r"\d+", completed.stdout)[:3])


def test_a_build_prints_no_licence_deprecation_and_the_wheel_carries_the_licence(
    tmp_path: Path,
) -> None:
    installed = _setuptools_version(sys.executable)
    if installed is None or installed < SPDX_FLOOR:
        pytest.skip("this environment has no setuptools at the build requirement's floor")

    output, wheel = _build_wheel(sys.executable, tmp_path)

    _assert_wheel_is_built_with_the_spdx_licence(output, wheel)


@pytest.mark.skipif(
    os.environ.get(RUN_FLOOR_CHECK) != "1",
    reason=f"needs the network (package index); set {RUN_FLOOR_CHECK}=1 to run it",
)
def test_a_build_at_the_setuptools_floor_prints_no_deprecation_and_passes_twine(
    tmp_path: Path,
) -> None:
    floor = ".".join(str(part) for part in _setuptools_floor())
    venv = tmp_path / "floor-venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)  # noqa: S603
    python = str(venv / "bin" / "python")
    subprocess.run(  # noqa: S603
        [python, "-m", "pip", "install", "--quiet", f"setuptools=={floor}", "twine"], check=True
    )
    installed = _setuptools_version(python)
    assert installed is not None
    assert ".".join(map(str, installed)) == floor

    output, wheel = _build_wheel(python, tmp_path / "tree")

    _assert_wheel_is_built_with_the_spdx_licence(output, wheel)
    checked = subprocess.run(  # noqa: S603
        [python, "-m", "twine", "check", str(wheel)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
