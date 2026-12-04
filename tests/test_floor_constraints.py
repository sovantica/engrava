"""Tests for ``scripts/floor_constraints.py``, which feeds the ``min-versions`` CI job.

The script turns the lower bounds in ``[project] dependencies`` into pip
constraints, and checks the installed versions against them. The real
``pyproject.toml`` is compared with the output so the floors keep one source;
the parsing and the check are driven with small ``pyproject.toml`` files and a
stubbed version lookup, never the ambient environment.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "floor_constraints.py"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


@pytest.fixture(scope="module")
def floors_module() -> Any:  # noqa: ANN401 -- a module loaded from a path
    """Load ``scripts/floor_constraints.py`` as a module for direct testing."""
    spec = importlib.util.spec_from_file_location("floor_constraints", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_pyproject(tmp_path: Path, dependencies: list[str]) -> Path:
    listed = ", ".join(f'"{dependency}"' for dependency in dependencies)
    path = tmp_path / "pyproject.toml"
    path.write_text(f"[project]\nname = 'demo'\ndependencies = [{listed}]\n", encoding="utf-8")
    return path


def _installed(versions: dict[str, str]) -> Callable[[str], str]:
    def lookup(name: str) -> str:
        try:
            return versions[name]
        except KeyError:
            raise importlib.metadata.PackageNotFoundError(name) from None

    return lookup


def _project_table() -> dict[str, Any]:
    with PYPROJECT_PATH.open("rb") as handle:
        return tomllib.load(handle)["project"]


def _name_of(requirement: str) -> str:
    return re.split(r"[<>=!~\[ ;]", requirement, maxsplit=1)[0]


def test_there_is_one_pin_per_runtime_dependency_at_its_declared_floor(
    floors_module: Any,  # noqa: ANN401
) -> None:
    declared = _project_table()["dependencies"]
    assert declared, "pyproject.toml declares no runtime dependencies"

    lines = floors_module.render_constraints(floors_module.runtime_floors()).splitlines()

    assert len(lines) == len(declared)
    for requirement, line in zip(declared, lines, strict=True):
        matched = re.fullmatch(r"([A-Za-z0-9._-]+)\s*>=\s*([0-9][0-9A-Za-z.]*)", requirement)
        assert matched is not None, f"{requirement!r} is not a plain lower bound"
        assert line == f"{matched.group(1)}=={matched.group(2)}"


def test_only_runtime_dependencies_are_pinned(floors_module: Any) -> None:  # noqa: ANN401
    project = _project_table()
    runtime = {_name_of(requirement).lower() for requirement in project["dependencies"]}
    extras_only = {
        _name_of(requirement).lower()
        for requirements in project["optional-dependencies"].values()
        for requirement in requirements
    } - runtime

    pinned = {name.lower() for name, _ in floors_module.runtime_floors()}

    assert pinned == runtime
    assert extras_only, "the extras name nothing outside the runtime set, so this proves nothing"
    assert pinned.isdisjoint(extras_only)


def test_the_script_prints_the_constraints_when_run_as_a_script() -> None:
    completed = subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert completed.stdout.splitlines()
    assert all(
        re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][0-9A-Za-z.]*", line)
        for line in completed.stdout.splitlines()
    )
    assert completed.stderr == ""


class TestReadingAFloor:
    def test_the_lower_bound_is_the_pin_whatever_else_the_entry_says(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        path = _write_pyproject(
            tmp_path, ["alpha>=1.2.3", "Beta_two >= 4.5", "gamma>=0.1.0,<0.2.0", "delta<3,>=2.0"]
        )

        assert floors_module.runtime_floors(path) == [
            ("alpha", "1.2.3"),
            ("Beta_two", "4.5"),
            ("gamma", "0.1.0"),
            ("delta", "2.0"),
        ]

    @pytest.mark.parametrize(
        "requirement",
        [
            "alpha",
            "alpha<3",
            "alpha==1.2.3",
            "alpha~=1.2",
            "alpha>=1.0,>=2.0",
            "alpha[extra]>=1.0",
            "alpha>=1.0; python_version < '3.12'",
            "alpha @ https://example.invalid/alpha.whl",
            "alpha>=",
        ],
    )
    def test_an_entry_without_one_plain_lower_bound_is_refused(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
        requirement: str,
    ) -> None:
        path = _write_pyproject(tmp_path, ["beta>=1.0", requirement])

        with pytest.raises(floors_module.FloorError, match="cannot read a floor"):
            floors_module.runtime_floors(path)

    def test_a_project_with_no_runtime_dependencies_is_refused(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        with pytest.raises(floors_module.FloorError, match="declares no runtime dependencies"):
            floors_module.runtime_floors(_write_pyproject(tmp_path, []))

    def test_the_pins_are_rendered_one_per_line_in_declared_order(
        self,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        rendered = floors_module.render_constraints([("zeta", "1.0"), ("alpha", "2.0.1")])

        assert rendered == "zeta==1.0\nalpha==2.0.1\n"


class TestCheckingTheInstalledVersions:
    def test_every_dependency_at_its_floor_passes(
        self,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        floors = [("alpha", "1.2.3"), ("beta", "4.5")]

        problems = floors_module.version_mismatches(
            floors, _installed({"alpha": "1.2.3", "beta": "4.5"})
        )

        assert problems == []

    def test_a_dependency_above_its_floor_is_named_with_both_versions(
        self,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        floors = [("alpha", "1.2.3"), ("beta", "4.5")]

        problems = floors_module.version_mismatches(
            floors, _installed({"alpha": "1.2.4", "beta": "4.5"})
        )

        assert problems == ["alpha: installed 1.2.4, floor 1.2.3"]

    def test_a_dependency_below_its_floor_is_a_mismatch_too(
        self,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        problems = floors_module.version_mismatches(
            [("alpha", "1.2.3")], _installed({"alpha": "1.2.2"})
        )

        assert problems == ["alpha: installed 1.2.2, floor 1.2.3"]

    def test_a_dependency_that_is_not_installed_is_a_mismatch(
        self,
        floors_module: Any,  # noqa: ANN401
    ) -> None:
        problems = floors_module.version_mismatches([("alpha", "1.2.3")], _installed({}))

        assert problems == ["alpha: not installed (floor 1.2.3)"]

    @pytest.mark.parametrize(
        ("installed", "floor"), [("6.0.0", "6.0"), ("6.0", "6.0.0"), ("2.11", "2.11.0")]
    )
    def test_trailing_zero_release_numbers_name_the_same_version(
        self,
        floors_module: Any,  # noqa: ANN401
        installed: str,
        floor: str,
    ) -> None:
        assert (
            floors_module.version_mismatches([("alpha", floor)], _installed({"alpha": installed}))
            == []
        )

    @pytest.mark.parametrize(
        ("installed", "floor"),
        [("6.0.1", "6.0"), ("6.1", "6.0"), ("10.0", "1.0"), ("1.0rc1", "1.0")],
    )
    def test_a_different_release_is_not_the_floor(
        self,
        floors_module: Any,  # noqa: ANN401
        installed: str,
        floor: str,
    ) -> None:
        problems = floors_module.version_mismatches(
            [("alpha", floor)], _installed({"alpha": installed})
        )

        assert problems == [f"alpha: installed {installed}, floor {floor}"]


class TestTheCommandLine:
    def test_the_check_passes_and_names_the_pins_when_every_floor_holds(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = _write_pyproject(tmp_path, ["alpha>=1.2.3", "beta>=4.5"])

        code = floors_module.main(
            ["--check"],
            pyproject=path,
            installed_version=_installed({"alpha": "1.2.3", "beta": "4.5"}),
        )

        captured = capsys.readouterr()
        assert code == 0
        assert "alpha==1.2.3, beta==4.5" in captured.out
        assert captured.err == ""

    def test_the_check_fails_and_names_each_dependency_off_its_floor(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = _write_pyproject(tmp_path, ["alpha>=1.2.3", "beta>=4.5", "gamma>=7.0"])

        code = floors_module.main(
            ["--check"],
            pyproject=path,
            installed_version=_installed({"alpha": "2.0", "beta": "4.5"}),
        )

        captured = capsys.readouterr()
        assert code == 1
        assert "alpha: installed 2.0, floor 1.2.3" in captured.err
        assert "gamma: not installed (floor 7.0)" in captured.err
        assert "beta" not in captured.err
        assert captured.out == ""

    def test_without_the_flag_it_prints_the_constraints_and_checks_nothing(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = _write_pyproject(tmp_path, ["alpha>=1.2.3", "beta>=4.5"])

        code = floors_module.main([], pyproject=path, installed_version=_installed({}))

        assert code == 0
        assert capsys.readouterr().out == "alpha==1.2.3\nbeta==4.5\n"

    @pytest.mark.parametrize("arguments", [[], ["--check"]])
    def test_an_unreadable_floor_exits_2_with_the_reason(
        self,
        tmp_path: Path,
        floors_module: Any,  # noqa: ANN401
        capsys: pytest.CaptureFixture[str],
        arguments: list[str],
    ) -> None:
        path = _write_pyproject(tmp_path, ["alpha"])

        code = floors_module.main(arguments, pyproject=path, installed_version=_installed({}))

        captured = capsys.readouterr()
        assert code == 2
        assert "cannot read a floor from 'alpha'" in captured.err
        assert captured.out == ""
