"""Pins the wiring of the ``min-versions`` job of ``ci.yml``.

The job runs the suite with every runtime dependency at the floor
``pyproject.toml`` declares. It only means that if the floors come from
``pyproject.toml``, every install step is held to them, and the installed
versions are checked right before pytest, so each of those is read from the
workflow here (strict YAML). The step that writes the floors is also executed as
the workflow words it, because a redirection that writes to the wrong place
would pass a text check and give every later step an empty constraints file.

What the job then does on a hosted runner is shown by a run, not by this file.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from tests._workflow_yaml import load_workflow_text

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
JOB = "min-versions"
TEST_JOB = "test"
CONSTRAINTS_ARGUMENT = '-c "${CONSTRAINTS_FILE}"'
WRITE_COMMAND = 'python scripts/floor_constraints.py > "${CONSTRAINTS_FILE}"'
CHECK_COMMAND = "python scripts/floor_constraints.py --check"
RUNNER_TEMP_EXPRESSION = "${{ runner.temp }}"


def _jobs() -> dict[str, Any]:
    workflow = load_workflow_text(WORKFLOW_PATH.read_text(encoding="utf-8"))
    return workflow["jobs"]


def _job() -> dict[str, Any]:
    return _jobs()[JOB]


def _steps() -> list[dict[str, Any]]:
    return _job()["steps"]


def _commands(step: dict[str, Any]) -> list[str]:
    run = step.get("run", "")
    assert isinstance(run, str)
    return [
        line.strip()
        for line in run.replace("\\\n", " ").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _all_commands() -> list[tuple[int, str]]:
    return [(i, c) for i, step in enumerate(_steps()) for c in _commands(step)]


def _index_of_command(command: str) -> int:
    found = [i for i, c in _all_commands() if c == command]
    assert len(found) == 1, f"expected exactly one step running {command!r}, found {len(found)}"
    return found[0]


def _lowest_supported_python() -> str:
    with PYPROJECT_PATH.open("rb") as handle:
        requires = tomllib.load(handle)["project"]["requires-python"]
    matched = re.fullmatch(r">=\s*(\d+\.\d+)(?:\.\d+)?", requires)
    assert matched is not None, f"cannot read the lowest Python from {requires!r}"
    return matched.group(1)


def test_the_job_runs_on_the_lowest_supported_python() -> None:
    setups = [s for s in _steps() if str(s.get("uses", "")).startswith("actions/setup-python@")]

    assert len(setups) == 1
    assert setups[0]["with"]["python-version"] == _lowest_supported_python()


def test_the_floors_are_written_by_the_generator_before_any_install() -> None:
    # The runner context is available in a step's env and not in a job's, so each step that
    # uses the constraints file names it, and every one names the same path.
    assert "CONSTRAINTS_FILE" not in _job().get("env", {})
    using = [s for s in _steps() if any("${CONSTRAINTS_FILE}" in c for c in _commands(s))]
    paths = {s.get("env", {}).get("CONSTRAINTS_FILE", "") for s in using}
    assert using
    assert len(paths) == 1
    assert paths.pop().startswith(RUNNER_TEMP_EXPRESSION + "/")
    written = _index_of_command(WRITE_COMMAND)
    installs = [i for i, c in _all_commands() if re.search(r"\bpip install\b", c)]

    assert installs
    assert written < min(installs)


def test_every_install_step_takes_the_floor_constraints() -> None:
    installs = [c for _, c in _all_commands() if re.search(r"\bpip install\b", c)]

    assert len(installs) >= 2
    assert [c for c in installs if CONSTRAINTS_ARGUMENT not in c] == []


def test_the_test_dependencies_are_installed_under_the_constraints() -> None:
    dependency_installs = [c for _, c in _all_commands() if '".[dev]"' in c]

    assert len(dependency_installs) == 1
    assert CONSTRAINTS_ARGUMENT in dependency_installs[0]
    assert "--no-deps" not in dependency_installs[0]


def test_the_versions_are_checked_immediately_before_the_suite() -> None:
    steps = _steps()
    commands = _all_commands()
    pytest_steps = [i for i, c in commands if c.startswith("pytest")]
    assert len(pytest_steps) == 1

    checked = _index_of_command(CHECK_COMMAND)

    assert checked == pytest_steps[0] - 1
    assert steps[checked].get("run", "").strip() == CHECK_COMMAND


def test_nothing_is_installed_after_the_versions_are_checked() -> None:
    checked = _index_of_command(CHECK_COMMAND)

    later = [c for i, c in _all_commands() if i > checked and re.search(r"\binstall\b", c)]

    assert later == []


def test_the_job_runs_the_same_full_suite_as_the_test_job() -> None:
    ours = _steps()[-1]
    theirs = _jobs()[TEST_JOB]["steps"][-1]

    assert ours["name"] == theirs["name"] == "Run tests"
    assert ours["run"] == theirs["run"]
    assert ours["env"] == theirs["env"]
    assert _job()["needs"] == _jobs()[TEST_JOB]["needs"]
    assert not any(token for token in ours["run"].split()[1:] if not token.startswith("-"))


def test_the_step_that_writes_the_floors_writes_the_generator_s_output(tmp_path: Path) -> None:
    constraints = tmp_path / "runtime-floors.txt"
    interpreter_dir = tmp_path / "bin"
    interpreter_dir.mkdir()
    (interpreter_dir / "python").symlink_to(sys.executable)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PATH"] = f"{interpreter_dir}{os.pathsep}{env['PATH']}"
    env["CONSTRAINTS_FILE"] = str(constraints)

    subprocess.run(  # noqa: S603
        ["bash", "-e", "-c", WRITE_COMMAND],  # noqa: S607
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    generated = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO_ROOT / "scripts" / "floor_constraints.py")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert generated
    assert constraints.read_text(encoding="utf-8") == generated
