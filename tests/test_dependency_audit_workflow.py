"""Pins how the ``dependency-audit`` job of ``ci.yml`` provisions and runs its auditor.

Installing ``pip-audit`` into the environment it audits lets the auditor's own
dependencies (``requests`` and so ``certifi``, ``urllib3``, ...) upgrade a
pinned, vulnerable distribution before anything looks at it, so the gate
reports clean on exactly the tree it exists to fail. The job instead builds a
venv of its own under ``runner.temp``, installs the auditor there, and points it
at the audited environment's ``purelib``.

The structure tests read the workflow (strict YAML) and check that wiring. They
cannot show that the wiring works, so ``test_the_new_steps_report_a_pinned_*``
executes the workflow's own commands against an environment that pins
``certifi==2022.12.7`` and shows that installing the auditor into the audited
environment lets it pass. That test needs
the network (a package index and the advisory service), so it runs only when
``ENGRAVA_RUN_AUDIT_CHECK=1`` is set.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._workflow_yaml import load_workflow_text

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
JOB = "dependency-audit"
RUNNER_TEMP_EXPRESSION = "${{ runner.temp }}"
AUDIT_VENV_REFERENCE = '"${AUDIT_VENV}"'
INSTALL_STEP = "Install pip-audit in its own environment"
AUDIT_STEP = "Run pip-audit"
PACKAGE_STEP = "Install package"

PINNED_DISTRIBUTION = "certifi"
PINNED_VERSION = "2022.12.7"
RUN_LIVE_CHECK = "ENGRAVA_RUN_AUDIT_CHECK"

INSTALL_AUDITOR_COMMAND = '"${AUDIT_VENV}/bin/pip" install pip-audit'
LOCATE_AUDITED_PURELIB_COMMAND = (
    'audited_purelib="$(python -c \'import sysconfig; print(sysconfig.get_paths()["purelib"])\')"'
)
AUDIT_COMMAND = '"${AUDIT_VENV}/bin/pip-audit" --strict --path "${audited_purelib}"'

#: A row of pip-audit's table naming the pinned distribution at its pinned version.
_PINNED_ROW = rf"^{PINNED_DISTRIBUTION}\s+{re.escape(PINNED_VERSION)}\s"

#: The commands that install the auditor into the audited environment itself.
OLD_AUDIT_COMMANDS = "pip install pip-audit\npip-audit --strict\n"


def _job() -> dict[Any, Any]:
    workflow = load_workflow_text(WORKFLOW_PATH.read_text(encoding="utf-8"))
    job = workflow["jobs"][JOB]
    assert isinstance(job, dict)
    return job


def _steps() -> list[dict[str, Any]]:
    return _job()["steps"]


def _step(name: str) -> dict[str, Any]:
    matching = [s for s in _steps() if s.get("name") == name]
    assert len(matching) == 1, f"expected exactly one step named {name!r}"
    return matching[0]


def _commands(step: dict[str, Any]) -> list[str]:
    """Return the step's command lines: comments and blanks dropped, continuations joined."""
    run = step.get("run", "")
    assert isinstance(run, str)
    lines: list[str] = []
    for raw in run.replace("\\\n", " ").splitlines():
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def _all_commands() -> list[tuple[int, str]]:
    """Return ``(step index, command)`` for every command line of every step of the job."""
    return [(i, c) for i, step in enumerate(_steps()) for c in _commands(step)]


def _step_index(name: str) -> int:
    return _steps().index(_step(name))


def test_the_auditor_gets_a_venv_under_the_runner_temp_directory() -> None:
    # The runner context is available in a step's env and not in a job's, so each step that
    # uses the venv names it, and every one names the same path.
    assert "AUDIT_VENV" not in _job().get("env", {})
    using = [s for s in _steps() if any("${AUDIT_VENV}" in c for c in _commands(s))]
    assert [s.get("name") for s in using] == [INSTALL_STEP, AUDIT_STEP]
    paths = {s.get("env", {}).get("AUDIT_VENV", "") for s in using}
    assert len(paths) == 1
    assert paths.pop().startswith(RUNNER_TEMP_EXPRESSION + "/"), (
        "the auditor's venv must live under runner.temp, outside the audited environment"
    )
    creations = [c for _, c in _all_commands() if re.search(r"\bvenv\b", c)]
    assert creations == [f"python -m venv {AUDIT_VENV_REFERENCE}"]


def test_the_auditor_is_installed_only_into_its_own_venv() -> None:
    installs = [(i, c) for i, c in _all_commands() if "pip-audit" in c and "install" in c]

    assert installs == [(_step_index(INSTALL_STEP), INSTALL_AUDITOR_COMMAND)]


def test_the_venv_is_created_before_the_auditor_is_installed_into_it() -> None:
    commands = _commands(_step(INSTALL_STEP))

    assert commands == [f"python -m venv {AUDIT_VENV_REFERENCE}", INSTALL_AUDITOR_COMMAND]


def test_the_audit_runs_the_venv_s_pip_audit_strictly_against_the_audited_purelib() -> None:
    commands = _commands(_step(AUDIT_STEP))

    assert len(commands) == 2
    locate, audit = commands
    assert locate == LOCATE_AUDITED_PURELIB_COMMAND, (
        "the audited path must be the purelib of the interpreter the package was installed into"
    )
    assert audit == AUDIT_COMMAND


def test_every_command_that_names_the_auditor_runs_it_from_the_venv() -> None:
    naming = [c for _, c in _all_commands() if "pip-audit" in c]

    assert len(naming) == 2
    assert all(c.startswith('"${AUDIT_VENV}/bin/') for c in naming)


def test_the_package_is_installed_without_editing_it_before_the_audit() -> None:
    installs = [
        (i, c)
        for i, c in _all_commands()
        if re.match(r"pip install ", c) and c != "pip install --upgrade pip"
    ]

    assert installs == [(_step_index(PACKAGE_STEP), "pip install .")]
    assert _step_index(PACKAGE_STEP) < _step_index(INSTALL_STEP) < _step_index(AUDIT_STEP)


def _run_bash(script: str, *, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run *script* as a workflow ``run`` step does: ``bash -e`` with the step's environment."""
    return subprocess.run(  # noqa: S603
        ["bash", "-e", "-c", script],  # noqa: S607
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _installed_version(python: Path, distribution: str) -> str:
    completed = subprocess.run(  # noqa: S603
        [str(python), "-c", f"import importlib.metadata as m; print(m.version({distribution!r}))"],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _build_audited_environment(root: Path) -> Path:
    """Create a venv holding only the pinned, vulnerable distribution; return its ``bin`` directory.

    pip is brought up to date first, as the job's own package step does, so the
    only advisory left in the tree is the pinned distribution's.
    """
    venv = root / "audited"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)  # noqa: S603
    python = venv / "bin" / "python"
    for args in (
        ["--upgrade", "pip"],
        [f"{PINNED_DISTRIBUTION}=={PINNED_VERSION}"],
    ):
        subprocess.run(  # noqa: S603
            [str(python), "-m", "pip", "install", "--quiet", *args], check=True
        )
    assert _installed_version(python, PINNED_DISTRIBUTION) == PINNED_VERSION
    return venv / "bin"


def _step_environment(bin_dir: Path, runner_temp: Path) -> dict[str, str]:
    """Return the environment a step of the job sees, with the audited interpreter first on PATH."""
    step_env = _step(INSTALL_STEP)["env"]
    audit_venv = step_env["AUDIT_VENV"].replace(RUNNER_TEMP_EXPRESSION, str(runner_temp))
    assert "${{" not in audit_venv, f"unevaluated expression left in {audit_venv!r}"
    env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "PYTHONPATH"}}
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["AUDIT_VENV"] = audit_venv
    return env


@pytest.mark.skipif(
    os.environ.get(RUN_LIVE_CHECK) != "1",
    reason=f"needs the network (package index, advisory service); set {RUN_LIVE_CHECK}=1 to run it",
)
def test_the_audit_steps_report_a_pinned_vulnerable_dependency(
    tmp_path: Path,
) -> None:
    # The workflow's own commands, with the environment pinned to a vulnerable certifi.
    new_dir = tmp_path / "new"
    new_dir.mkdir()
    new_bin = _build_audited_environment(new_dir)
    new_env = _step_environment(new_bin, new_dir)
    install = _run_bash("\n".join(_commands(_step(INSTALL_STEP))), env=new_env, cwd=new_dir)
    assert install.returncode == 0, install.stderr
    audit = _run_bash("\n".join(_commands(_step(AUDIT_STEP))), env=new_env, cwd=new_dir)

    assert _installed_version(new_bin / "python", PINNED_DISTRIBUTION) == PINNED_VERSION
    assert audit.returncode == 1, audit.stdout + audit.stderr
    assert re.search(
        rf"^{PINNED_DISTRIBUTION}\s+{re.escape(PINNED_VERSION)}\s", audit.stdout, re.MULTILINE
    )

    # The same environment audited with the auditor installed into it.
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    old_bin = _build_audited_environment(old_dir)
    old_env = _step_environment(old_bin, old_dir)
    old = _run_bash(OLD_AUDIT_COMMANDS, env=old_env, cwd=old_dir)

    assert _installed_version(old_bin / "python", PINNED_DISTRIBUTION) != PINNED_VERSION
    assert old.returncode == 0, old.stdout + old.stderr
    assert "No known vulnerabilities found" in old.stdout + old.stderr
    assert not re.search(_PINNED_ROW, old.stdout, re.MULTILINE)
