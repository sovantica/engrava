"""Where the publish gate sits in the release workflow, the release config and CI.

The workflow files are parsed (YAML and JSON), and the two commands that matter
most are run the way their runners run them, against a stand-in for the build.
Every term is invented (see ``_publish_denylist_support``).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from tests._publish_denylist_support import (
    DENYLIST,
    ENV_NAME,
    REPO_ROOT,
    SCRIPT_PATH,
    SCRIPT_RELATIVE,
    SINGLE_TERM,
    assert_no_term,
    clean_environment,
    clean_repo,
    commit,
    git,
    write_tracked,
)
from tests._shell_command import INTERPRETERS, script_argv
from tests._workflow_yaml import load_workflow_text

if TYPE_CHECKING:
    from pathlib import Path

WORKFLOWS = REPO_ROOT / ".github" / "workflows"
RELEASE_PATH = WORKFLOWS / "release.yml"
CI_PATH = WORKFLOWS / "ci.yml"
RELEASERC_PATH = REPO_ROOT / ".releaserc.json"
SECRET_REFERENCE = "${{ secrets.PUBLISH_DENYLIST }}"  # noqa: S105
VERIFY_SCRIPT = "scripts/verify_release_artifacts.sh"
BUILD_MARKERS = ("pip install -e", "npx semantic-release", "python -m build", "verify_release")
STEP_KEYS = {"name", "env", "run"}
FORWARD_OPTION = "--pass-denylist"


def _release_job() -> dict[str, Any]:
    workflow = load_workflow_text(RELEASE_PATH.read_text(encoding="utf-8"))
    job = workflow["jobs"]["release"]
    assert isinstance(job, dict)
    return job


def _release_steps() -> list[dict[str, Any]]:
    steps = _release_job()["steps"]
    assert isinstance(steps, list)
    return steps


def _step_index(steps: list[dict[str, Any]], name: str) -> int:
    matching = [index for index, step in enumerate(steps) if step.get("name") == name]
    assert len(matching) == 1, f"expected exactly one step named {name!r}"
    return matching[0]


def _gate_steps() -> dict[str, dict[str, Any]]:
    steps = _release_steps()
    return {
        "scan": steps[1],
        "install": steps[_step_index(steps, "Install release-gate dependencies")],
        "release": steps[_step_index(steps, "Run semantic-release")],
    }


class TestReleaseWorkflow:
    def test_the_job_checks_out_the_full_history_first(self) -> None:
        first = _release_steps()[0]
        assert first["uses"].startswith("actions/checkout@")
        assert first["with"]["fetch-depth"] == 0

    def test_the_tree_and_history_scan_is_the_first_step_after_checkout(self) -> None:
        argv = script_argv(_release_steps()[1].get("run"), SCRIPT_RELATIVE)
        assert argv is not None
        assert argv[0] in INTERPRETERS
        assert argv[1:] == [SCRIPT_RELATIVE, "--tree", "--history"]

    def test_the_scan_comes_before_the_install_and_before_semantic_release(self) -> None:
        steps = _release_steps()
        install = _step_index(steps, "Install release-gate dependencies")
        release = _step_index(steps, "Run semantic-release")
        assert 1 < install < release

    def test_nothing_runs_before_the_scan_but_the_checkout(self) -> None:
        assert [step for step in _release_steps()[:1] if "run" in step] == []

    @pytest.mark.parametrize("which", ["scan", "install", "release"])
    def test_the_step_gets_the_secret_through_env(self, which: str) -> None:
        assert _gate_steps()[which]["env"][ENV_NAME] == SECRET_REFERENCE

    def test_the_secret_is_named_in_no_other_place(self) -> None:
        text = RELEASE_PATH.read_text(encoding="utf-8")
        assert text.count(SECRET_REFERENCE) == 3

    @pytest.mark.parametrize("which", ["scan", "install", "release"])
    def test_nothing_on_the_step_can_skip_it_or_excuse_its_failure(self, which: str) -> None:
        assert set(_gate_steps()[which]) <= STEP_KEYS

    def test_the_install_runs_through_the_wrapper(self) -> None:
        argv = script_argv(_gate_steps()["install"]["run"], SCRIPT_RELATIVE)
        assert argv is not None
        assert argv[0] in INTERPRETERS
        assert argv[2:6] == ["--run", "--", "pip", "install"]
        assert "-e" in argv
        assert FORWARD_OPTION not in argv

    def test_semantic_release_runs_through_the_wrapper(self) -> None:
        argv = script_argv(_gate_steps()["release"]["run"], SCRIPT_RELATIVE)
        assert argv is not None
        assert argv[0] in INTERPRETERS
        assert argv[1:] == [
            SCRIPT_RELATIVE,
            "--run",
            "--pass-denylist",
            "--",
            "npx",
            "semantic-release",
        ]

    def test_no_command_that_builds_from_the_checkout_runs_outside_the_wrapper(self) -> None:
        for step in _release_steps():
            run = step.get("run")
            if isinstance(run, str) and any(marker in run for marker in BUILD_MARKERS):
                argv = script_argv(run, SCRIPT_RELATIVE)
                assert argv is not None, f"step {step.get('name')!r} builds outside the gate"
                assert argv[2] == "--run"
                assert "--" in argv

    def test_only_the_semantic_release_step_passes_the_list_to_its_command(self) -> None:
        passing = []
        for step in _release_steps():
            argv = script_argv(step.get("run"), SCRIPT_RELATIVE)
            if argv is not None and FORWARD_OPTION in argv:
                passing.append(step["name"])
        assert passing == ["Run semantic-release"]

    def test_publish_needs_the_release_job(self) -> None:
        workflow = load_workflow_text(RELEASE_PATH.read_text(encoding="utf-8"))
        needs = workflow["jobs"]["publish"]["needs"]
        assert needs == "release" or "release" in needs

    def test_the_publish_job_never_checks_out_or_builds(self) -> None:
        workflow = load_workflow_text(RELEASE_PATH.read_text(encoding="utf-8"))
        steps = workflow["jobs"]["publish"]["steps"]
        assert not any(str(step.get("uses", "")).startswith("actions/checkout@") for step in steps)


def _plugins() -> list[Any]:
    config = json.loads(RELEASERC_PATH.read_text(encoding="utf-8"))
    plugins = config["plugins"]
    assert isinstance(plugins, list)
    return plugins


def _plugin_name(plugin: Any) -> str:  # noqa: ANN401
    return plugin if isinstance(plugin, str) else plugin[0]


def _prepare_commands() -> list[tuple[int, str]]:
    return [
        (index, plugin[1]["prepareCmd"])
        for index, plugin in enumerate(_plugins())
        if not isinstance(plugin, str) and "prepareCmd" in plugin[1]
    ]


def _index_of_plugin(name: str) -> int:
    return next(i for i, plugin in enumerate(_plugins()) if _plugin_name(plugin) == name)


def _verify_command() -> tuple[int, str]:
    matching = [(i, cmd) for i, cmd in _prepare_commands() if "verify_release_artifacts" in cmd]
    assert len(matching) == 1, "the artifact check must be wired exactly once"
    return matching[0]


class TestReleaseConfig:
    def test_the_artifact_check_runs_through_the_wrapper(self) -> None:
        _, command = _verify_command()
        assert shlex.split(command) == [
            "python",
            SCRIPT_RELATIVE,
            "--run",
            "--",
            "bash",
            VERIFY_SCRIPT,
            "${nextRelease.version}",
        ]
        assert script_argv(command, SCRIPT_RELATIVE) is not None

    def test_the_artifact_check_does_not_receive_the_list(self) -> None:
        assert FORWARD_OPTION not in _verify_command()[1]
        assert FORWARD_OPTION not in RELEASERC_PATH.read_text(encoding="utf-8")

    def test_it_comes_after_the_version_bump_and_before_the_git_and_github_plugins(self) -> None:
        position, _ = _verify_command()
        bump = next(i for i, cmd in _prepare_commands() if "bump_pyproject_version" in cmd)
        changelog = _index_of_plugin("@semantic-release/changelog")
        assert changelog < bump < position
        assert position < _index_of_plugin("@semantic-release/git")
        assert position < _index_of_plugin("@semantic-release/github")

    def test_no_other_prepare_command_builds_or_runs_the_artifact_check(self) -> None:
        for _, command in _prepare_commands():
            assert "python -m build" not in command
            assert command == _verify_command()[1] or "verify_release" not in command


@pytest.fixture
def python_shim(tmp_path: Path) -> Path:
    """A directory whose ``python`` and ``python3`` are the interpreter running these tests."""
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python").symlink_to(sys.executable)
    (shim / "python3").symlink_to(sys.executable)
    return shim


@pytest.fixture
def prepare_dir(tmp_path: Path) -> Path:
    """A directory shaped like the checkout, with a stand-in for the artifact check."""
    root = tmp_path / "checkout"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT_PATH, root / SCRIPT_RELATIVE)
    stub = root / VERIFY_SCRIPT
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'echo "stub ran with $1" > ran.txt\n'
        'echo "${PUBLISH_DENYLIST+set}" > child_env.txt\n'
        "echo stub output\n"
        'if [ -n "${STUB_FILE:-}" ]; then mkdir -p dist; : > "dist/${STUB_FILE}"; fi\n',
        encoding="utf-8",
    )
    return root


def _run_prepare(
    root: Path, shim: Path, denylist: str | None, **extra: str
) -> subprocess.CompletedProcess[str]:
    """Run the release config's artifact-check command the way the exec plugin runs it."""
    command = _verify_command()[1].replace("${nextRelease.version}", "1.2.3")
    env = clean_environment(denylist)
    env["PATH"] = f"{shim}{os.pathsep}{env.get('PATH', '')}"
    env.update(extra)
    return subprocess.run(  # noqa: S603
        ["/bin/sh", "-c", command],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestThePrepareCommandAsReleaseRunsIt:
    def test_a_clean_build_passes_and_its_output_is_printed(
        self, prepare_dir: Path, python_shim: Path
    ) -> None:
        completed = _run_prepare(prepare_dir, python_shim, DENYLIST)
        assert completed.returncode == 0
        assert completed.stdout == "stub output\n"
        assert (prepare_dir / "ran.txt").read_text(encoding="utf-8") == "stub ran with 1.2.3\n"

    def test_the_check_does_not_see_the_list(self, prepare_dir: Path, python_shim: Path) -> None:
        assert _run_prepare(prepare_dir, python_shim, DENYLIST).returncode == 0
        assert (prepare_dir / "child_env.txt").read_text(encoding="utf-8") == "\n"

    @pytest.mark.parametrize("denylist", [None, "", "\n  \n"])
    def test_no_or_an_empty_variable_exits_two_and_the_check_never_runs(
        self, prepare_dir: Path, python_shim: Path, denylist: str | None
    ) -> None:
        completed = _run_prepare(prepare_dir, python_shim, denylist)
        assert completed.returncode == 2
        assert completed.stdout == ""
        assert not (prepare_dir / "ran.txt").exists()

    def test_a_hit_exits_one_and_the_output_is_not_printed(
        self, prepare_dir: Path, python_shim: Path
    ) -> None:
        completed = _run_prepare(
            prepare_dir, python_shim, DENYLIST, STUB_FILE=f"{SINGLE_TERM}_data.txt"
        )
        assert completed.returncode == 1
        assert "stub output" not in completed.stdout + completed.stderr
        assert_no_term(completed.stdout, completed.stderr)

    def test_a_failed_control_exits_two_and_the_check_never_runs(
        self, prepare_dir: Path, python_shim: Path
    ) -> None:
        completed = _run_prepare(prepare_dir, python_shim, f"{SINGLE_TERM}\nbad\udcffterm")
        assert completed.returncode == 2
        assert not (prepare_dir / "ran.txt").exists()
        assert_no_term(completed.stdout, completed.stderr)


def _ci_scan_job() -> tuple[str, dict[str, Any]]:
    workflow = load_workflow_text(CI_PATH.read_text(encoding="utf-8"))
    matching = [
        (name, job)
        for name, job in workflow["jobs"].items()
        if any(SCRIPT_RELATIVE in str(step.get("run", "")) for step in job["steps"])
    ]
    assert len(matching) == 1, "expected exactly one CI job that runs the gate"
    return matching[0]


def _ci_scan_step() -> dict[str, Any]:
    _, job = _ci_scan_job()
    steps = [step for step in job["steps"] if SCRIPT_RELATIVE in str(step.get("run", ""))]
    assert len(steps) == 1
    return steps[0]


class TestCiWorkflow:
    def test_the_step_gets_the_secret_through_env(self) -> None:
        assert _ci_scan_step()["env"][ENV_NAME] == SECRET_REFERENCE

    def test_the_job_checks_out_the_repository_and_scans_the_tree(self) -> None:
        _, job = _ci_scan_job()
        assert job["steps"][0]["uses"].startswith("actions/checkout@")
        assert "--tree" in _ci_scan_step()["run"]

    def test_the_step_is_not_skipped_by_a_condition_on_the_secret(self) -> None:
        # The secret is not readable in an `if`; the skip is in the step's own shell block.
        name, job = _ci_scan_job()
        assert "if" not in job, name
        assert "if" not in _ci_scan_step()

    @pytest.fixture
    def ci_checkout(self, tmp_path: Path) -> Path:
        repo = clean_repo(tmp_path / "ci-repo")
        (repo / "scripts").mkdir()
        shutil.copy(SCRIPT_PATH, repo / SCRIPT_RELATIVE)
        git(repo, "add", SCRIPT_RELATIVE)
        commit(repo, "chore: add the gate")
        return repo

    def _run_step(
        self, repo: Path, shim: Path, denylist: str | None
    ) -> subprocess.CompletedProcess[str]:
        env = clean_environment(denylist)
        env["PATH"] = f"{shim}{os.pathsep}{env.get('PATH', '')}"
        return subprocess.run(  # noqa: S603
            ["bash", "-e", "-c", _ci_scan_step()["run"]],  # noqa: S607
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    @pytest.mark.parametrize("denylist", [None, ""])
    def test_without_the_secret_the_step_says_so_and_succeeds(
        self, ci_checkout: Path, python_shim: Path, denylist: str | None
    ) -> None:
        write_tracked(ci_checkout, "notes.txt", f"{SINGLE_TERM}\n")
        completed = self._run_step(ci_checkout, python_shim, denylist)
        assert completed.returncode == 0
        assert completed.stdout.startswith("::notice::")
        assert "skipped" in completed.stdout
        assert "clean" not in completed.stdout

    def test_with_the_secret_a_clean_tree_passes(
        self, ci_checkout: Path, python_shim: Path
    ) -> None:
        completed = self._run_step(ci_checkout, python_shim, DENYLIST)
        assert (completed.returncode, completed.stderr) == (0, "")
        assert "clean (tree)" in completed.stdout

    def test_with_the_secret_a_hit_fails_the_step(
        self, ci_checkout: Path, python_shim: Path
    ) -> None:
        write_tracked(ci_checkout, "notes.txt", f"{SINGLE_TERM}\n")
        completed = self._run_step(ci_checkout, python_shim, DENYLIST)
        assert completed.returncode == 1
        assert_no_term(completed.stdout, completed.stderr)

    def test_with_a_blank_secret_the_step_fails_instead_of_passing(
        self, ci_checkout: Path, python_shim: Path
    ) -> None:
        completed = self._run_step(ci_checkout, python_shim, "\n")
        assert completed.returncode == 2
