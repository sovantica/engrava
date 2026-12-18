"""Pins how the workflow files are linted and what the release job passes.

Every file in ``.github/workflows/`` is linted by one pinned actionlint, from
``make workflow-lint``, both on a developer machine (``make gate`` and ``make
check``) and in the ``lint`` job of ``ci.yml``. The pin lives in its own
optional extra, ``workflow-lint``: the package is published only as an sdist
and building it downloads a binary from GitHub, so the ``dev`` extra, which
every CI job installs, must not carry it.

The release job's app-token step passes the app's client ID from a repository
variable, and the one ignore file the lint needs for that step is pinned to
exactly the two findings it exists for.

Everything here reads files (strict YAML, ``tomllib``, the Makefile text); the
linter itself is never run, so the file needs no network. That the linter
really does go red on a broken workflow is shown by running it, not by this file.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests._workflow_yaml import load_workflow_text

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
MAKEFILE_PATH = REPO_ROOT / "Makefile"
CONTRIBUTING_PATH = REPO_ROOT / "CONTRIBUTING.md"
CI_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"
ACTIONLINT_CONFIG_PATH = REPO_ROOT / ".github" / "actionlint.yaml"

EXTRA = "workflow-lint"
TARGET = "workflow-lint"
RECURSIVE_CALL = "@$(MAKE) workflow-lint"
CI_COMMAND = "make workflow-lint PYTHON=python"
APP_TOKEN_ACTION = "actions/create-github-app-token@v3"  # noqa: S105


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _extras() -> dict[str, list[str]]:
    extras = _pyproject()["project"]["optional-dependencies"]
    assert isinstance(extras, dict)
    return extras


def _workflow(path: Path) -> dict[str, Any]:
    return load_workflow_text(path.read_text(encoding="utf-8"))


def _recipe(target: str) -> list[str]:
    """Return the tab-indented recipe lines of ``target``, in order, joined across ``\\``."""
    lines = MAKEFILE_PATH.read_text(encoding="utf-8").splitlines()
    header = re.compile(rf"^{re.escape(target)}\s*:(?!=)")
    recipe: list[str] = []
    in_recipe = False
    pending = ""
    for line in lines:
        if not in_recipe:
            in_recipe = header.match(line) is not None
            continue
        if not line.startswith("\t"):
            if not line.strip():
                continue
            break
        pending += line.lstrip("\t").rstrip()
        if pending.endswith("\\"):
            pending = pending[:-1] + " "
            continue
        recipe.append(pending)
        pending = ""
    return recipe


def _phony_targets() -> set[str]:
    targets: set[str] = set()
    for line in MAKEFILE_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith(".PHONY:"):
            targets.update(line.removeprefix(".PHONY:").split())
    return targets


def _index_of(recipe: list[str], line: str) -> int:
    assert line in recipe, f"{line!r} is not a line of the recipe {recipe!r}"
    return recipe.index(line)


class TestThePin:
    """The actionlint pin sits in an extra of its own, exactly."""

    def test_the_extra_pins_actionlint_exactly(self) -> None:
        requirements = _extras().get(EXTRA)

        assert requirements is not None, f"pyproject.toml declares no {EXTRA!r} extra"
        assert len(requirements) == 1
        assert re.fullmatch(r"actionlint-py==[0-9]+(\.[0-9]+)+", requirements[0]), requirements

    def test_dev_does_not_carry_it(self) -> None:
        assert _extras().get(EXTRA) is not None
        assert not [req for req in _extras()["dev"] if "actionlint" in req.lower()]

    def test_the_package_dependencies_and_other_extras_do_not_carry_it(self) -> None:
        assert _extras().get(EXTRA) is not None
        project = _pyproject()["project"]
        carriers = [
            name
            for name, requirements in _extras().items()
            if name != EXTRA and any("actionlint" in req.lower() for req in requirements)
        ]
        assert carriers == []
        assert not [dep for dep in project["dependencies"] if "actionlint" in dep.lower()]


class TestTheMakeTarget:
    """``make workflow-lint`` runs the pinned binary from the selected interpreter."""

    def test_the_target_is_phony(self) -> None:
        assert TARGET in _phony_targets()

    def test_the_executable_comes_from_the_selected_interpreters_scripts_directory(self) -> None:
        recipe = _recipe(TARGET)
        text = "\n".join(recipe)

        assert recipe, f"the Makefile has no {TARGET!r} recipe"
        assert "$(PYTHON) -c 'import sysconfig; print(sysconfig.get_path(\"scripts\"))'" in text
        assert "$$scripts_dir/actionlint" in text

    def test_no_line_runs_a_bare_actionlint_from_the_path(self) -> None:
        recipe = _recipe(TARGET)
        assert recipe, f"the Makefile has no {TARGET!r} recipe"
        command_word = re.compile(r"(?:^|[;&|(]\s*|\bthen\s+|\bdo\s+|\belse\s+)@?actionlint\b")

        offenders = [line for line in recipe if command_word.search(line)]

        assert offenders == []

    def test_the_invocation_has_no_file_argument_and_turns_both_integrations_off(self) -> None:
        text = "\n".join(_recipe(TARGET))

        final_command = text.rsplit("; ", 1)[-1].strip()

        assert final_command == '"$$exe" -shellcheck= -pyflakes=', final_command

    def test_a_missing_executable_prints_an_additive_install_into_the_selected_interpreter(
        self,
    ) -> None:
        text = "\n".join(_recipe(TARGET))

        assert "hint='$(PYTHON) -m pip install -e \".[dev,workflow-lint]\"'" in text
        assert 'hint=\'uv pip install --python "$(PYTHON)" -e ".[dev,workflow-lint]"\'' in text
        assert "$(PYTHON) -m pip --version" in text
        assert "uv sync" not in re.sub(r"'uv sync --extra[^']*'", "", text)

    @pytest.mark.parametrize("target", ["gate", "check"])
    def test_the_recursive_call_is_exactly_the_plain_line(self, target: str) -> None:
        recipe = _recipe(target)
        assert recipe, f"the Makefile has no {target!r} recipe"

        mentions = [line for line in recipe if TARGET in line]

        assert mentions == [RECURSIVE_CALL]

    def test_gate_runs_it_after_typecheck_and_before_the_goldens_check(self) -> None:
        recipe = _recipe("gate")
        goldens = next(
            (line for line in recipe if "regenerate_search_goldens.py --check" in line),
            None,
        )
        assert goldens is not None

        assert (
            _index_of(recipe, "@$(MAKE) typecheck")
            < _index_of(recipe, RECURSIVE_CALL)
            < _index_of(recipe, goldens)
        )

    def test_check_runs_it_after_typecheck_and_before_the_tests(self) -> None:
        recipe = _recipe("check")

        assert (
            _index_of(recipe, "@$(MAKE) typecheck")
            < _index_of(recipe, RECURSIVE_CALL)
            < _index_of(recipe, "@$(MAKE) test")
        )


class TestTheSetupInstallsTheExtra:
    """Local setup installs both extras, so a fresh environment can run the gate."""

    def test_make_install_installs_dev_and_the_extra(self) -> None:
        installs = [line for line in _recipe("install") if "install -e" in line]

        assert installs == ['$(PIP) install -e ".[dev,workflow-lint]"']

    def test_the_contributor_setup_installs_dev_and_the_extra(self) -> None:
        text = CONTRIBUTING_PATH.read_text(encoding="utf-8")
        setup_commands = re.findall(r'^pip install -e "(\.\[[^\]]*\])"$', text, flags=re.MULTILINE)

        assert setup_commands == [".[dev,workflow-lint]"]


class TestTheCiLintJob:
    """The ``lint`` job installs the extra and calls the same target."""

    def test_the_job_installs_the_extra(self) -> None:
        lint = _workflow(CI_PATH)["jobs"]["lint"]

        installs = [
            step["run"]
            for step in lint["steps"]
            if isinstance(step.get("run"), str) and "pip install -e" in step["run"]
        ]

        assert installs == ['pip install -e ".[dev,workflow-lint]"']

    def test_no_other_job_installs_it(self) -> None:
        jobs = _workflow(CI_PATH)["jobs"]

        installing = sorted(
            name
            for name, job in jobs.items()
            if any(EXTRA in str(step.get("run", "")) for step in job.get("steps", []))
        )

        assert installing == ["lint"]

    def test_an_unconditional_step_follows_ruff_format(self) -> None:
        steps = _workflow(CI_PATH)["jobs"]["lint"]["steps"]
        names = [step.get("name") for step in steps]
        assert "Ruff format" in names
        assert "Lint workflow files" in names

        step = steps[names.index("Lint workflow files")]

        assert names.index("Lint workflow files") > names.index("Ruff format")
        assert step["run"] == CI_COMMAND
        assert "if" not in step

    def test_neither_the_step_nor_the_job_may_fail_without_failing_the_run(self) -> None:
        lint = _workflow(CI_PATH)["jobs"]["lint"]
        names = [step.get("name") for step in lint["steps"]]
        assert "Lint workflow files" in names
        step = lint["steps"][names.index("Lint workflow files")]

        assert step.get("continue-on-error", False) is False
        assert lint.get("continue-on-error", False) is False


class TestTheTestMatrix:
    """One failing interpreter leg does not cancel the others."""

    def test_fail_fast_is_off(self) -> None:
        strategy = _workflow(CI_PATH)["jobs"]["test"]["strategy"]

        assert strategy.get("fail-fast") is False


class TestTheActionlintIgnoreFile:
    """The one ignore file names one workflow and the two findings it is for."""

    def _config(self) -> dict[str, Any]:
        assert ACTIONLINT_CONFIG_PATH.is_file(), f"{ACTIONLINT_CONFIG_PATH} does not exist"
        return load_workflow_text(ACTIONLINT_CONFIG_PATH.read_text(encoding="utf-8"))

    def test_exactly_one_path_is_configured(self) -> None:
        config = self._config()

        assert set(config) == {"paths"}
        assert list(config["paths"]) == [".github/workflows/release.yml"]
        assert set(config["paths"][".github/workflows/release.yml"]) == {"ignore"}

    def test_exactly_two_anchored_patterns_naming_the_action_and_its_inputs(self) -> None:
        patterns = self._config()["paths"][".github/workflows/release.yml"]["ignore"]

        assert len(patterns) == 2
        assert all(pattern.startswith("^") for pattern in patterns)
        assert all(APP_TOKEN_ACTION in pattern for pattern in patterns)
        assert sum('"app-id"' in pattern for pattern in patterns) == 1
        assert sum('"client-id"' in pattern for pattern in patterns) == 1
        for pattern in patterns:
            re.compile(pattern)

    def test_the_patterns_match_the_two_messages_and_no_other_action(self) -> None:
        patterns = self._config()["paths"][".github/workflows/release.yml"]["ignore"]
        missing = (
            'missing input "app-id" which is required by '
            'action "actions/create-github-app-token@v3". '
            'all required inputs are "app-id", "private-key"'
        )
        undefined = (
            'input "client-id" is not defined in action "actions/create-github-app-token@v3".'
            ' available inputs are "app-id"'
        )
        other = 'input "client-id" is not defined in action "actions/upload-artifact@v7". x'

        matched = [
            [bool(re.search(pattern, message)) for pattern in patterns]
            for message in (missing, undefined, other)
        ]

        assert sorted(sum(row) for row in matched) == [0, 1, 1]
        assert matched[2] == [False, False]


class TestTheReleaseAppToken:
    """The release job's token step passes the client ID, a variable, and the key."""

    def _release_steps(self) -> list[dict[str, Any]]:
        steps = _workflow(RELEASE_PATH)["jobs"]["release"]["steps"]
        assert isinstance(steps, list)
        return steps

    def test_one_token_step_passes_exactly_the_client_id_and_the_key(self) -> None:
        steps = [step for step in self._release_steps() if step.get("uses") == APP_TOKEN_ACTION]

        assert len(steps) == 1
        assert steps[0]["id"] == "app-token"
        assert steps[0]["with"] == {
            "client-id": "${{ vars.ENGRAVA_RELEASE_APP_CLIENT_ID }}",
            "private-key": "${{ secrets.ENGRAVA_RELEASE_APP_PRIVATE_KEY }}",
        }

    def test_semantic_release_gets_the_token_from_that_step(self) -> None:
        steps = [
            step for step in self._release_steps() if step.get("name") == "Run semantic-release"
        ]

        assert len(steps) == 1
        assert steps[0]["env"]["GITHUB_TOKEN"] == "${{ steps.app-token.outputs.token }}"  # noqa: S105
