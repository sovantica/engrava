"""The release workflow publishes by trusted publishing and states its attestations.

``docs/security.md`` tells readers that releases are published from GitHub Actions
by trusted publishing with no stored token, that the files uploaded are the ones
the gates verified, and that each file carries a PyPI attestation naming the
repository, the release workflow and the ``pypi`` environment. The attestation
rests on one input of the publish action; it is stated in the workflow so the
sentence does not depend on the action's default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests._workflow_yaml import load_workflow_text

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"
PUBLISH_ACTION = "pypa/gh-action-pypi-publish@"


def _publish_job() -> dict[str, Any]:
    workflow = load_workflow_text(RELEASE_PATH.read_text(encoding="utf-8"))
    job = workflow["jobs"]["publish"]
    assert isinstance(job, dict)
    return job


def _publish_steps() -> list[dict[str, Any]]:
    steps = _publish_job()["steps"]
    assert isinstance(steps, list)
    return steps


def _publish_step() -> dict[str, Any]:
    matching = [
        step for step in _publish_steps() if str(step.get("uses", "")).startswith(PUBLISH_ACTION)
    ]
    assert len(matching) == 1, "expected exactly one step that uploads to PyPI"
    return matching[0]


def test_the_publish_step_states_attestations_true() -> None:
    options = _publish_step().get("with")
    assert isinstance(options, dict), "the publish step has no `with:` block"
    assert options.get("attestations") is True


def test_the_publish_step_sends_no_stored_token() -> None:
    options = _publish_step().get("with") or {}
    assert "password" not in options
    assert "user" not in options


def test_the_publish_job_runs_in_the_pypi_environment_with_an_oidc_token() -> None:
    job = _publish_job()
    assert job["environment"] == "pypi"
    assert job["permissions"] == {"id-token": "write"}


def test_the_files_are_checked_against_the_gated_manifest_before_the_upload() -> None:
    steps = _publish_steps()
    upload = steps.index(_publish_step())
    checks = [
        index
        for index, step in enumerate(steps)
        if "sha256sum -c SHA256SUMS" in str(step.get("run", ""))
    ]
    assert len(checks) == 1
    assert checks[0] < upload
