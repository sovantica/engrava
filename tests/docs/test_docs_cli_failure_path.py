"""The CLI pages state what the failure path now does, and what it still cannot promise.

``snapshot`` and ``restore`` report an unusable ``--config`` as a one-line message, so the
page no longer promises a raw traceback there. "Never a hang" is qualified by the one case
the CLI cannot bound, and the deployment page says why. The data-lifecycle page no longer
lists the ``gc --expired --dry-run`` stop condition as a known mismatch.
"""

from __future__ import annotations

import re

from tests.docs._md_blocks import DOCS_DIR


def _text(name: str) -> str:
    return " ".join((DOCS_DIR / name).read_text(encoding="utf-8").split())


class TestTheCliPage:
    def test_it_no_longer_promises_a_traceback_for_an_unreadable_config(self) -> None:
        text = _text("cli.md")

        assert "raw traceback" not in text
        assert "can exit `1` with a raw" not in text
        assert (
            "A `--config` path that cannot even be opened or read (a directory, a permission "
            "error, content that is not valid UTF-8) also exits `1` with a one-line message"
        ) in text
        assert (
            "`snapshot: engrava.yaml: unexpected IsADirectoryError: "
            "[Errno 21] Is a directory: 'engrava.yaml'`"
        ) in text

    def test_never_a_hang_is_qualified_and_points_at_the_deployment_page(self) -> None:
        text = _text("cli.md")

        match = re.search(r"never a stack trace and never a hang \((.*?)\):", text)
        assert match is not None, "the sentence promising no stack trace and no hang moved"
        assert "worker that never answers" in match.group(1)
        assert "deployment.md#if-the-worker-never-answers" in match.group(1)


class TestTheDeploymentPage:
    def test_it_says_the_cli_close_is_unbounded_and_why(self) -> None:
        text = _text("deployment.md")

        assert "The command-line tool is the exception to those bounds." in text
        for name in ("_opened_db", "_read_only_connection"):
            assert f"`{name}`" in text
        for command in ("info", "verify", "query", "gc", "migrate", "export"):
            assert f"`{command}`" in text
        assert "because aiosqlite's worker is a non-daemon thread" in text
        assert "Ctrl-C may not end it either" in text
        assert "terminated from outside" in text


class TestTheDataLifecyclePage:
    def test_the_dry_run_is_documented_as_following_the_stop_condition(self) -> None:
        text = _text("data-lifecycle.md")

        assert "does not mirror the real run's stop condition" not in text
        assert "`--dry-run` follows the real run's stop condition" in text
