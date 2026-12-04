"""The four release scripts that parse a version string accept and reject the same strings.

``check_schema_release_gate.py``, ``check_computed_version_matches_target.py``,
``check_release_target_tag_is_reachable.py`` and
``check_main_carries_the_released_tag.py`` each carry their own copy of the
version rule (the duplication is deliberate: each is run standalone from a
different point in the release, and none imports another). This module is what
keeps the copies together: it loads all four and runs one table of inputs
through them, and the four must agree on accepting or rejecting each input and
on the tuple they parse.

Three of them take a bare ``MAJOR.MINOR.PATCH`` string; the main-tag gate takes
a tag, so it is given the same input with a ``v`` in front. What each does with
a rejected input (raise, or ignore a tag that is not a version) is the caller's
and is not compared here.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

Version = tuple[int, int, int]

_HUGE_COMPONENT = "1" + "0" * 4999
_NINETEEN_DIGITS = "1" + "0" * 18
_EIGHTEEN_DIGITS = "9" * 18

# (input, the tuple every parser must return, or None when every parser must reject it)
CASES: list[tuple[str, Version | None]] = [
    # What the pipeline produces, and the edges of what is canonical.
    ("0.8.0", (0, 8, 0)),
    ("0.10.0", (0, 10, 0)),
    ("1.0.0", (1, 0, 0)),
    ("0.0.0", (0, 0, 0)),
    ("10.20.30", (10, 20, 30)),
    (f"{_EIGHTEEN_DIGITS}.0.0", (int(_EIGHTEEN_DIGITS), 0, 0)),
    # A component that is not canonical.
    ("01.0.0", None),
    ("0.08.0", None),
    ("0.8.00", None),
    ("-1.0.0", None),
    ("+1.0.0", None),
    # Digits that are not the ten ASCII digits.
    ("1\u0662.0.0", None),
    ("\uff10.8.0", None),
    # Whitespace around a version is part of the string.
    (" 0.8.0", None),
    ("0.8.0 ", None),
    ("0.8.0\n", None),
    ("\n0.8.0", None),
    ("0.8.0\r\n", None),
    ("0.8.0\t", None),
    ("\u00a00.8.0", None),
    ("0.8.0\u00a0", None),
    # Not MAJOR.MINOR.PATCH.
    ("v0.8.0", None),
    ("0.8.0rc1", None),
    ("0.8.0-rc.1", None),
    ("0.8.0+build.5", None),
    ("0.8.0.1", None),
    ("0.8", None),
    ("0.8.", None),
    (".8.0", None),
    ("a.b.c", None),
    ("", None),
    # A component with more digits than any release has.
    (f"{_NINETEEN_DIGITS}.0.0", None),
    (f"0.{_NINETEEN_DIGITS}.0", None),
    (f"0.0.{_NINETEEN_DIGITS}", None),
    (f"{_HUGE_COMPONENT}.0.0", None),
    (f"0.0.{_HUGE_COMPONENT}", None),
]


def _load(filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), SCRIPTS / filename)
    if spec is None or spec.loader is None:
        msg = f"could not load {filename}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raising(
    parse: Callable[[str], Version],
    error: type[Exception],
) -> Callable[[str], Version | None]:
    """Return ``parse`` with its rejection (``error``) turned into ``None``."""

    def parsed(text: str) -> Version | None:
        try:
            return parse(text)
        except error:
            return None

    return parsed


@pytest.fixture
def parsers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Callable[[str], Version | None]]:
    """The four parsers, each as ``text -> tuple`` or ``None`` when it rejects ``text``."""
    schema = _load("check_schema_release_gate.py")
    computed = _load("check_computed_version_matches_target.py")
    target_tag = _load("check_release_target_tag_is_reachable.py")
    main_tag = _load("check_main_carries_the_released_tag.py")

    monkeypatch.setattr(target_tag, "REPO_ROOT", tmp_path)

    def target_tag_parse(text: str) -> Version | None:
        # This script reads its version from release-target.json and returns it as text.
        (tmp_path / "release-target.json").write_text(
            json.dumps({"version": text}, ensure_ascii=True), encoding="ascii"
        )
        try:
            declared = target_tag.read_declared_target()
        except target_tag.GateInputError:
            return None
        major, minor, patch = (int(part) for part in declared.split("."))
        return major, minor, patch

    return {
        "schema gate": _raising(schema.parse_version, schema.GateInputError),
        "computed-version gate": _raising(computed.parse_version, computed.GateInputError),
        "target-tag gate": target_tag_parse,
        "main-tag gate": lambda text: main_tag.parse_tag_version("v" + text),
    }


def _label(text: str) -> str:
    return repr(text if len(text) < 40 else f"{text[:12]}...({len(text)} characters)")


class TestTheFourParsersAgree:
    """One table of inputs, four parsers, one answer."""

    @pytest.mark.parametrize(("text", "expected"), CASES, ids=[_label(t) for t, _ in CASES])
    def test_every_parser_gives_the_expected_answer(
        self,
        parsers: dict[str, Callable[[str], Version | None]],
        text: str,
        expected: Version | None,
    ) -> None:
        answers = {name: parse(text) for name, parse in parsers.items()}

        assert set(answers.values()) == {expected}, (_label(text), answers)

    def test_the_table_has_inputs_on_both_sides(self) -> None:
        accepted = [text for text, expected in CASES if expected is not None]
        rejected = [text for text, expected in CASES if expected is None]

        assert len(accepted) >= 5
        assert len(rejected) >= 25


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603
        ["git", "-c", "user.name=gate", "-c", "user.email=gate@example.invalid", *args],  # noqa: S607
        cwd=repo,
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull},
    )


def _tag_exists(tag: str) -> bool:
    completed = subprocess.run(  # noqa: S603
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"],  # noqa: S607
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def _run_schema_gate(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the schema gate as the release does, against this repository."""
    return subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPTS / "check_schema_release_gate.py"), *args],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


class TestTheSchemaGateOnABadVersion:
    """A version that is not a version is an input error, never a traceback."""

    @pytest.fixture
    def repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Path]:
        """The gate, reading a one-commit repository tagged ``v0.7.2`` instead of this one."""
        gate = _load("check_schema_release_gate.py")
        _git(tmp_path, "init", "-q")
        for relative, text in (
            (gate.SCHEMA_CONSTANTS_PATH, "CORE_SCHEMA_HEAD_VERSION = 22\n"),
            (gate.SCHEMA_SQL_PATH, "PRAGMA user_version = 22;\n"),
        ):
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-q", "--no-verify", "-m", "snapshot")
        _git(tmp_path, "tag", "v0.7.2")
        monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
        return gate, tmp_path

    def test_a_5000_digit_component_is_an_input_error_with_a_one_line_message(
        self,
        repo: tuple[ModuleType, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gate, _path = repo

        code = gate.main(["--old-tag", "v0.7.2", "--new-version", f"{_HUGE_COMPONENT}.0.0"])

        captured = capsys.readouterr()
        assert code == 1
        assert len(captured.err.splitlines()) == 1
        assert captured.err.startswith("schema release gate: ")
        assert "is not a MAJOR.MINOR.PATCH version" in captured.err
        assert "PASS" not in captured.out

    @pytest.mark.parametrize("version", ["0.7.3 ", " 0.7.3", "0.7.3\n", "00.7.3", "0.7.03"])
    def test_a_version_that_only_looks_like_one_is_an_input_error(
        self,
        repo: tuple[ModuleType, Path],
        capsys: pytest.CaptureFixture[str],
        version: str,
    ) -> None:
        gate, _path = repo

        code = gate.main(["--old-tag", "v0.7.2", "--new-version", version])

        captured = capsys.readouterr()
        assert code == 1
        assert "is not a MAJOR.MINOR.PATCH version" in captured.err
        assert "PASS" not in captured.out

    def test_a_version_that_is_one_still_passes(
        self,
        repo: tuple[ModuleType, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gate, _path = repo

        code = gate.main(["--old-tag", "v0.7.2", "--new-version", "0.7.3"])

        assert code == 0
        assert "SCHEMA RELEASE GATE: PASS" in capsys.readouterr().out


@pytest.mark.skipif(not _tag_exists("v0.7.2"), reason="requires the v0.7.2 tag in this checkout")
class TestTheSchemaGateOnThisRepository:
    """The release's own invocation, against this repository's own history."""

    def test_the_next_minor_passes_against_the_last_release(self) -> None:
        completed = _run_schema_gate("--old-tag", "v0.7.2", "--new-version", "0.8.0")

        assert completed.returncode == 0, completed.stderr
        assert "SCHEMA RELEASE GATE: PASS" in completed.stdout

    def test_a_5000_digit_component_exits_one_without_a_traceback(self) -> None:
        completed = _run_schema_gate(
            "--old-tag", "v0.7.2", "--new-version", f"{_HUGE_COMPONENT}.0.0"
        )

        assert completed.returncode == 1
        assert "Traceback" not in completed.stderr
        assert len(completed.stderr.splitlines()) == 1
        assert completed.stderr.startswith("schema release gate: ")
