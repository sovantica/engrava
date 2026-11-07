"""Tests for what the smoke gate's table says: headroom, and both sources.

The gate prints, for every binding criterion, the benchmark's own threshold
and verdict (``runner``), the gate's committed floor and verdict (``gate``),
and the slack: how many more questions could go wrong before the gate's floor
fails, in whole questions. A row with no slack left carries ``WARN``. None of
this changes the exit code.

The synthetic benchmark takes about five minutes, so every test replaces
:func:`check_smoke_gate.run_synthetic_benchmark` with a payload shaped like
the runner's JSON and reads the table off the real ``main``.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_smoke_gate.py"

AC9A = "AC-9a synthesis coverage"
AC9B = "AC-9b direct neutrality"
AC8 = "AC-8  sanity tolerance"
AC8B = "AC-8b sanity (boost=1.0)"

# The questions each binding dataset holds, and the runner's own threshold text.
_QUESTIONS = {AC9A: 30, AC9B: 30, AC8: 24, AC8B: 24}
_RULE_TEXT = {AC9A: ">= 0.80", AC9B: "<= 0.05", AC8: "<= 0.05", AC8B: "<= 0.05"}


@pytest.fixture
def gate() -> ModuleType:
    """Load ``scripts/check_smoke_gate.py`` as a module."""
    spec = importlib.util.spec_from_file_location("check_smoke_gate", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        msg = f"could not load smoke gate module from {SCRIPT_PATH}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry(label: str, value: float) -> dict[str, object]:
    """Return one binding entry as the runner writes it, ``passed`` from its own rule."""
    return {
        "label": label,
        "value": value,
        "threshold": 0.80 if label == AC9A else 0.05,
        "passed": value >= 0.80 if label == AC9A else value <= 0.05,
        "rule_text": _RULE_TEXT[label],
        "questions": _QUESTIONS[label],
    }


def _payload(
    ac9a: float = 30 / 30,
    ac9b: float = 0.0,
    ac8: float = 0.0,
    ac8b: float = 0.0,
) -> dict[str, object]:
    """Return a payload shaped like the runner's JSON, with every question count set."""
    return {
        "binding": [
            _entry(AC9A, ac9a),
            _entry(AC9B, ac9b),
            _entry(AC8, ac8),
            _entry(AC8B, ac8b),
        ],
        "passed": True,
    }


def _binding(payload: dict[str, object], label: str) -> dict[str, object]:
    """Return the binding entry of ``payload`` for ``label``."""
    entries = payload["binding"]
    assert isinstance(entries, list)
    (entry,) = (entry for entry in entries if entry["label"] == label)
    return entry


def _run_main(
    gate: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    payload: dict[str, object],
    *,
    floors: dict[str, float] | None = None,
    runner_exit: int = 0,
) -> tuple[int, str]:
    """Run the real ``main`` over ``payload`` and return ``(exit code, stdout)``."""
    if floors:
        patched = copy.deepcopy(dict(gate.SYNTHETIC_FLOORS))
        for label, floor in floors.items():
            patched[label]["floor"] = floor
        monkeypatch.setattr(gate, "SYNTHETIC_FLOORS", patched)
    monkeypatch.setattr(gate, "run_synthetic_benchmark", lambda **_kw: (runner_exit, payload))
    exit_code = gate.main([])
    return exit_code, capsys.readouterr().out


def _row(out: str, label: str) -> str:
    """Return the measurement row for ``label`` (the floors list above it starts the same way)."""
    rows = [
        line for line in out.splitlines() if line.startswith(f"  {label}") and " runner " in line
    ]
    assert len(rows) == 1, (label, rows)
    return rows[0]


def _slack(row: str) -> str:
    """Return the slack token of a row: a whole number, or ``unknown``."""
    match = re.search(r"slack (-?\d+|unknown)", row)
    assert match is not None, row
    return match.group(1)


def _has_warning(row: str) -> bool:
    return row.rstrip().endswith("WARN")


class TestSlackInQuestions:
    """The table shows each criterion's slack, whole questions, against the gate's floor."""

    def test_synthesis_coverage_on_the_floor_has_no_slack_and_warns(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9a=24 / 30))
        row = _row(out, AC9A)
        assert _slack(row) == "0"
        assert _has_warning(row)
        assert exit_code == 0

    def test_synthesis_coverage_one_question_above_the_floor_has_slack_one(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9a=25 / 30))
        row = _row(out, AC9A)
        assert _slack(row) == "1"
        assert not _has_warning(row)
        assert exit_code == 0

    def test_synthesis_coverage_at_full_marks_has_slack_six(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9a=30 / 30))
        row = _row(out, AC9A)
        assert _slack(row) == "6"
        assert not _has_warning(row)
        assert exit_code == 0

    def test_direct_neutrality_with_no_net_change_has_slack_one(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9b=0.0))
        row = _row(out, AC9B)
        assert _slack(row) == "1"
        assert not _has_warning(row)
        assert exit_code == 0

    def test_sanity_tolerance_at_one_question_of_twenty_four_has_no_slack_and_warns(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac8=1 / 24))
        row = _row(out, AC8)
        assert _slack(row) == "0"
        assert _has_warning(row)
        assert exit_code == 0

    def test_a_row_past_its_floor_shows_negative_slack_and_no_warning(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9a=23 / 30))
        row = _row(out, AC9A)
        assert _slack(row) == "-1"
        assert not _has_warning(row)
        assert exit_code == 1

    def test_the_slack_names_the_question_count_it_is_measured_over(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9a=24 / 30, ac8=1 / 24))
        assert "slack 0 (of 30 questions)" in _row(out, AC9A)
        assert "slack 0 (of 24 questions)" in _row(out, AC8)

    @pytest.mark.parametrize(
        ("label", "questions", "recall_after", "recall_before"),
        [
            (AC9B, 30, 30 / 30, 29 / 30),
            (AC8, 24, 24 / 24, 23 / 24),
            (AC8B, 24, 24 / 24, 23 / 24),
        ],
    )
    def test_a_difference_of_two_recalls_still_reads_as_a_whole_question(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        *,
        label: str,
        questions: int,
        recall_after: float,
        recall_before: float,
    ) -> None:
        # The runner reports abs(on - off); one question apart is not exactly 1 / N in float.
        value = abs(recall_after - recall_before)
        assert value != 1 / questions
        payload = _payload()
        _binding(payload, label)["value"] = value
        exit_code, out = _run_main(gate, monkeypatch, capsys, payload)
        row = _row(out, label)
        assert _slack(row) == "0"
        assert _has_warning(row)
        assert exit_code == 0


class TestSlackIsUnknownWhenItCannotBeKnown:
    """A payload that does not say how many questions it is over prints no slack and no warning."""

    @staticmethod
    def _unknown_row(
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        mutate: Callable[[dict[str, object]], None],
    ) -> tuple[int, str]:
        payload = _payload(ac9a=24 / 30)
        mutate(_binding(payload, AC9A))
        exit_code, out = _run_main(gate, monkeypatch, capsys, payload)
        return exit_code, _row(out, AC9A)

    def test_a_payload_without_questions(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, row = self._unknown_row(
            gate, monkeypatch, capsys, lambda entry: entry.pop("questions")
        )
        assert _slack(row) == "unknown"
        assert not _has_warning(row)
        assert exit_code == 0

    @pytest.mark.parametrize("questions", [None, 0, -30, True, 30.0, "30"])
    def test_a_question_count_that_is_not_a_positive_integer(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        questions: object,
    ) -> None:
        exit_code, row = self._unknown_row(
            gate, monkeypatch, capsys, lambda entry: entry.update(questions=questions)
        )
        assert _slack(row) == "unknown"
        assert not _has_warning(row)
        assert exit_code == 0

    def test_a_rate_that_is_not_a_whole_number_of_that_many_questions(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # 24 of 29 is 0.8276; over 30 questions it is 24.83, not a count.
        exit_code, row = self._unknown_row(
            gate, monkeypatch, capsys, lambda entry: entry.update(value=24 / 29, passed=True)
        )
        assert _slack(row) == "unknown"
        assert not _has_warning(row)
        assert exit_code == 0

    def test_a_rate_above_one(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, row = self._unknown_row(
            gate, monkeypatch, capsys, lambda entry: entry.update(value=31 / 30, passed=True)
        )
        assert _slack(row) == "unknown"
        assert exit_code == 0

    def test_a_value_that_is_not_a_number_fails_the_gate_and_shows_no_slack(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, row = self._unknown_row(
            gate, monkeypatch, capsys, lambda entry: entry.update(value="n/a")
        )
        assert "gate >= 0.80 FAIL" in row
        assert _slack(row) == "unknown"
        assert exit_code == 1

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_a_value_that_is_not_finite_shows_no_slack(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        value: float,
    ) -> None:
        _exit_code, row = self._unknown_row(
            gate, monkeypatch, capsys, lambda entry: entry.update(value=value)
        )
        assert _slack(row) == "unknown"
        assert not _has_warning(row)

    def test_a_label_the_gate_has_no_floor_for(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        payload = _payload()
        extra = _entry(AC8, 0.0)
        extra["label"] = "AC-X extra criterion"
        payload["binding"].append(extra)  # type: ignore[attr-defined]
        exit_code, out = _run_main(gate, monkeypatch, capsys, payload)
        row = _row(out, "AC-X extra criterion")
        assert "gate none n/a" in row
        assert _slack(row) == "unknown"
        assert exit_code == 0


class TestTheTableNamesBothSources:
    """Each row shows the runner's threshold and verdict and the gate's floor and verdict."""

    def test_every_source_agreeing_shows_both_passing(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(gate, monkeypatch, capsys, _payload(ac9a=25 / 30))
        row = _row(out, AC9A)
        assert "runner >= 0.80 PASS" in row
        assert "gate >= 0.80 PASS" in row
        assert exit_code == 0

    def test_a_raised_gate_floor_shows_the_runner_passing_and_the_gate_failing(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exit_code, out = _run_main(
            gate, monkeypatch, capsys, _payload(ac9a=24 / 30), floors={AC9A: 1.01}
        )
        row = _row(out, AC9A)
        assert "runner >= 0.80 PASS" in row
        assert "gate >= 1.01 FAIL" in row
        # The verdict and the exit code are the gate's, as before.
        assert "Synthetic gate: FAIL" in out
        assert "SMOKE GATE: FAIL" in out
        assert "0.800 < floor 1.01" in out
        assert exit_code == 1

    def test_a_relaxed_runner_threshold_shows_the_runner_passing_and_the_gate_failing(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        payload = _payload(ac9a=18 / 30)
        entry = _binding(payload, AC9A)
        entry.update(threshold=0.5, passed=True, rule_text=">= 0.50")
        exit_code, out = _run_main(gate, monkeypatch, capsys, payload)
        row = _row(out, AC9A)
        assert "runner >= 0.50 PASS" in row
        assert "gate >= 0.80 FAIL" in row
        assert "SMOKE GATE: FAIL" in out
        assert exit_code == 1

    def test_a_runner_failure_with_the_floors_held_shows_the_runner_failing(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        payload = _payload(ac9a=25 / 30)
        _binding(payload, AC9A)["passed"] = False
        exit_code, out = _run_main(gate, monkeypatch, capsys, payload, runner_exit=1)
        row = _row(out, AC9A)
        assert "runner >= 0.80 FAIL" in row
        assert "gate >= 0.80 PASS" in row
        assert "SMOKE GATE: FAIL" in out
        assert exit_code == 1

    def test_the_legend_says_what_the_two_sources_and_the_slack_are(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _exit_code, out = _run_main(gate, monkeypatch, capsys, _payload())
        assert "runner = the benchmark's own threshold and verdict" in out
        assert "gate = this script's committed floor and verdict" in out
        assert "slack = questions that can still go wrong" in out


class TestExitCodesAreUnchanged:
    """The slack and the second verdict are display only; the exit code is what it was."""

    @pytest.mark.parametrize(
        ("name", "payload_args", "floors", "runner_exit", "expected"),
        [
            ("on the floor, warns", {"ac9a": 24 / 30}, None, 0, 0),
            ("above the floor", {"ac9a": 25 / 30}, None, 0, 0),
            ("one question below", {"ac9a": 23 / 30}, None, 1, 1),
            ("ceiling held", {"ac9b": 1 / 30, "ac8": 1 / 24, "ac8b": 1 / 24}, None, 0, 0),
            ("ceiling breached", {"ac9b": 2 / 30}, None, 1, 1),
            ("sanity breached", {"ac8": 2 / 24}, None, 1, 1),
            ("boost breached", {"ac8b": 2 / 24}, None, 1, 1),
            ("gate floor raised", {"ac9a": 24 / 30}, {AC9A: 1.01}, 0, 1),
            ("runner exit non-zero, floors held", {"ac9a": 25 / 30}, None, 1, 1),
        ],
    )
    def test_the_exit_code(
        self,
        gate: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        *,
        name: str,
        payload_args: dict[str, float],
        floors: dict[str, float] | None,
        runner_exit: int,
        expected: int,
    ) -> None:
        payload = _payload(**payload_args)
        exit_code, _out = _run_main(
            gate, monkeypatch, capsys, payload, floors=floors, runner_exit=runner_exit
        )
        assert exit_code == expected, name


# (comparator, floor as decimal text)
_FLOORS = [
    (">=", "0.80"),
    (">=", "0.50"),
    (">=", "0.95"),
    ("<=", "0.05"),
    ("<=", "0.10"),
    ("<=", "0.35"),
    (">=", "0.14"),
    ("<=", "0.58"),
]


def _oracle_slack(comparator: str, hundredths: int, questions: int, count: int) -> int:
    """Return the slack by counting whole questions with integer comparisons only.

    A floor of ``hundredths / 100`` holds at ``j`` questions when ``100 * j``
    compares correctly with ``hundredths * questions``; the slack is the
    distance from ``count`` to the nearest ``j`` where it stops holding.
    """
    if comparator == ">=":
        lowest_passing = min(j for j in range(questions + 1) if 100 * j >= hundredths * questions)
        return count - lowest_passing
    highest_passing = max(j for j in range(questions + 1) if 100 * j <= hundredths * questions)
    return highest_passing - count


class TestFloorSlackAgainstAnIntegerOracle:
    """The pure helper agrees with a count of whole questions at every count."""

    @pytest.mark.parametrize("questions", [30, 24, 50])
    @pytest.mark.parametrize(("comparator", "floor_text"), _FLOORS)
    def test_every_count_from_zero_to_all_of_them(
        self,
        gate: ModuleType,
        questions: int,
        comparator: str,
        floor_text: str,
    ) -> None:
        hundredths = round(float(floor_text) * 100)
        for count in range(questions + 1):
            expected = _oracle_slack(comparator, hundredths, questions, count)
            as_a_rate = count / questions
            as_a_difference = abs(questions / questions - (questions - count) / questions)
            for value in (as_a_rate, as_a_difference):
                got = gate.floor_slack(comparator, float(floor_text), value, questions)
                assert got == expected, (comparator, floor_text, questions, count, value)

    def test_the_floor_is_read_as_its_decimal_text_not_its_float(self, gate: ModuleType) -> None:
        # In floating point 0.14 * 50 is 7.000000000000001 and 0.58 * 50 is 28.999999999999996;
        # the floors are exactly 7 and 29 questions.
        assert 0.14 * 50 > 7
        assert 0.58 * 50 < 29
        assert gate.floor_slack(">=", 0.14, 7 / 50, 50) == 0
        assert gate.floor_slack("<=", 0.58, 29 / 50, 50) == 0

    def test_an_unsupported_comparator_has_no_slack(self, gate: ModuleType) -> None:
        assert gate.floor_slack("==", 0.8, 24 / 30, 30) is None

    def test_a_floor_that_is_not_finite_has_no_slack(self, gate: ModuleType) -> None:
        assert gate.floor_slack(">=", float("inf"), 24 / 30, 30) is None
