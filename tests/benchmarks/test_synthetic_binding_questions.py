"""The binding results say how many questions each value is measured over.

Each of the four binding runners builds its own dataset and measures one rate
over it. The result carries the number of questions in that dataset so a reader
of the JSON (the smoke gate) can turn the rate back into whole questions.

The measurement itself (the embedding model, dreaming, retrieval) is the slow
part and is not what is checked here, so each test replaces only the two
measuring calls with a stub that records the dataset it was handed; the runner
functions, their datasets and the result objects are the real ones.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest

from engrava.benchmarks.synthetic import runner

if TYPE_CHECKING:
    from pathlib import Path

    from engrava.benchmarks.synthetic.generate import SyntheticConversation

_PROVIDER = object()


def _questions_in(dataset: tuple[SyntheticConversation, ...]) -> int:
    return sum(len(conversation.questions) for conversation in dataset)


@pytest.fixture
def measured(monkeypatch: pytest.MonkeyPatch) -> list[tuple[SyntheticConversation, ...]]:
    """Stub the two measuring calls; return the datasets they were handed, in order."""
    seen: list[tuple[SyntheticConversation, ...]] = []

    async def fake_coverage(
        conversations: tuple[SyntheticConversation, ...],
        *,
        embedding_provider: object,
    ) -> float:
        assert embedding_provider is _PROVIDER
        seen.append(tuple(conversations))
        return 24 / 30

    def fake_delta(
        *,
        dataset: tuple[SyntheticConversation, ...],
        provider: object,
        top_k: int,
        search_config: object,
    ) -> float:
        assert provider is _PROVIDER
        assert top_k == 5
        seen.append(dataset)
        return 0.0

    monkeypatch.setattr(runner, "measure_synthesis_coverage", fake_coverage)
    monkeypatch.setattr(runner, "_measure_recall_delta", fake_delta)
    return seen


class TestEachRunnerReportsItsQuestionCount:
    """A real result from each of the four runners carries ``questions``."""

    def test_synthesis_coverage(
        self,
        measured: list[tuple[SyntheticConversation, ...]],
    ) -> None:
        result = runner._run_ac9a_synthesis_coverage(provider=_PROVIDER)  # type: ignore[arg-type]
        assert result.questions == 30
        assert result.questions == _questions_in(measured[0])

    def test_direct_neutrality(
        self,
        measured: list[tuple[SyntheticConversation, ...]],
    ) -> None:
        result = runner._run_ac9b_direct_neutrality(provider=_PROVIDER, top_k=5)  # type: ignore[arg-type]
        assert result.questions == 30
        assert result.questions == _questions_in(measured[0])

    def test_sanity_tolerance(
        self,
        measured: list[tuple[SyntheticConversation, ...]],
    ) -> None:
        result = runner._run_ac8_sanity_tolerance(provider=_PROVIDER, top_k=5)  # type: ignore[arg-type]
        assert result.questions == 24
        assert result.questions == _questions_in(measured[0])

    def test_sanity_with_boost_one(
        self,
        measured: list[tuple[SyntheticConversation, ...]],
    ) -> None:
        result = runner._run_ac8b_sanity_with_boost_one(provider=_PROVIDER, top_k=5)  # type: ignore[arg-type]
        assert result.questions == 24
        assert result.questions == _questions_in(measured[0])

    def test_the_four_together_in_the_order_the_gate_reads_them(
        self,
        measured: list[tuple[SyntheticConversation, ...]],
    ) -> None:
        results = runner._run_binding_acs(provider=_PROVIDER, top_k=5)  # type: ignore[arg-type]
        assert [(r.label, r.questions) for r in results] == [
            ("AC-9a synthesis coverage", 30),
            ("AC-9b direct neutrality", 30),
            ("AC-8  sanity tolerance", 24),
            ("AC-8b sanity (boost=1.0)", 24),
        ]
        assert [_questions_in(dataset) for dataset in measured] == [30, 30, 24, 24]


class TestTheFieldIsOptionalAndReachesTheJson:
    """``questions`` defaults to ``None`` and is written into the JSON payload."""

    def test_a_result_built_without_it_has_none(self) -> None:
        result = runner._BindingResult(
            label="AC-9a synthesis coverage",
            value=0.85,
            threshold=0.80,
            passed=True,
            rule_text=">= 0.80",
        )
        assert result.questions is None
        assert asdict(result)["questions"] is None

    def test_the_json_report_carries_the_count(self, tmp_path: Path) -> None:
        target = tmp_path / "binding.json"
        args = runner._CliArgs(
            regenerate=False,
            seed=0,
            n_conversations=0,
            avg_turns_per_conversation=0,
            distraction_density=0.0,
            scenarios=frozenset(),
            output_format="json",
            output_path=target,
            top_k=5,
            with_reproducibility=False,
        )
        report = runner._CliReport(
            binding_results=(
                runner._BindingResult(
                    label="AC-9a synthesis coverage",
                    value=0.80,
                    threshold=0.80,
                    passed=True,
                    rule_text=">= 0.80",
                    questions=30,
                ),
            ),
        )
        runner._write_json_report(report=report, passed=True, args=args)
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert payload["binding"][0]["questions"] == 30
