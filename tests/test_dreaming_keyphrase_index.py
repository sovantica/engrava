"""A shared corpus index changes how often keyphrases are tokenised, never what they are.

Each case below runs the same calls twice: through the reference copies of the
functions as they were before the index (``tests/_keyphrase_baseline.py``), and through
the current functions sharing one ``KeyphraseCorpusIndex``, the way a dreaming run
shares it across its clusters and its two corpora. Phrases, scores and order are
compared exactly. The cases cover what could make an index disagree: a corpus that
repeats a document, role markers, n-grams that repeat inside a member, two corpora in
one run, a member subset, an empty corpus, tied scores, and a corpus list changed in
place between calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions.dreaming_keyphrases import (
    KeyphraseCorpusIndex,
    extract_simple_keywords,
    top_keyphrases_tfidf,
)
from tests._keyphrase_baseline import (
    baseline_extract_simple_keywords,
    baseline_top_keyphrases_tfidf,
    thought,
)


@dataclass
class Call:
    """One ``top_keyphrases_tfidf`` call: the cluster's texts, its corpus, how many to keep."""

    members: list[str]
    corpus: list[str]
    top_n: int = 5
    then_change_corpus_to: list[str] | None = field(default=None)


_SPREAD = [
    "garden tomato seedlings planted along the fence",
    "violin practice pieces morning scales",
    "tomato garden watered at dawn each morning",
    "train tickets booked for the coast trip",
]

SCENARIOS: dict[str, list[Call]] = {
    "duplicate corpus documents": [
        Call(
            ["alpha beta gamma delta", "alpha beta gamma epsilon"],
            ["alpha beta gamma delta"] * 3 + ["unrelated words entirely"],
        ),
        Call(["alpha beta gamma delta"], ["alpha beta gamma delta"] * 5),
    ],
    "role markers to strip": [
        Call(
            ["[USER] User: tomato garden fence", "[ASSISTANT] Assistant: tomato garden fence"],
            [
                "[SYSTEM] You are helpful\ntomato garden fence",
                "[USER] User: tomato garden seedlings",
                "[ASSISTANT] Assistant: tomato garden fence",
                " tomato garden fence",
            ],
        ),
    ],
    "n-grams and repeated terms inside a member": [
        Call(
            ["alpha beta gamma alpha beta gamma alpha beta", "gamma alpha beta beta beta beta"],
            ["alpha beta gamma", "beta beta beta beta", "gamma alpha"],
            top_n=12,
        ),
    ],
    "two corpora in one run": [
        Call(_SPREAD[:2], _SPREAD),
        Call(_SPREAD[:2], [*_SPREAD, *_SPREAD[:2], "violin practice pieces morning scales"]),
        Call(_SPREAD[:2], _SPREAD),
    ],
    "a member subset smaller than the first": [
        Call(_SPREAD[:4], _SPREAD[:3]),
        Call(_SPREAD[:2], _SPREAD),
        Call(_SPREAD[1:3], _SPREAD[:3]),
    ],
    "an empty corpus": [
        Call(_SPREAD[:2], []),
        Call(_SPREAD[:2], _SPREAD),
        Call(_SPREAD[:2], []),
    ],
    "tied scores": [
        Call(["delta gamma beta alpha"], ["delta gamma beta alpha", "other words"], top_n=10),
        Call(["one two three four five six"], ["x y z"], top_n=20),
    ],
    "an empty cluster": [Call([], _SPREAD), Call(["tomato garden fence"], _SPREAD)],
    "a cluster of stopwords and short tokens": [
        Call(["the and for is it", "to be or"], _SPREAD),
        Call(["ab cd tomato garden"], _SPREAD),
    ],
    "the same list changed in place": [
        Call(
            _SPREAD[:2], _SPREAD, then_change_corpus_to=["violin practice pieces", "garden fence"]
        ),
        Call(_SPREAD[:2], _SPREAD),
    ],
}


def _scenario_ids() -> list[str]:
    return list(SCENARIOS)


def _members(call: Call) -> list[ThoughtRecord]:
    return [thought(text, f"t{position}") for position, text in enumerate(call.members)]


class TestIndexedKeyphrasesEqualTheBaseline:
    @pytest.mark.parametrize("name", _scenario_ids())
    def test_every_call_of_a_shared_index_equals_the_baseline(self, name: str) -> None:
        index = KeyphraseCorpusIndex()
        for call in SCENARIOS[name]:
            corpus = list(call.corpus)
            expected = baseline_top_keyphrases_tfidf(
                _members(call), corpus=corpus, top_n=call.top_n
            )

            indexed = top_keyphrases_tfidf(
                _members(call), corpus=corpus, top_n=call.top_n, corpus_index=index
            )

            assert indexed == expected
            if call.then_change_corpus_to is not None:
                # Same list object, new content: the index must count the new documents.
                corpus[:] = call.then_change_corpus_to
                changed = baseline_top_keyphrases_tfidf(
                    _members(call), corpus=corpus, top_n=call.top_n
                )
                assert changed != expected
                assert (
                    top_keyphrases_tfidf(
                        _members(call), corpus=corpus, top_n=call.top_n, corpus_index=index
                    )
                    == changed
                )

    @pytest.mark.parametrize("name", _scenario_ids())
    def test_without_an_index_the_function_returns_what_it_returned(self, name: str) -> None:
        for call in SCENARIOS[name]:
            assert top_keyphrases_tfidf(
                _members(call), corpus=call.corpus, top_n=call.top_n
            ) == baseline_top_keyphrases_tfidf(_members(call), corpus=call.corpus, top_n=call.top_n)

    @pytest.mark.parametrize("name", _scenario_ids())
    def test_the_keywords_of_a_shared_index_equal_the_baseline(self, name: str) -> None:
        index = KeyphraseCorpusIndex()
        for call in SCENARIOS[name]:
            expected = baseline_extract_simple_keywords(call.members, top_n=call.top_n)
            assert extract_simple_keywords(call.members, top_n=call.top_n) == expected
            assert (
                extract_simple_keywords(call.members, top_n=call.top_n, corpus_index=index)
                == expected
            )


class TestTheCasesCanTell:
    """The scenarios would catch a stale or merged index: the answers they compare differ."""

    def test_two_corpora_give_different_phrases_for_one_cluster(self) -> None:
        first, second, _ = SCENARIOS["two corpora in one run"]

        a = baseline_top_keyphrases_tfidf(_members(first), corpus=first.corpus, top_n=first.top_n)
        b = baseline_top_keyphrases_tfidf(
            _members(second), corpus=second.corpus, top_n=second.top_n
        )

        assert a != b

    def test_a_repeated_corpus_document_counts_every_time(self) -> None:
        once = baseline_top_keyphrases_tfidf(
            [thought("alpha beta gamma")], corpus=["alpha beta gamma", "zeta eta theta"]
        )
        thrice = baseline_top_keyphrases_tfidf(
            [thought("alpha beta gamma")],
            corpus=["alpha beta gamma"] * 3 + ["zeta eta theta"],
        )

        assert once != thrice

    def test_a_member_subset_changes_the_phrases(self) -> None:
        whole = baseline_top_keyphrases_tfidf(
            [thought(text) for text in _SPREAD[:2]], corpus=_SPREAD, top_n=20
        )
        subset = baseline_top_keyphrases_tfidf([thought(_SPREAD[0])], corpus=_SPREAD, top_n=20)

        assert whole != subset


class TestTheIndexItself:
    def test_the_tokens_of_a_text_are_those_of_its_stripped_form(self) -> None:
        index = KeyphraseCorpusIndex()

        assert index.tokens("[USER] User: tomato garden fence") == index.tokens(
            " tomato garden fence"
        )
        assert index.tokens("[USER] User: tomato garden fence") == (
            "tomato",
            "garden",
            "fence",
        )

    def test_the_document_frequency_counts_every_document_once_per_phrase(self) -> None:
        index = KeyphraseCorpusIndex()

        counts = index.document_frequency(
            ["alpha beta gamma alpha beta", "alpha beta", "alpha beta", "beta gamma"]
        )

        assert counts["alpha beta"] == 3
        assert counts["beta gamma"] == 2
        assert counts["alpha beta gamma"] == 1
        assert "gamma alpha" in counts
        assert counts["gamma alpha"] == 1
        assert "zeta eta" not in counts

    def test_a_corpus_is_identified_by_its_documents(self) -> None:
        index = KeyphraseCorpusIndex()
        corpus = ["alpha beta", "gamma delta"]
        first = dict(index.document_frequency(corpus))

        corpus[:] = ["alpha beta", "alpha beta"]
        second = dict(index.document_frequency(corpus))

        assert first == {"alpha beta": 1, "gamma delta": 1}
        assert second == {"alpha beta": 2}
        assert dict(index.document_frequency(["alpha beta", "gamma delta"])) == first
