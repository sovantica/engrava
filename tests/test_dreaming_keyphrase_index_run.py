"""A dreaming run tokenises each text once and forgets what it learned when it ends.

The run builds one corpus index and shares it across its clusters and across both
corpora it scores against (the pre-pass corpus of cluster members and the candidate
corpus). These tests drive a whole run over 24 clusters and compare it with the same
run through the keyphrase functions as they were before the index: every stored
reflection is the same, ``_tokenize`` runs once per distinct stripped text, the index
is dropped with the run, and a corpus list a caller reuses is never remembered.
"""

from __future__ import annotations

import gc
import json
import weakref
from collections import Counter
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions import dreaming_keyphrases as keyphrase_module
from engrava.extensions import dreaming_reflection_content as content_module
from engrava.extensions.dreaming import DreamingExtension
from tests._keyphrase_baseline import (
    baseline_extract_simple_keywords,
    baseline_top_keyphrases_tfidf,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

_TOPICS = 24
_PER_TOPIC = 4
_NOUNS = [f"noun{topic:02d}" for topic in range(_TOPICS)]
_VERBS = [f"verb{topic:02d}" for topic in range(_TOPICS)]


def _contents() -> dict[str, str]:
    """Every thought's content: 24 topics of 4, some texts shared, some differing only by marker."""
    contents: dict[str, str] = {}
    for topic in range(_TOPICS):
        for member in range(_PER_TOPIC):
            contents[f"t{topic:02d}-{member}"] = (
                f"[USER] User: I {_VERBS[topic]} the {_NOUNS[topic]} number {member} "
                "near the shared common landmark"
            )
    # Two members of one cluster say the same thing.
    contents["t03-1"] = contents["t03-0"]
    # Two members of different clusters differ only by the role marker the run strips.
    core = f"I {_VERBS[7]} the {_NOUNS[7]} number 0 near the shared common landmark"
    contents["t07-0"] = f"[USER] User: {core}"
    contents["t08-0"] = f" {core}"
    # Candidates no cluster holds (they have no vector): the candidate corpus is larger than
    # the cluster members' corpus, and says things about the topics the members say.
    for stray in range(8):
        contents[f"s{stray}"] = (
            f"[USER] User: I {_VERBS[stray]} the {_NOUNS[stray]} number 9 near the shared common "
            f"landmark again stray{stray}"
        )
    return contents


def _vector(topic: int, member: int) -> list[float]:
    vector = [0.0] * _TOPICS
    vector[topic] = 1.0
    vector[(topic + 1) % _TOPICS] = 0.02 * member
    return vector


async def _seed(store: SqliteEngravaCore) -> dict[str, str]:
    contents = _contents()
    for thought_id, content in contents.items():
        stray = thought_id.startswith("s")
        topic, member = (0, 0) if stray else (int(thought_id[1:3]), int(thought_id[4:]))
        await store.create_thought(
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.OBSERVATION,
                essence=content[:40],
                content=content,
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                created_at=f"2029-12-{1 + topic:02d}T08:00:00+00:00",
                source="test",
            )
        )
        if not stray:
            await store.store_embedding(thought_id, _vector(topic, member), model_name="test")
    return contents


def _extension() -> DreamingExtension:
    """Cluster only: nothing is promoted, no edge is created, the quality gates are off."""
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=1.0,
            gates=DreamingGates(
                min_age_cycles=0,
                allow_zero_confirmation=True,
                min_cluster_size=3,
                cluster_algorithm="agglomerative",
                cluster_similarity_threshold=0.5,
                clustering_min_new_candidates=0,
                cluster_quality_gating_enabled=False,
            ),
            edges=EdgeCreationConfig(enabled=False),
        )
    )


async def _new_store() -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(db=db)
    await store.ensure_schema()
    return db, store


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    db, s = await _new_store()
    try:
        yield s
    finally:
        await db.close()


@pytest.fixture
async def other_store() -> AsyncIterator[SqliteEngravaCore]:
    db, s = await _new_store()
    try:
        yield s
    finally:
        await db.close()


async def _stored_reflections(store: SqliteEngravaCore) -> dict[tuple[str, ...], object]:
    """The stored reflections by member ids, without ids and the wall-clock stamp."""
    found: dict[tuple[str, ...], object] = {}
    for reflection in await store.list_thoughts(thought_type="REFLECTION", limit=100):
        content = json.loads(reflection.content)
        content.pop("created_at")
        found[tuple(content["member_ids"])] = {
            "essence": reflection.essence,
            "source": reflection.source,
            "content": content,
        }
    return found


def _use_the_functions_as_they_were(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route the run through the reference copies; they ignore an index they are given."""

    def keyphrases(
        cluster: list[ThoughtRecord], *, corpus: list[str], top_n: int = 3, **_: object
    ) -> list[dict[str, float | str]]:
        return baseline_top_keyphrases_tfidf(cluster, corpus=corpus, top_n=top_n)

    def keywords(texts: list[str], *, top_n: int = 10, **_: object) -> list[str]:
        return baseline_extract_simple_keywords(texts, top_n=top_n)

    monkeypatch.setattr(keyphrase_module, "top_keyphrases_tfidf", keyphrases)
    monkeypatch.setattr(content_module, "top_keyphrases_tfidf", keyphrases)
    monkeypatch.setattr(content_module, "extract_simple_keywords", keywords)


class TestAWholeRunIsWhatItWas:
    async def test_every_stored_reflection_equals_the_one_made_without_the_index(
        self,
        store: SqliteEngravaCore,
        other_store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        await _seed(store)
        await _seed(other_store)
        result = await _extension().run_consolidation(store, current_cycle=10)
        with monkeypatch.context() as patched:
            _use_the_functions_as_they_were(patched)
            expected_result = await _extension().run_consolidation(other_store, current_cycle=10)

        indexed = await _stored_reflections(store)
        baseline = await _stored_reflections(other_store)

        assert len(baseline) >= 20
        assert indexed == baseline
        assert result.reflections_created == expected_result.reflections_created == len(baseline)
        phrases = [entry["content"]["top_keyphrases"] for entry in baseline.values()]  # type: ignore[index]
        assert all(phrases), "every reflection must carry keyphrases for the comparison to bind"


class TestEachTextIsTokenisedOnce:
    async def test_tokenize_runs_once_per_distinct_stripped_text(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        contents = await _seed(store)
        tokenized: list[str] = []
        real: Callable[[str], list[str]] = keyphrase_module._tokenize

        def spy(text: str) -> list[str]:
            tokenized.append(text)
            return real(text)

        monkeypatch.setattr(keyphrase_module, "_tokenize", spy)

        result = await _extension().run_consolidation(store, current_cycle=10)

        distinct = {keyphrase_module._strip_role_markers(text) for text in contents.values()}
        assert result.reflections_created >= 20
        assert len(distinct) < len(contents), "the data must hold texts that strip to one"
        assert Counter(tokenized) == Counter(distinct)

    async def test_the_baseline_tokenised_each_text_many_times(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Control: the count above can tell the index from its absence."""
        await _seed(store)
        tokenized: list[str] = []
        real: Callable[[str], list[str]] = keyphrase_module._tokenize

        def spy(text: str) -> list[str]:
            tokenized.append(text)
            return real(text)

        monkeypatch.setattr(keyphrase_module, "_tokenize", spy)
        _use_the_functions_as_they_were(monkeypatch)

        await _extension().run_consolidation(store, current_cycle=10)

        assert len(tokenized) > 10 * len(set(tokenized))


class TestTheIndexLivesOneRun:
    async def test_one_index_serves_the_whole_run_and_is_gone_after_it(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _seed(store)
        real = keyphrase_module.top_keyphrases_tfidf
        seen: list[weakref.ref[object]] = []
        ids: set[int] = set()

        def spy(cluster: list[ThoughtRecord], **kwargs: object) -> list[dict[str, float | str]]:
            index = kwargs.get("corpus_index")
            if index is not None:
                seen.append(weakref.ref(index))
                ids.add(id(index))
            return real(cluster, **kwargs)  # type: ignore[arg-type]

        # The pre-pass and the content builder each score every cluster, against
        # different corpora; both must be handed the run's one index.
        monkeypatch.setattr(keyphrase_module, "top_keyphrases_tfidf", spy)
        monkeypatch.setattr(content_module, "top_keyphrases_tfidf", spy)
        extension = _extension()

        await extension.run_consolidation(store, current_cycle=10)
        gc.collect()

        assert len(seen) >= 40, "the run must pass its index to every keyphrase scoring"
        assert len(ids) == 1
        assert [ref() for ref in seen] == [None] * len(seen)
        assert not any(
            isinstance(value, keyphrase_module.KeyphraseCorpusIndex)
            for value in vars(extension).values()
        )


def _members_of_one_cluster() -> dict[str, str]:
    return {
        "A": "[USER] I practised violin pieces in the morning",
        "B": "[USER] I played violin scales after breakfast yesterday",
        "C": "[USER] I recorded violin etudes for my teacher",
    }


async def _cluster_store(store: SqliteEngravaCore) -> list[ThoughtRecord]:
    members = []
    for position, (thought_id, content) in enumerate(_members_of_one_cluster().items()):
        record = await store.create_thought(
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.OBSERVATION,
                essence=content[:40],
                content=content,
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
        )
        members.append(record)
        await store.store_embedding(thought_id, [1.0, 0.01 * position, 0.0], model_name="test")
    return members


class TestAReusedCorpusListIsNeverRemembered:
    async def test_a_second_run_with_the_same_list_changed_gives_the_fresh_result(
        self, store: SqliteEngravaCore, other_store: SqliteEngravaCore
    ) -> None:
        members = await _cluster_store(store)
        other_members = await _cluster_store(other_store)
        corpus = [
            *_members_of_one_cluster().values(),
            "violin practice every morning",
            "garden tomato seedlings planted",
        ]
        first_corpus = list(corpus)
        cluster = frozenset(_members_of_one_cluster())
        extension = _extension()
        top_n = extension._config.top_keyphrases_count

        await extension._create_reflections(store, [cluster], 1, candidate_corpus=corpus)
        corpus[:] = [
            "violin morning practice breakfast",
            "garden tomato seedlings planted",
            "violin scales after breakfast yesterday",
            "violin pieces in the morning",
            "train tickets coast",
        ]
        await extension._create_reflections(other_store, [cluster], 1, candidate_corpus=corpus)

        [(_, first)] = (await _stored_reflections(store)).items()
        [(_, second)] = (await _stored_reflections(other_store)).items()
        stale = baseline_top_keyphrases_tfidf(members, corpus=first_corpus, top_n=top_n)
        fresh = baseline_top_keyphrases_tfidf(other_members, corpus=corpus, top_n=top_n)
        assert fresh != stale
        assert first["content"]["top_keyphrases"] == stale  # type: ignore[index]
        assert second["content"]["top_keyphrases"] == fresh  # type: ignore[index]
