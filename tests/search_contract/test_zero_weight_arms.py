"""A zero FTS or vector weight skips that arm; the query-less fallback weighs
recency like the main path.

A zero ``fts_weight`` or ``vector_weight`` skips its arm: the query (and, for the vector
arm, the embedding call) does not execute, the arm's hits do not enter the candidate
set, and ``backends_used`` does not list the arm. Redistributing only the *score*
contribution would leave all of that running. This suite pins that contract:

* a zero ``fts_weight`` means ``search_fts`` is never called and ``"fts5"``
  never appears in ``backends_used``;
* a zero ``vector_weight`` means the query is never embedded, an explicit
  ``query_vector`` is never read (not even for a degenerate or wrong-dimension
  check), ``search_similar`` is never called, and ``"vector"`` never appears;
* with neither arm left active (both weights zero, or one zero and the other
  unavailable), ``search_hybrid`` serves the same query-less window it serves
  for a store with no FTS and no embedding provider -- not the remaining
  arm's hits, and not an empty result;
* on that query-less window, the recency term is multiplied by the same
  redistributed recency weight the main (FTS/vector-active) path applies,
  before priority is added, on both recency axes — so a query-less row scores
  what a main-path candidate with no arm contribution and no graph boost would
  score.

A positive-weight control (``0.1``, not the default) accompanies every gate
test, so a gate mistakenly thresholded above zero (e.g. ``> 0.25``) is caught
rather than passing vacuously because the control also happened to clear it.
"""

from __future__ import annotations

import datetime
import hashlib
import math
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import CallbackProvider, SqliteEngravaCore
from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.exceptions import VectorDimensionMismatchError
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_EMBED_DIM = 16

# A fixed caller "now" for the transaction-time recency axis -- every
# assertion below is anchored to this instant, never the host clock.
_NOW = "2026-07-16T12:00:00+00:00"
_NOW_DT = datetime.datetime(2026, 7, 16, 12, 0, 0, tzinfo=datetime.UTC)


def _embed(text: str) -> list[float]:
    """Embed text as an L2-normalized bag-of-words hashing vector.

    Args:
        text: Input text to embed.

    Returns:
        An ``_EMBED_DIM``-length unit vector, or the zero vector when the text
        has no tokens.

    """
    vector = [0.0] * _EMBED_DIM
    for token in text.lower().split():
        digest = hashlib.sha1(token.encode("utf-8")).digest()  # noqa: S324
        vector[int.from_bytes(digest[:4], "big") % _EMBED_DIM] += 1.0
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def _thought(
    thought_id: str,
    *,
    essence: str = "shared vocabulary",
    content: str = "shared vocabulary",
    priority: Priority = Priority.P3,
    updated_cycle: int = 0,
    created_at: str | None = None,
    updated_at: str | None = None,
) -> ThoughtRecord:
    """Build a stored thought with caller-controlled recency and priority.

    Args:
        thought_id: Stable identifier used to assert retrieval.
        essence: Short text, indexed by FTS.
        content: Full text, indexed by FTS and (with ``auto_embed``) embedded.
        priority: Priority level driving the priority-boost score.
        updated_cycle: Cognitive-cycle recency reference.
        created_at: Optional explicit ISO-8601 creation timestamp.
        updated_at: Optional explicit ISO-8601 update timestamp (transaction
            recency reference). ``create_thought`` only auto-stamps this when
            it is ``None``, so passing it explicitly gives byte-exact control
            of the transaction-time axis.

    Returns:
        A fully populated :class:`ThoughtRecord` ready for ``create_thought``.

    """
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=essence,
        content=content,
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=ThoughtVisibility.SELECTIVE,
        created_at=created_at,
        updated_at=updated_at,
    )


@asynccontextmanager
async def _store_with_provider(
    *,
    embed_counter: list[int] | None = None,
) -> AsyncIterator[SqliteEngravaCore]:
    """Yield a store with a deterministic embedding provider.

    Args:
        embed_counter: Optional list appended to once per provider ``embed``
            call (including auto-embedding the query), so a test can assert
            no embedding ran.

    Yields:
        A :class:`SqliteEngravaCore` with ``auto_embed`` on.

    """
    counter = embed_counter if embed_counter is not None else []

    def _counting_embed(text: str) -> list[float]:
        counter.append(1)
        return _embed(text)

    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    provider = CallbackProvider(
        callback=_counting_embed,
        dimension=_EMBED_DIM,
        model_name="zero-weight-arms",
    )
    store = SqliteEngravaCore(conn, embedding_provider=provider, auto_embed=True)
    await store.ensure_schema()
    try:
        yield store
    finally:
        await conn.close()


@asynccontextmanager
async def _store_without_provider() -> AsyncIterator[SqliteEngravaCore]:
    """Yield a store with no embedding provider.

    Yields:
        A :class:`SqliteEngravaCore` that resolves no vector arm unless the
        call passes an explicit ``query_vector``.

    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    try:
        yield store
    finally:
        await conn.close()


def _cycle_decay(*, age: int, half_life: int) -> float:
    """Recompute the cognitive-cycle recency decay from first principles.

    Args:
        age: ``current_cycle - updated_cycle``.
        half_life: Cycles for the score to halve.

    Returns:
        The raw exponential decay score.

    """
    return math.exp(-math.log(2) * age / half_life)


def _transaction_decay(ts_iso: str, *, half_life_seconds: float) -> float:
    """Recompute the transaction-time recency decay from first principles.

    Args:
        ts_iso: UTC-aware ISO-8601 timestamp of the row.
        half_life_seconds: Wall-clock seconds for the score to halve.

    Returns:
        The raw exponential decay score, against the fixed :data:`_NOW_DT`.

    """
    ts = datetime.datetime.fromisoformat(ts_iso).astimezone(datetime.UTC)
    age = max((_NOW_DT - ts).total_seconds(), 0.0)
    return math.exp(-math.log(2) * age / half_life_seconds)


# ---------------------------------------------------------------------------
# A zero FTS weight skips the FTS arm
# ---------------------------------------------------------------------------


class TestFtsWeightGate:
    """A zero ``fts_weight`` means ``search_fts`` is never called."""

    async def test_zero_fts_weight_skips_the_arm(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """At ``fts_weight=0.0`` the FTS arm never runs; at ``0.1`` it does."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", content="a shared zzqx token"))

            fts_calls: list[int] = []
            original = store.search_fts

            async def _spy(
                query: str,
                top_k: int = 10,
                *,
                include_archived: bool = False,
                _filter_clause: tuple[str, list[object]] | None = None,
                _expiry_now: str | None = None,
            ) -> list[tuple[str, float]]:
                fts_calls.append(1)
                return await original(
                    query,
                    top_k,
                    include_archived=include_archived,
                    _filter_clause=_filter_clause,
                    _expiry_now=_expiry_now,
                )

            monkeypatch.setattr(store, "search_fts", _spy)

            result = await store.search_hybrid("zzqx", top_k=5, fts_weight=0.0)
            assert fts_calls == []
            assert "fts5" not in result.backends_used

            # Control: a small positive weight still runs the arm.
            result_control = await store.search_hybrid("zzqx", top_k=5, fts_weight=0.1)
            assert len(fts_calls) == 1
            assert "fts5" in result_control.backends_used


# ---------------------------------------------------------------------------
# A zero vector weight skips the vector arm
# ---------------------------------------------------------------------------


class TestVectorWeightGate:
    """A zero ``vector_weight`` means the vector arm never runs."""

    async def test_zero_vector_weight_skips_the_arm_no_explicit_vector(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """No query vector given: no embedding, no prefix-pair check, no ``search_similar``."""
        embed_calls: list[int] = []
        async with _store_with_provider(embed_counter=embed_calls) as store:
            await store.create_thought(_thought("t-1", content="a shared zzqx token"))

            sim_calls: list[int] = []
            original_sim = store.search_similar

            async def _spy_sim(
                query_vector: list[float],
                top_k: int = 10,
                threshold: float = 0.0,
                *,
                include_archived: bool = False,
                _filter_clause: tuple[str, list[object]] | None = None,
                _pool_before_collapse: int | None = None,
                _expiry_now: str | None = None,
            ) -> list[tuple[str, float]]:
                sim_calls.append(1)
                return await original_sim(
                    query_vector,
                    top_k,
                    threshold,
                    include_archived=include_archived,
                    _filter_clause=_filter_clause,
                    _pool_before_collapse=_pool_before_collapse,
                    _expiry_now=_expiry_now,
                )

            monkeypatch.setattr(store, "search_similar", _spy_sim)

            prefix_calls: list[int] = []
            original_prefix = store._ensure_query_prefix_pairs

            async def _spy_prefix() -> None:
                prefix_calls.append(1)
                await original_prefix()

            monkeypatch.setattr(store, "_ensure_query_prefix_pairs", _spy_prefix)

            # ``create_thought`` above already embedded the *document* once
            # (auto_embed); the baseline isolates the *query* embedding this
            # call under test would trigger.
            embeds_before_query = len(embed_calls)

            result = await store.search_hybrid("zzqx", top_k=5, vector_weight=0.0)
            assert len(embed_calls) == embeds_before_query
            assert sim_calls == []
            assert prefix_calls == []
            assert "vector" not in result.backends_used

            # Control: a small positive weight embeds the query and runs the arm.
            result_control = await store.search_hybrid("zzqx", top_k=5, vector_weight=0.1)
            assert len(embed_calls) == embeds_before_query + 1
            assert len(sim_calls) == 1
            assert "vector" in result_control.backends_used

    async def test_zero_vector_weight_skips_the_arm_explicit_vector(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit query vector given: still no ``search_similar`` call."""
        embed_calls: list[int] = []
        async with _store_with_provider(embed_counter=embed_calls) as store:
            await store.create_thought(_thought("t-1", content="a shared zzqx token"))

            sim_calls: list[int] = []
            original_sim = store.search_similar

            async def _spy_sim(
                query_vector: list[float],
                top_k: int = 10,
                threshold: float = 0.0,
                *,
                include_archived: bool = False,
                _filter_clause: tuple[str, list[object]] | None = None,
                _pool_before_collapse: int | None = None,
                _expiry_now: str | None = None,
            ) -> list[tuple[str, float]]:
                sim_calls.append(1)
                return await original_sim(
                    query_vector,
                    top_k,
                    threshold,
                    include_archived=include_archived,
                    _filter_clause=_filter_clause,
                    _pool_before_collapse=_pool_before_collapse,
                    _expiry_now=_expiry_now,
                )

            monkeypatch.setattr(store, "search_similar", _spy_sim)

            # ``create_thought`` above already embedded the *document* once
            # (auto_embed); an explicit query vector must add no more.
            embeds_before_query = len(embed_calls)

            explicit_vector = [0.1] * _EMBED_DIM
            result = await store.search_hybrid("zzqx", explicit_vector, top_k=5, vector_weight=0.0)
            assert sim_calls == []
            assert len(embed_calls) == embeds_before_query
            assert "vector" not in result.backends_used

            # Control: a small positive weight runs the arm with the explicit
            # vector (no embedding call needed -- the vector was supplied).
            result_control = await store.search_hybrid(
                "zzqx", explicit_vector, top_k=5, vector_weight=0.1
            )
            assert len(sim_calls) == 1
            assert len(embed_calls) == embeds_before_query
            assert "vector" in result_control.backends_used

    async def test_zero_vector_weight_with_no_keyword_match_returns_no_results(self) -> None:
        """Vector off and no FTS match: a caller expecting nothing gets nothing."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", content="unrelated banana content"))
            result = await store.search_hybrid("zzqx nonmatching query", top_k=5, vector_weight=0.0)
            assert result.results == []


class TestVectorZeroIgnoresExplicitVectorChecks:
    """At ``vector_weight=0.0`` an explicit vector is not even checked."""

    async def test_degenerate_vector_not_counted_when_weight_is_zero(self) -> None:
        """A degenerate (all-zero) vector leaves the degradation counter untouched."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", content="a shared zzqx token"))
            degenerate = [0.0] * _EMBED_DIM
            before = store.vector_arm_degradation_count

            result = await store.search_hybrid("zzqx", degenerate, top_k=5, vector_weight=0.0)
            assert store.vector_arm_degradation_count == before
            assert "vector" not in result.backends_used

            # Control: at a positive weight the same vector is counted.
            result_control = await store.search_hybrid(
                "zzqx", degenerate, top_k=5, vector_weight=0.1
            )
            assert store.vector_arm_degradation_count == before + 1
            assert "vector" in result_control.backends_used

    async def test_wrong_dimension_vector_does_not_raise_when_weight_is_zero(self) -> None:
        """A wrong-dimension vector does not raise when the vector weight is zero."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", content="a shared zzqx token"))
            wrong_dim = [0.1] * (_EMBED_DIM - 1)

            result = await store.search_hybrid("zzqx", wrong_dim, top_k=5, vector_weight=0.0)
            assert "vector" not in result.backends_used

            # Control: at a positive weight the mismatch raises, as it must.
            with pytest.raises(VectorDimensionMismatchError):
                await store.search_hybrid("zzqx", wrong_dim, top_k=5, vector_weight=0.1)


# ---------------------------------------------------------------------------
# Neither arm active: the query-less window serves the call
# ---------------------------------------------------------------------------


class TestBothZeroUseQuerylessWindow:
    """Both arm weights at zero reaches the same query-less window as the
    no-FTS/no-provider fallback -- not the main path with empty arms (which
    would return no rows), and not an empty result.
    """

    async def test_cycle_axis_pinned_window(self) -> None:
        """Three rows of distinct ``updated_cycle`` come back in recency order, pinned."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-oldest", updated_cycle=0))
            await store.create_thought(_thought("t-mid", updated_cycle=25))
            await store.create_thought(_thought("t-newest", updated_cycle=50))

            kwargs = {
                "top_k": 5,
                "fts_weight": 0.0,
                "vector_weight": 0.0,
                "recency_weight": 1.0,
                "priority_weight": 0.0,
                "graph_weight": 0.0,
                "current_cycle": 50,
                "recency_half_life": 50,
            }
            result = await store.search_hybrid("anything", **kwargs)  # type: ignore[arg-type]

            assert [tid for tid, _ in result.results] == ["t-newest", "t-mid", "t-oldest"]
            expected = [
                _cycle_decay(age=0, half_life=50),
                _cycle_decay(age=25, half_life=50),
                _cycle_decay(age=50, half_life=50),
            ]
            for (_, score), exp in zip(result.results, expected, strict=True):
                assert score == pytest.approx(exp, abs=1e-9)

            # Second check: an empty query reaches the exact same window --
            # neither arm weight depends on the query text.
            empty_query_result = await store.search_hybrid("", **kwargs)  # type: ignore[arg-type]
            assert empty_query_result.results == result.results

    async def test_transaction_axis_pinned_window(self) -> None:
        """Three rows of distinct ``updated_at`` come back in recency order, pinned."""
        async with _store_with_provider() as store:
            newest = _NOW_DT.isoformat()
            mid = (_NOW_DT - datetime.timedelta(seconds=50)).isoformat()
            oldest = (_NOW_DT - datetime.timedelta(seconds=100)).isoformat()
            await store.create_thought(_thought("t-oldest", updated_at=oldest))
            await store.create_thought(_thought("t-mid", updated_at=mid))
            await store.create_thought(_thought("t-newest", updated_at=newest))

            kwargs = {
                "top_k": 5,
                "fts_weight": 0.0,
                "vector_weight": 0.0,
                "recency_weight": 1.0,
                "priority_weight": 0.0,
                "graph_weight": 0.0,
                "recency_now": _NOW,
                "recency_now_half_life": 100,
            }
            result = await store.search_hybrid("anything", **kwargs)  # type: ignore[arg-type]

            assert [tid for tid, _ in result.results] == ["t-newest", "t-mid", "t-oldest"]
            expected = [
                _transaction_decay(newest, half_life_seconds=100),
                _transaction_decay(mid, half_life_seconds=100),
                _transaction_decay(oldest, half_life_seconds=100),
            ]
            for (_, score), exp in zip(result.results, expected, strict=True):
                assert score == pytest.approx(exp, abs=1e-9)

            # Second check: an empty query reaches the exact same window.
            empty_query_result = await store.search_hybrid("", **kwargs)  # type: ignore[arg-type]
            assert empty_query_result.results == result.results


class TestOneZeroArmOtherUnavailable:
    """One arm weight at zero, the other arm unavailable: still the query-less window."""

    async def test_zero_keyword_weight_with_no_vector_arm_available(self) -> None:
        """No provider, no explicit vector, ``fts_weight=0.0``: the query-less window serves."""
        async with _store_without_provider() as store:
            # Only the newest row mentions "coffee" -- if the keyword weight's
            # zero were ignored and FTS ran anyway, the result would be just
            # this one row (a BM25 hit), not the full recency-ordered window.
            await store.create_thought(
                _thought("t-oldest", content="unrelated content alpha", updated_cycle=0)
            )
            await store.create_thought(
                _thought("t-mid", content="unrelated content beta", updated_cycle=25)
            )
            await store.create_thought(
                _thought("t-newest", content="coffee today", updated_cycle=50)
            )

            result = await store.search_hybrid(
                "coffee",
                top_k=5,
                fts_weight=0.0,
                recency_weight=1.0,
                priority_weight=0.0,
                graph_weight=0.0,
                current_cycle=50,
                recency_half_life=50,
            )

            assert [tid for tid, _ in result.results] == ["t-newest", "t-mid", "t-oldest"]
            assert "fts5" not in result.backends_used
            assert "vector" not in result.backends_used


# ---------------------------------------------------------------------------
# The query-less window weighs recency like the main path
# ---------------------------------------------------------------------------


class TestQuerylessWindowWeighsRecencyLikeMainPath:
    """The fallback's recency term is multiplied by ``eff_rec_w`` before priority."""

    async def test_pinned_score_matches_main_path_formula(self) -> None:
        """Both arms out, recency and (default) priority active."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", priority=Priority.P2, updated_cycle=50))

            result = await store.search_hybrid(
                "anything",
                top_k=5,
                fts_weight=0.0,
                vector_weight=0.0,
                recency_weight=1.0,
                current_cycle=100,
                recency_half_life=50,
            )
            assert len(result.results) == 1
            _, score = result.results[0]

            # recency_weight=1.0, default priority_weight=0.05 (not overridden),
            # P2 priority boost 0.6: active_weight = 1.05.
            decay = _cycle_decay(age=50, half_life=50)
            expected = decay * (1.0 / 1.05) + 0.6 * (0.05 / 1.05)
            assert score == pytest.approx(expected, abs=1e-9)
            # The score is not the value without redistribution: the raw decay plus
            # the weighted priority, with no redistribution on the decay term.
            old_defective_value = decay + 0.6 * (0.05 / 1.05)
            assert score != pytest.approx(old_defective_value, abs=1e-6)

    async def test_pinned_score_transaction_axis(self) -> None:
        """Same formula, transaction-time axis."""
        async with _store_with_provider() as store:
            updated_at = (_NOW_DT - datetime.timedelta(seconds=50)).isoformat()
            await store.create_thought(_thought("t-1", priority=Priority.P2, updated_at=updated_at))

            result = await store.search_hybrid(
                "anything",
                top_k=5,
                fts_weight=0.0,
                vector_weight=0.0,
                recency_weight=1.0,
                recency_now=_NOW,
                recency_now_half_life=50,
            )
            assert len(result.results) == 1
            _, score = result.results[0]

            decay = _transaction_decay(updated_at, half_life_seconds=50)
            expected = decay * (1.0 / 1.05) + 0.6 * (0.05 / 1.05)
            assert score == pytest.approx(expected, abs=1e-9)

    async def test_recency_alone_is_unscaled_raw_decay(self) -> None:
        """Recency the only active signal: ``eff_rec_w`` is ``1.0``, score is the raw decay."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", updated_cycle=50))

            result = await store.search_hybrid(
                "anything",
                top_k=5,
                fts_weight=0.0,
                vector_weight=0.0,
                recency_weight=1.0,
                priority_weight=0.0,
                graph_weight=0.0,
                current_cycle=100,
                recency_half_life=50,
            )
            assert len(result.results) == 1
            _, score = result.results[0]
            expected = _cycle_decay(age=50, half_life=50)
            assert score == pytest.approx(expected, abs=1e-9)

    async def test_positive_graph_weight_stays_in_the_denominator(self) -> None:
        """A positive graph weight widens the redistribution denominator though graph never runs."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", priority=Priority.P2, updated_cycle=50))

            result = await store.search_hybrid(
                "anything",
                top_k=5,
                fts_weight=0.0,
                vector_weight=0.0,
                recency_weight=1.0,
                priority_weight=0.05,
                graph_weight=0.2,
                current_cycle=100,
                recency_half_life=50,
            )
            assert len(result.results) == 1
            assert "graph" not in result.backends_used
            _, score = result.results[0]

            # active_weight = 1.0 (recency) + 0.05 (priority) + 0.2 (graph) = 1.25.
            decay = _cycle_decay(age=50, half_life=50)
            expected = decay * (1.0 / 1.25) + 0.6 * (0.05 / 1.25)
            assert score == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# Default weights are unaffected
# ---------------------------------------------------------------------------


class TestDefaultWeightsRunBothArms:
    """With no weight overrides, both arms run."""

    async def test_default_weights_run_both_arms(self) -> None:
        """A default-weight call still activates FTS, vector, recency and priority."""
        async with _store_with_provider() as store:
            await store.create_thought(_thought("t-1", content="a shared zzqx token"))
            result = await store.search_hybrid("zzqx", top_k=5, current_cycle=1)
            assert {"fts5", "vector", "recency", "priority"} <= result.backends_used
