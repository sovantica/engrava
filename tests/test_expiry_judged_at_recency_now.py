"""A search given ``recency_now`` judges every expiry filter at that instant.

``recency_now`` lets a caller rank by transaction time against an instant it chooses. The
same search must also decide which thoughts have expired at that instant, so a replay or an
audit at a past ``recency_now`` shows a thought that was live then and hides one that had
already expired. Without ``recency_now`` the filters read the host clock once per call.

Three thoughts carry the scenario: ``gone`` expired an hour before the host's now, ``later``
expires an hour after it, and ``forever`` has no expiry. At two hours back all three are live;
at two hours ahead only ``forever`` is. Expiry dates in the past are written directly, since
the public calls refuse them.
"""

from __future__ import annotations

import contextlib
import datetime
import re
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    open_read_only,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from engrava.domain.models.search import HybridSearchResult

_REAL_DATETIME = datetime.datetime
_HOUR = datetime.timedelta(hours=1)
_HOST_NOW = _REAL_DATETIME.now(datetime.UTC).replace(microsecond=0)
_TWO_HOURS_BACK = (_HOST_NOW - 2 * _HOUR).isoformat()
_TWO_HOURS_AHEAD = (_HOST_NOW + 2 * _HOUR).isoformat()
_VECTOR = [1.0, 0.0]


def _record(thought_id: str, text: str = "zebra", **fields: object) -> ThoughtRecord:
    values: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": text,
        "content": text,
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "created_cycle": 1,
        "updated_cycle": 1,
        "source": "test",
    }
    values.update(fields)
    return ThoughtRecord(**values)  # type: ignore[arg-type]


async def _set_expiry(store: SqliteEngravaCore, thought_id: str, instant: str | None) -> None:
    """Write ``expires_at`` directly: the public calls refuse a date in the past."""
    await store._db.execute(
        "UPDATE thought SET expires_at = ? WHERE thought_id = ?", (instant, thought_id)
    )
    await store._db.commit()


async def _three(
    store: SqliteEngravaCore, *, prefix: str = "", text: str = "zebra", vector: bool = False
) -> dict[str, str]:
    """``gone`` (expired an hour ago), ``later`` (expires in an hour) and ``forever``."""
    names = {name: f"{prefix}{name}" for name in ("gone", "later", "forever")}
    for thought_id in names.values():
        await store.create_thought(_record(thought_id, text))
        if vector:
            await store.store_embedding(thought_id, _VECTOR, model_name="test")
    await _set_expiry(store, names["gone"], (_HOST_NOW - _HOUR).isoformat())
    await _set_expiry(store, names["later"], (_HOST_NOW + _HOUR).isoformat())
    return names


@contextlib.asynccontextmanager
async def _open(
    path: Path | str = ":memory:", **store_kwargs: object
) -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn, **store_kwargs)  # type: ignore[arg-type]
    await store.ensure_schema()
    try:
        yield store
    finally:
        await conn.close()


def _ids(result: HybridSearchResult) -> set[str]:
    return {thought_id for thought_id, _ in result.results}


async def _membership(
    call: Callable[[str | None], Awaitable[HybridSearchResult]], names: dict[str, str]
) -> None:
    """The three instants: back (all live), ahead (``forever`` only), none (host clock)."""
    everything = set(names.values())
    assert _ids(await call(_TWO_HOURS_BACK)) & everything == everything
    assert _ids(await call(_TWO_HOURS_AHEAD)) & everything == {names["forever"]}
    assert _ids(await call(None)) & everything == {names["later"], names["forever"]}


# ---------------------------------------------------------------------------
# The membership at each instant, on every path that filters expiry
# ---------------------------------------------------------------------------


class TestEveryPathJudgesExpiryAtRecencyNow:
    """Each filter of the call (FTS, vector, query-less fallback, graph expansion)."""

    async def test_the_fts_arm(self) -> None:
        async with _open() as store:
            names = await _three(store)

            async def call(recency_now: str | None) -> HybridSearchResult:
                return await store.search_hybrid("zebra", recency_now=recency_now)

            await _membership(call, names)

    async def test_the_numpy_vector_arm(self) -> None:
        async with _open() as store:
            names = await _three(store, vector=True)

            async def call(recency_now: str | None) -> HybridSearchResult:
                return await store.search_hybrid("", _VECTOR, recency_now=recency_now)

            await _membership(call, names)

    async def test_the_vec0_vector_arm(self, tmp_path: Path) -> None:
        pytest.importorskip("sqlite_vec")
        from tests._vector_index_support import AXIS_X, MODEL, open_core, thought

        store = await open_core(tmp_path / "vec0.db")
        try:
            names = {name: name for name in ("gone", "later", "forever")}
            for thought_id in names:
                await store.create_thought(thought(thought_id))
                await store.store_embedding(thought_id, AXIS_X, model_name=MODEL)
            await _set_expiry(store, "gone", (_HOST_NOW - _HOUR).isoformat())
            await _set_expiry(store, "later", (_HOST_NOW + _HOUR).isoformat())
            assert store._vector_backend is not None

            async def call(recency_now: str | None) -> HybridSearchResult:
                return await store.search_hybrid("", AXIS_X, recency_now=recency_now)

            await _membership(call, names)
        finally:
            await store.close()

    async def test_the_query_less_fallback(self) -> None:
        async with _open() as store:
            names = await _three(store)

            async def call(recency_now: str | None) -> HybridSearchResult:
                return await store.search_hybrid("", recency_now=recency_now)

            await _membership(call, names)

    async def test_graph_expansion_re_injecting_an_observation_through_a_reflection(self) -> None:
        async with _open() as store:
            await store.create_thought(
                _record("summary", "zebra", thought_type=ThoughtType.REFLECTION)
            )
            names = await _three(store, text="source unrelated")
            for source in names.values():
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"summary>{source}",
                        from_thought_id="summary",
                        to_thought_id=source,
                        edge_type=EdgeType.CONSOLIDATED_FROM,
                        weight=0.9,
                        created_cycle=1,
                        source=KnowledgeSource.DREAMING,
                    )
                )

            async def call(recency_now: str | None) -> HybridSearchResult:
                result = await store.search_hybrid("zebra", recency_now=recency_now)
                assert "graph_expansion" in result.backends_used
                return result

            await _membership(call, names)


# ---------------------------------------------------------------------------
# Recall, the read-only view, direct arms, and edge validity
# ---------------------------------------------------------------------------


class TestTheOtherEntryPoints:
    async def test_recall_judges_expiry_at_recency_now(self) -> None:
        async with _open() as store:
            names = await _three(store)

            async def call(recency_now: str | None) -> HybridSearchResult:
                return await store.recall("zebra", recency_now=recency_now)

            await _membership(call, names)

    async def test_a_read_only_view_judges_expiry_at_recency_now(self, tmp_path: Path) -> None:
        path = tmp_path / "view.db"
        async with _open(path) as store:
            names = await _three(store)
        async with open_read_only(path) as view:

            async def search(recency_now: str | None) -> HybridSearchResult:
                return await view.search_hybrid("zebra", recency_now=recency_now)

            async def recall(recency_now: str | None) -> HybridSearchResult:
                return await view.recall("zebra", recency_now=recency_now)

            await _membership(search, names)
            await _membership(recall, names)

    async def test_the_direct_arms_keep_the_host_clock(self) -> None:
        async with _open() as store:
            names = await _three(store, vector=True)
            fts = {thought_id for thought_id, _ in await store.search_fts("zebra")}
            vector = {thought_id for thought_id, _ in await store.search_similar(_VECTOR)}
        for found in (fts, vector):
            assert names["gone"] not in found
            assert {names["later"], names["forever"]} <= found

    async def test_an_edge_ending_in_an_hour_still_counts_at_a_later_recency_now(self) -> None:
        """Edge validity is the valid-time axis: the host clock, not ``recency_now``."""
        async with _open() as store:
            await store.create_thought(_record("x", "zebra x"))
            await store.create_thought(_record("y", "zebra y"))
            for edge_id, valid_until in (("ends-later", _HOST_NOW + _HOUR),):
                await store.create_edge(
                    EdgeRecord(
                        edge_id=edge_id,
                        from_thought_id="x",
                        to_thought_id="y",
                        edge_type=EdgeType.ASSOCIATED,
                        weight=0.9,
                        created_cycle=1,
                        source=KnowledgeSource.DREAMING,
                        valid_until=valid_until.isoformat(),
                    )
                )
            ahead = await store.search_hybrid(
                "zebra", graph_weight=1.0, recency_now=_TWO_HOURS_AHEAD
            )
            assert "graph" in ahead.backends_used
            await store._db.execute(
                "UPDATE edge SET valid_until = ?", ((_HOST_NOW - _HOUR).isoformat(),)
            )
            await store._db.commit()
            back = await store.search_hybrid("zebra", graph_weight=1.0, recency_now=_TWO_HOURS_BACK)
            assert (
                "graph" not in back.backends_used
            )  # ended on the host clock, valid at the instant


# ---------------------------------------------------------------------------
# One instant per call, fixed before the provider await
# ---------------------------------------------------------------------------


class _AdvancingClock(_REAL_DATETIME):
    """A ``datetime`` whose every read is a second after the previous one."""

    base = _HOST_NOW
    offset = datetime.timedelta(0)
    reads: list[datetime.datetime] = []  # noqa: RUF012

    @classmethod
    def start(cls) -> None:
        cls.offset = datetime.timedelta(0)
        cls.reads = []

    @classmethod
    def advance(cls, seconds: float) -> None:
        cls.offset += datetime.timedelta(seconds=seconds)

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> _REAL_DATETIME:
        instant = _REAL_DATETIME.fromtimestamp(
            (cls.base + cls.offset).timestamp(), tz or datetime.UTC
        )
        cls.reads.append(instant)
        cls.offset += datetime.timedelta(seconds=1)
        return instant


class _FixedClock(_REAL_DATETIME):
    """A ``datetime`` that answers one instant."""

    instant = _HOST_NOW

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> _REAL_DATETIME:
        return _REAL_DATETIME.fromtimestamp(cls.instant.timestamp(), tz or datetime.UTC)


_EXPIRES_AT = re.compile(r"expires_at > '([^']+)'")


async def _traced(store: SqliteEngravaCore, call: Awaitable[object]) -> list[str]:
    """Every instant a statement of *call* compared ``expires_at`` with, in order."""
    statements: list[str] = []
    await store._db.set_trace_callback(statements.append)
    try:
        await call
    finally:
        await store._db.set_trace_callback(None)
    return [found for statement in statements for found in _EXPIRES_AT.findall(statement)]


class _SlowProvider:
    """An embedding provider whose query embedding takes ten seconds of the clock."""

    dimension = 2
    model_name = "test"

    async def embed(self, text: str) -> list[float]:
        del text
        _AdvancingClock.advance(10)
        return list(_VECTOR)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


class TestOneInstantPerCall:
    async def test_every_filter_of_a_fused_call_binds_one_instant(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FTS arm, vector arm and graph expansion together, on an advancing clock."""
        async with _open() as store:
            await store.create_thought(
                _record("summary", "zebra", thought_type=ThoughtType.REFLECTION)
            )
            await store.store_embedding("summary", _VECTOR, model_name="test")
            names = await _three(store, text="source unrelated")
            for source in names.values():
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"summary>{source}",
                        from_thought_id="summary",
                        to_thought_id=source,
                        edge_type=EdgeType.CONSOLIDATED_FROM,
                        weight=0.9,
                        created_cycle=1,
                        source=KnowledgeSource.DREAMING,
                    )
                )
            monkeypatch.setattr(datetime, "datetime", _AdvancingClock)
            _AdvancingClock.start()
            instants = await _traced(store, store.search_hybrid("zebra", _VECTOR))
        assert len(instants) >= 3  # the FTS arm, the vector arm and the expansion
        assert len(set(instants)) == 1, instants

    async def test_the_query_less_fallback_binds_the_instant_the_call_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with _open() as store:
            await _three(store)
            monkeypatch.setattr(datetime, "datetime", _AdvancingClock)
            _AdvancingClock.start()
            instants = await _traced(store, store.search_hybrid(""))
        assert instants
        assert set(instants) == {_AdvancingClock.reads[0].isoformat()}

    async def test_the_instant_is_fixed_before_the_provider_await(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A vector-only thought expiring five seconds after the call began is returned."""
        async with _open(embedding_provider=_SlowProvider()) as store:
            await store.create_thought(_record("lexical", "zebra"))
            await store.create_thought(_record("semantic", "quartz"))
            await store.store_embedding("semantic", _VECTOR, model_name="test")
            await _set_expiry(
                store, "semantic", (_HOST_NOW + datetime.timedelta(seconds=5)).isoformat()
            )
            monkeypatch.setattr(datetime, "datetime", _AdvancingClock)
            _AdvancingClock.start()
            holder: list[HybridSearchResult] = []

            async def run() -> None:
                holder.append(await store.search_hybrid("zebra"))

            instants = await _traced(store, run())
        assert "semantic" in _ids(holder[0])
        assert instants
        assert set(instants) == {_AdvancingClock.reads[0].isoformat()}


# ---------------------------------------------------------------------------
# The instant is canonical and the boundary is exact
# ---------------------------------------------------------------------------

_INSTANT = (_HOST_NOW - 3 * _HOUR).replace(microsecond=250000)
_MICRO = datetime.timedelta(microseconds=1)
_FORMS = {
    "utc": _INSTANT.isoformat(),
    "zulu": _INSTANT.isoformat().replace("+00:00", "Z"),
    "offset": _INSTANT.astimezone(datetime.timezone(datetime.timedelta(hours=2))).isoformat(),
    "naive": _INSTANT.replace(tzinfo=None).isoformat(),
}


async def _boundary(store: SqliteEngravaCore, *, vector: bool) -> None:
    for thought_id in ("at", "after", "before"):
        await store.create_thought(_record(thought_id))
        if vector:
            await store.store_embedding(thought_id, _VECTOR, model_name="test")
    await _set_expiry(store, "at", _INSTANT.isoformat())
    await _set_expiry(store, "after", (_INSTANT + _MICRO).isoformat())
    await _set_expiry(store, "before", (_INSTANT - _MICRO).isoformat())


class TestTheInstantIsCanonical:
    @pytest.mark.parametrize("form", sorted(_FORMS))
    @pytest.mark.parametrize("vector", [False, True], ids=["fts", "vector"])
    async def test_every_spelling_of_one_instant_gives_the_same_boundary(
        self, form: str, vector: bool
    ) -> None:
        """Expiring at the instant is excluded, a microsecond after is live, before is not."""
        async with _open() as store:
            await _boundary(store, vector=vector)
            query = ("", _VECTOR) if vector else ("zebra",)
            result = await store.search_hybrid(*query, recency_now=_FORMS[form])
        assert _ids(result) == {"after"}


# ---------------------------------------------------------------------------
# The instant does not depend on recency scoring
# ---------------------------------------------------------------------------


class TestExpiryDoesNotDependOnRecencyScoring:
    @pytest.mark.parametrize("query", ["zebra", ""], ids=["fused", "fallback"])
    @pytest.mark.parametrize("how", ["call-weight-zero", "config-weight-zero"])
    async def test_membership_holds_and_the_recency_term_stays_inert(
        self, monkeypatch: pytest.MonkeyPatch, query: str, how: str
    ) -> None:
        config = SearchConfig(default_recency_weight=0.0) if how == "config-weight-zero" else None
        weights: dict[str, object] = {"recency_weight": 0.0} if how == "call-weight-zero" else {}
        async with _open(search_config=config) as store:
            names = await _three(store)
            everything = set(names.values())

            back = await store.search_hybrid(query, recency_now=_TWO_HOURS_BACK, **weights)  # type: ignore[arg-type]
            assert _ids(back) & everything == everything
            ahead = await store.search_hybrid(query, recency_now=_TWO_HOURS_AHEAD, **weights)  # type: ignore[arg-type]
            assert _ids(ahead) & everything == {names["forever"]}

            # The control: no recency_now, the host clock patched to the same instants,
            # so both calls rank the same eligible set.
            for instant, actual in ((_TWO_HOURS_BACK, back), (_TWO_HOURS_AHEAD, ahead)):
                with monkeypatch.context() as patch:
                    _FixedClock.instant = _REAL_DATETIME.fromisoformat(instant)
                    patch.setattr(datetime, "datetime", _FixedClock)
                    control = await store.search_hybrid(query, **weights)  # type: ignore[arg-type]
                assert actual == control
