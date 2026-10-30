"""The read-only view rejects every store write, not only the protocol's.

``SqliteEngravaCore`` offers eight public methods that neither
``EngravaReadProtocol`` nor ``EngravaCoreProtocol`` declares.  Seven are writes
(``invalidate_thought``, ``invalidate_edge``, ``run_hygiene``,
``backfill_embeddings``, ``consolidate``, ``retire_orphan_reflections``,
``flush_access_buffer``) and one, ``execute_mindql``, is a read unless an
extension handler writes.  Before the
view handled them, calling one on a ``ReadOnlyEngrava`` raised an opaque
``AttributeError`` instead of ``ReadOnlyViolationError``.

This file is the behavioural proof, written against the names the work item
lists, so it stands on its own:

* each write is refused for every calling style, never reaches the wrapped
  store, and leaves a journal-enabled store's compared state as it was: the
  thought, edge, action, embedding and journal rows in full (so the access
  telemetry columns too) and the pending access buffer, which is what
  ``flush_access_buffer`` and ``consolidate`` would otherwise flush;
* ``execute_mindql`` is forwarded without extensions, inside the wrapped store's
  suppression block, with the caller's own objects; with a non-empty extension
  map it is refused before the store or the handler is touched;
* a store that only meets the constructor's requirement still works.

``tests/test_read_only_store.py`` holds the classification side: it derives the
read and write sets from the protocols and reads the wrapper's two declared
sets for the names beyond them.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
from typing import TYPE_CHECKING, NamedTuple

import aiosqlite
import pytest

from engrava import (
    ConsolidationResult,
    EdgeRecord,
    EdgeType,
    EngravaCoreProtocol,
    EngravaReadProtocol,
    HygienePolicyConfig,
    KnowledgeSource,
    LifecycleStatus,
    MindQLExtension,
    Priority,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.mindql.parser import MindQLCommand, MindQLQuery, parse
from tests.test_read_only_store import (
    _PLACEHOLDERS,
    _blocker_call_forms,
    _call_shape,
    _public_members,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

# The work item's own list.  ``test_the_wrapper_declares_exactly_these_names``
# ties it to the sets the wrapper module declares, so it cannot drift from them.
_BLOCKED_WRITES = (
    "invalidate_thought",
    "invalidate_edge",
    "run_hygiene",
    "backfill_embeddings",
    "consolidate",
    "retire_orphan_reflections",
    "flush_access_buffer",
)
_GUARDED_READ = "execute_mindql"
# The reads a read-only consumer needs that neither protocol declares. They join
# ``execute_mindql`` in the view module's set of guarded reads.
_ADDED_READS = (
    "count_thoughts",
    "search_reflections_only",
    "consolidated_member_ids",
    "consolidated_source_statuses",
    "reflections_consolidated_from",
    "thought_exists_by_source",
    "scope_partitions",
)

_FUTURE = "2031-01-01T00:00:00+00:00"

# A call with arguments the real method acts on.  The same expression runs
# against the wrapped store (to prove it changes state) and the view (to prove
# the view refuses it), so a blocker that delegated would be caught by state.
_REAL_CALLS: dict[str, Callable[[SqliteEngravaCore | ReadOnlyEngrava], Awaitable[object]]] = {
    "invalidate_thought": lambda target: target.invalidate_thought("t-2", _FUTURE),
    "invalidate_edge": lambda target: target.invalidate_edge("e-1", _FUTURE),
    "run_hygiene": lambda target: target.run_hygiene(current_cycle=1000),
    "backfill_embeddings": lambda target: target.backfill_embeddings(),
    "consolidate": lambda target: target.consolidate(current_cycle=1000),
    "retire_orphan_reflections": lambda target: target.retire_orphan_reflections(),
    "flush_access_buffer": lambda target: target.flush_access_buffer(),
}


# ---------------------------------------------------------------------------
# A journal-enabled store seeded with data every one of the seven would change
# ---------------------------------------------------------------------------


class _CountingExtension:
    """A dreaming extension that counts its runs and performs a real write."""

    def __init__(self) -> None:
        self.runs = 0

    async def run_consolidation(
        self, store: SqliteEngravaCore, current_cycle: int
    ) -> ConsolidationResult:
        """Run once: record the run and store a thought, as a real pass would."""
        del current_cycle
        self.runs += 1
        await store.create_thought(_thought("from-the-extension"))
        return ConsolidationResult(candidates_evaluated=0, promoted_count=0)


class _StubProvider:
    """A working embedding provider, so a backfill on the seeded store has vectors to store."""

    dimension = 4
    model_name = "stub-model"

    async def embed(self, text: str) -> list[float]:
        """Return the same vector for every text."""
        del text
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return the same vector for every text of the batch."""
        return [await self.embed(text) for text in texts]


def _thought(thought_id: str, **overrides: object) -> ThoughtRecord:
    params: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": f"essence of {thought_id}",
        "content": f"content of {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "source": "test",
        "updated_cycle": 0,
    }
    params.update(overrides)
    return ThoughtRecord(**params)  # type: ignore[arg-type]  # the overrides arrive as an untyped keyword dict


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    """In-memory database with the head schema."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
def extension() -> _CountingExtension:
    """The dreaming extension wired onto the seeded store."""
    return _CountingExtension()


@pytest.fixture
async def store(db: aiosqlite.Connection, extension: _CountingExtension) -> SqliteEngravaCore:
    """A journal-enabled, access-tracking store holding data each write would change.

    * ``t-1`` is cold and low-value, so a hygiene pass archives and collects it;
    * ``r-1`` is an active dreaming-sourced reflection with no sources, so the
      orphan sweep retires it;
    * ``t-2`` and ``e-1`` are what the two ``invalidate_*`` calls close;
    * one access to ``t-2`` is *pending* in the buffer, which is what
      ``flush_access_buffer`` and ``consolidate`` would flush;
    * auto-embed is off, so no thought has a vector, which is what
      ``backfill_embeddings`` would store.
    """
    policy = HygienePolicyConfig(
        enabled=True,
        min_inactivity_age_seconds=0,
        eviction_threshold=0.5,
        auto_gc_enabled=True,
        gc_min_archive_age_cycles=0,
        gc_restore_window_seconds=0,
    )
    seeded = SqliteEngravaCore(
        db,
        journal_enabled=True,
        access_tracking_enabled=True,
        hygiene_policy=policy,
        embedding_provider=_StubProvider(),
        auto_embed=False,
    )
    seeded.attach_dreaming_extension(extension)
    await seeded.create_thought(_thought("t-1", action_outcome_score=0.0))
    await seeded.create_thought(_thought("t-2"))
    await seeded.create_thought(
        _thought(
            "r-1",
            thought_type=ThoughtType.REFLECTION,
            source_type=KnowledgeSource.DREAMING,
        )
    )
    await seeded.create_edge(
        EdgeRecord(
            edge_id="e-1",
            from_thought_id="t-1",
            to_thought_id="t-2",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.5,
            created_cycle=0,
        )
    )
    await seeded.flush_access_buffer()
    await seeded.get_thought("t-2")  # stages one deferred access write
    assert len(seeded._access_buffer) == 1, "the seed must leave an access pending"
    return seeded


_OBSERVATIONS = {
    "thought": "SELECT * FROM thought ORDER BY thought_id",
    "edge": "SELECT * FROM edge ORDER BY edge_id",
    "action": "SELECT * FROM action ORDER BY action_id",
    "embedding": "SELECT * FROM embedding ORDER BY embedding_id",
    "journal": "SELECT * FROM journal_entry ORDER BY sequence_number",
}


async def _observe(store: SqliteEngravaCore, db: aiosqlite.Connection) -> dict[str, object]:
    """Return the state the unchanged-store checks compare, as plain comparable values.

    That is the ``thought``, ``edge``, ``action``, ``embedding`` and
    ``journal_entry`` rows in full, and a copy of the pending access buffer.
    Whole rows are read, so row counts, revisions, ``access_count`` and
    ``last_accessed_at`` are inside the comparison, and so is the journal's
    count.  Other tables, such as ``_metadata``, are not compared.
    """
    observed: dict[str, object] = {}
    for name, query in _OBSERVATIONS.items():
        cursor = await db.execute(query)
        observed[name] = [tuple(row) for row in await cursor.fetchall()]
    observed["pending_accesses"] = dict(store._access_buffer._pending)
    return observed


async def _outcome(call: Callable[[], Awaitable[object]]) -> object:
    """Await *call* and return what it raised, or what it returned.

    Lets a test look at the boundary and the stored state before it judges the
    exception: a call that unexpectedly succeeds, or fails some other way, is
    still observed rather than aborting the test at the first assertion.
    """
    try:
        return await call()
    except Exception as error:  # noqa: BLE001 -- the caller inspects the error itself
        return error


async def _attempt_every_call(
    view: ReadOnlyEngrava, store: SqliteEngravaCore, name: str
) -> list[object]:
    """Call write *name* on *view* in every derived form and with real arguments.

    Args:
        view: The read-only view under test.
        store: A store with the real signature, from which the call forms derive.
        name: One of the blocked writes.

    Returns:
        What each call raised or returned, in order, without judging it.

    """
    calls: list[Callable[[], Awaitable[object]]] = [
        functools.partial(
            getattr(view, name), *form.filled_args(placeholder), **form.filled_kwargs(placeholder)
        )
        for form in _blocker_call_forms(store, name)
        for placeholder in _PLACEHOLDERS
    ]
    calls.append(functools.partial(_REAL_CALLS[name], view))
    return [await _outcome(call) for call in calls]


async def _access_count(db: aiosqlite.Connection, thought_id: str) -> int:
    """Return the stored ``access_count`` of *thought_id*."""
    cursor = await db.execute(
        "SELECT access_count FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


# ---------------------------------------------------------------------------
# A spy that records what reaches the wrapped store
# ---------------------------------------------------------------------------


class _Call(NamedTuple):
    """One call that reached the wrapped store."""

    name: str
    args: tuple[object, ...]
    kwargs: dict[str, object]
    suppressed: bool


class _BoundarySpy:
    """A store stand-in that logs every forwarded call with its exact arguments.

    Sits between the view and a real store.  Each call is recorded with the
    argument objects as received (so identity can be asserted) and whether the
    caller was inside ``suppress_access_tracking`` at that moment.  Suppression
    depth is a context variable, mirroring the real store, so a direct call made
    outside the block is recorded as unsuppressed.
    """

    def __init__(self, inner: SqliteEngravaCore) -> None:
        self.inner = inner
        self.calls: list[_Call] = []
        self.blocks_entered = 0
        self._depth: contextvars.ContextVar[int] = contextvars.ContextVar(
            "boundary_spy_depth", default=0
        )

    @contextlib.asynccontextmanager
    async def suppress_access_tracking(self) -> AsyncIterator[None]:
        """Enter the wrapped store's suppression block, and count the entry."""
        self.blocks_entered += 1
        token = self._depth.set(self._depth.get() + 1)
        try:
            async with self.inner.suppress_access_tracking():
                yield
        finally:
            self._depth.reset(token)


def _forwarder(name: str) -> Callable[..., Awaitable[object]]:
    async def _recording(spy: _BoundarySpy, *args: object, **kwargs: object) -> object:
        spy.calls.append(_Call(name, args, kwargs, spy._depth.get() > 0))
        return await getattr(spy.inner, name)(*args, **kwargs)

    _recording.__name__ = name
    return _recording


# Every capability the view could forward, installed on the class so the
# constructor's structural check sees real members.
for _name in sorted(_public_members(EngravaCoreProtocol) | {*_BLOCKED_WRITES, _GUARDED_READ}):
    setattr(_BoundarySpy, _name, _forwarder(_name))


# ---------------------------------------------------------------------------
# The classification names
# ---------------------------------------------------------------------------


def test_the_wrapper_declares_exactly_these_names() -> None:
    """The wrapper's two declared sets equal the work item's list."""
    from engrava.infrastructure.read_only_store import (
        _READS_BEYOND_THE_READ_PROTOCOL,
        _WRITES_BEYOND_THE_CORE_PROTOCOL,
    )

    assert frozenset(_BLOCKED_WRITES) == _WRITES_BEYOND_THE_CORE_PROTOCOL
    assert frozenset({_GUARDED_READ, *_ADDED_READS}) == _READS_BEYOND_THE_READ_PROTOCOL


# ---------------------------------------------------------------------------
# The seven write blockers
# ---------------------------------------------------------------------------


class TestTheSevenWritesAreRefused:
    """Each write raises ``ReadOnlyViolationError`` and touches nothing."""

    @pytest.mark.parametrize("name", _BLOCKED_WRITES)
    async def test_every_call_form_is_refused_and_names_the_method(
        self, store: SqliteEngravaCore, name: str
    ) -> None:
        """Positional, keyword and required-only calls all raise, with each placeholder."""
        view = ReadOnlyEngrava(store)
        forms = _blocker_call_forms(store, name)
        assert forms, name
        for form in forms:
            for placeholder in _PLACEHOLDERS:
                with pytest.raises(ReadOnlyViolationError) as raised:
                    await getattr(view, name)(
                        *form.filled_args(placeholder), **form.filled_kwargs(placeholder)
                    )
                assert raised.value.operation == name, form.label
                assert name in str(raised.value), form.label

    @pytest.mark.parametrize("name", _BLOCKED_WRITES)
    async def test_nothing_reaches_the_wrapped_store(
        self, store: SqliteEngravaCore, name: str
    ) -> None:
        """No call form, and no call with real arguments, is forwarded.

        Observed at the boundary, before the error type is judged, so a blocker
        that delegates is reported by the call it made and not only by the
        exception it happened to raise.
        """
        spy = _BoundarySpy(store)
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store

        outcomes = await _attempt_every_call(view, store, name)

        assert spy.calls == []
        assert all(
            isinstance(outcome, ReadOnlyViolationError) and outcome.operation == name
            for outcome in outcomes
        ), outcomes

    @pytest.mark.parametrize("name", _BLOCKED_WRITES)
    async def test_the_wrapped_stores_state_is_unchanged(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, name: str
    ) -> None:
        """Rows, revisions, journal, telemetry and the pending buffer are untouched.

        The store here is not behind a spy, so a blocker that delegated would
        really act on it; the observation is asserted before the error type.
        """
        view = ReadOnlyEngrava(store)
        before = await _observe(store, db)

        outcomes = await _attempt_every_call(view, store, name)

        assert await _observe(store, db) == before
        assert all(isinstance(outcome, ReadOnlyViolationError) for outcome in outcomes), outcomes

    @pytest.mark.parametrize("name", _BLOCKED_WRITES)
    async def test_the_real_method_would_have_changed_what_is_observed(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        extension: _CountingExtension,
        name: str,
    ) -> None:
        """The counter-case: the same call on the store itself moves the observation.

        Without it, an unchanged observation would also be what a seed that the
        method cannot affect produces, and the cases above would prove nothing.
        """
        before = await _observe(store, db)

        await _REAL_CALLS[name](store)

        assert await _observe(store, db) != before
        if name == "consolidate":
            assert extension.runs == 1

    async def test_a_pending_access_is_flushed_by_the_store_but_not_by_the_view(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The telemetry half of the observation, spelled out for the two flushing writes."""
        view = ReadOnlyEngrava(store)
        assert await _access_count(db, "t-2") == 0

        outcomes = [
            await _outcome(functools.partial(_REAL_CALLS[name], view))
            for name in ("flush_access_buffer", "consolidate")
        ]

        assert len(store._access_buffer) == 1
        assert await _access_count(db, "t-2") == 0
        assert all(isinstance(outcome, ReadOnlyViolationError) for outcome in outcomes), outcomes

        assert await store.flush_access_buffer() == 1
        assert await _access_count(db, "t-2") == 1

    @pytest.mark.parametrize("name", _BLOCKED_WRITES)
    def test_the_call_shape_equals_the_wrapped_stores(
        self, store: SqliteEngravaCore, name: str
    ) -> None:
        """Names, kinds and optionality match, so a pass-through call binds."""
        assert _call_shape(ReadOnlyEngrava(store), name) == _call_shape(store, name)


# ---------------------------------------------------------------------------
# execute_mindql: forwarded without extensions, refused with them
# ---------------------------------------------------------------------------

_QUERIES: dict[str, Callable[[], MindQLQuery]] = {
    "find": lambda: parse("FIND thoughts"),
    "count": lambda: parse("COUNT thoughts"),
    "select": lambda: MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql="SELECT thought_id FROM thought WHERE priority = ? ORDER BY thought_id",
        select_params=("P3",),
    ),
}
_EXTENSION_FREE = ("omitted", "none", "empty")


async def _execute(
    target: object, query: MindQLQuery, form: str, empty: dict[str, MindQLExtension]
) -> object:
    """Call ``execute_mindql`` on *target* with ``extensions`` omitted, ``None`` or ``{}``."""
    call = target.execute_mindql  # type: ignore[attr-defined]  # the target is typed object; the store and the view both have the method
    if form == "omitted":
        return await call(query)
    if form == "none":
        return await call(query, extensions=None)
    return await call(query, extensions=empty)


class TestExecuteMindqlWithoutExtensions:
    """A plain MindQL query is a read, so the view forwards it."""

    @pytest.mark.parametrize("form", _EXTENSION_FREE)
    @pytest.mark.parametrize("query_name", _QUERIES)
    async def test_returns_what_the_wrapped_store_returns(
        self, store: SqliteEngravaCore, query_name: str, form: str
    ) -> None:
        """The view's result equals the store's, and is not trivially empty."""
        query = _QUERIES[query_name]()
        direct = await _execute(store, query, form, {})
        through_view = await _execute(ReadOnlyEngrava(store), query, form, {})

        assert through_view == direct
        assert direct.rows, query_name  # type: ignore[attr-defined]  # the result is typed object; it is a MindQLResult in every case here

    @pytest.mark.parametrize("form", _EXTENSION_FREE)
    @pytest.mark.parametrize("query_name", _QUERIES)
    async def test_the_forward_passes_the_callers_own_objects_inside_suppression(
        self, store: SqliteEngravaCore, query_name: str, form: str
    ) -> None:
        """The store receives the same query and map objects, under its suppression block."""
        spy = _BoundarySpy(store)
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store
        query = _QUERIES[query_name]()
        empty: dict[str, MindQLExtension] = {}

        await _execute(view, query, form, empty)

        assert len(spy.calls) == 1
        call = spy.calls[0]
        assert call.name == _GUARDED_READ
        assert call.args == (query,)
        assert call.args[0] is query
        if form == "empty":
            assert call.kwargs.get("extensions") is empty
        else:
            assert call.kwargs.get("extensions") is None
        assert call.suppressed is True
        assert spy.blocks_entered == 1

    async def test_the_same_call_made_directly_is_not_suppressed(
        self, store: SqliteEngravaCore
    ) -> None:
        """The counter-case: suppression comes from the view, not from the spy."""
        spy = _BoundarySpy(store)

        await spy.execute_mindql(parse("FIND thoughts"))  # type: ignore[attr-defined]  # the spy's forwarders are installed on the class at import time

        assert [(call.name, call.suppressed) for call in spy.calls] == [(_GUARDED_READ, False)]
        assert spy.blocks_entered == 0

    @pytest.mark.parametrize("form", _EXTENSION_FREE)
    @pytest.mark.parametrize("query_name", _QUERIES)
    async def test_changes_nothing_in_the_store(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, query_name: str, form: str
    ) -> None:
        """A forwarded query leaves rows, journal, telemetry and pending accesses alone."""
        before = await _observe(store, db)

        await _execute(ReadOnlyEngrava(store), _QUERIES[query_name](), form, {})

        assert await _observe(store, db) == before

    def test_the_call_shape_equals_the_wrapped_stores(self, store: SqliteEngravaCore) -> None:
        """Names, kinds and optionality match, ``extensions`` included."""
        assert _call_shape(ReadOnlyEngrava(store), _GUARDED_READ) == _call_shape(
            store, _GUARDED_READ
        )
        assert _call_shape(store, _GUARDED_READ) == (
            ("query", "POSITIONAL_OR_KEYWORD", False),
            ("extensions", "KEYWORD_ONLY", True),
        )


class TestExecuteMindqlWithExtensions:
    """A non-empty extension map is arbitrary caller code, so the view refuses it."""

    @pytest.fixture
    def handler_calls(self) -> list[object]:
        """Collect every invocation of the extension handler."""
        return []

    @pytest.fixture
    def extensions(self, handler_calls: list[object]) -> dict[str, MindQLExtension]:
        """A one-command extension map whose handler records that it ran."""

        async def _handler(accessor: object, args: list[str]) -> list[dict[str, object]]:
            handler_calls.append((accessor, args))
            return [{"ran": True}]

        return {
            "PROBE": MindQLExtension(
                command_name="PROBE", handler=_handler, description="records a call"
            )
        }

    @pytest.mark.parametrize("query_text", ["PROBE", "FIND thoughts"])
    async def test_is_refused_before_the_store_or_the_handler_is_called(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        extensions: dict[str, MindQLExtension],
        handler_calls: list[object],
        query_text: str,
    ) -> None:
        """The refusal names the operation, says why, and nothing downstream runs.

        What reached the store, the handler and the stored state come first, so a
        view that forwards the map is reported by that, not only by the missing
        exception.
        """
        spy = _BoundarySpy(store)
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store
        query = parse(query_text, known_extensions={"PROBE"})
        before = await _observe(store, db)

        outcome = await _outcome(
            functools.partial(view.execute_mindql, query, extensions=extensions)
        )

        assert spy.calls == []
        assert spy.blocks_entered == 0
        assert handler_calls == []
        assert await _observe(store, db) == before
        assert isinstance(outcome, ReadOnlyViolationError), outcome
        assert outcome.operation == _GUARDED_READ
        assert "extension commands are refused on a read-only view" in str(outcome)
        assert str(outcome) == outcome.message

    async def test_the_same_map_runs_its_handler_on_the_store_itself(
        self,
        store: SqliteEngravaCore,
        extensions: dict[str, MindQLExtension],
        handler_calls: list[object],
    ) -> None:
        """The counter-case: the handler is live, so "never called" above is a real result."""
        result = await store.execute_mindql(
            parse("PROBE", known_extensions={"PROBE"}), extensions=extensions
        )

        assert len(handler_calls) == 1
        assert result.rows == [{"ran": True}]


# ---------------------------------------------------------------------------
# A store that meets only the constructor's requirement
# ---------------------------------------------------------------------------


class _MinimalReadStore:
    """The least a store may offer: the read surface plus ``suppress_access_tracking``."""

    @contextlib.asynccontextmanager
    async def suppress_access_tracking(self) -> AsyncIterator[None]:
        """Suppress nothing; there is nothing to suppress."""
        yield


async def _never_called(self: object, *args: object, **kwargs: object) -> None:
    raise AssertionError


for _read_name in _public_members(EngravaReadProtocol):
    setattr(_MinimalReadStore, _read_name, _never_called)


class TestStoreWithoutExecuteMindql:
    """The constructor's requirement is unchanged by the new method."""

    def test_the_constructor_still_accepts_it_and_the_view_keeps_both_protocols(self) -> None:
        """Accepted as before; the view still matches the read and the core protocol."""
        view = ReadOnlyEngrava(_MinimalReadStore())  # type: ignore[arg-type]  # a stand-in that meets the requirement only through attributes set at import time

        assert isinstance(view, EngravaReadProtocol)
        assert isinstance(view, EngravaCoreProtocol)

    @pytest.mark.parametrize("form", _EXTENSION_FREE)
    async def test_an_extension_free_call_raises_the_direct_calls_attribute_error(
        self, form: str
    ) -> None:
        """Same type, arguments, ``name`` and ``obj`` -- not a synthesized error."""
        minimal = _MinimalReadStore()
        view = ReadOnlyEngrava(minimal)  # type: ignore[arg-type]  # a stand-in that meets the requirement only through attributes set at import time
        query = parse("FIND thoughts")

        with pytest.raises(AttributeError) as direct:
            await _execute(minimal, query, form, {})
        with pytest.raises(AttributeError) as through_view:
            await _execute(view, query, form, {})

        assert type(through_view.value) is type(direct.value)
        assert through_view.value.args == direct.value.args
        assert through_view.value.name == direct.value.name == _GUARDED_READ
        assert through_view.value.obj is direct.value.obj is minimal

    async def test_a_non_empty_map_is_refused_before_the_capability_is_looked_up(self) -> None:
        """The refusal comes first, so the missing method never gets to raise."""

        async def _handler(accessor: object, args: list[str]) -> list[dict[str, object]]:
            raise AssertionError

        view = ReadOnlyEngrava(_MinimalReadStore())  # type: ignore[arg-type]  # a stand-in that meets the requirement only through attributes set at import time
        extensions = {
            "PROBE": MindQLExtension(command_name="PROBE", handler=_handler, description="never")
        }

        with pytest.raises(ReadOnlyViolationError) as raised:
            await view.execute_mindql(
                parse("PROBE", known_extensions={"PROBE"}), extensions=extensions
            )

        assert raised.value.operation == _GUARDED_READ
