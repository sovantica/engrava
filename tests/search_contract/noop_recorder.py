"""Record the SQL and the results of the read calls a change must leave as they are.

Run as ``python -m tests.search_contract.noop_recorder`` from the repository root with
``PYTHONPATH`` naming the tree to record. It builds the same small store every time (fixed
ids, fixed cycles, a frozen clock), makes each read call without any of the newer
optional arguments, and prints one JSON document on standard output:

* ``templates``: every distinct SQL text the calls ran, in order of first use;
* ``calls``: for each call, the ordered statements it ran as ``[template index, bound
  parameters]``, and its result.

Bound parameters are recorded with ``repr`` so that a value's type is part of the
comparison (``1`` and ``1.0`` differ) and floats keep every digit. Search builds some
bound parameters from sets, whose order follows string hashing, so a recording is only
comparable with another made in a process started with the same ``PYTHONHASHSEED``.

The checked-in golden (``goldens/noop_sql_and_results.json``) was recorded from the code as
it stood before the valid-time and visibility-column filters were added;
``test_noop_against_frozen_baseline.py`` records the current tree and compares.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import sys
import tempfile
import types
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite

from engrava import (
    CallbackProvider,
    EdgeRecord,
    EdgeType,
    FieldOp,
    FieldPredicate,
    KnowledgeSource,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
    VisibilityQueryFilter,
)

FROZEN_NOW = datetime.datetime(2026, 6, 15, 12, 0, 0, tzinfo=datetime.UTC)
RECENCY_NOW = "2026-06-15T12:00:00+00:00"
DIMENSION = 4
NEAR = [1.0, 0.0, 0.0, 0.0]
MODEL = "noop-fixture"

#: id, type, priority, column visibility, scope, cycle, text, vector
_ROWS: tuple[
    tuple[str, ThoughtType, Priority, ThoughtVisibility, str, int, str, list[float]], ...
] = (
    (
        "t01",
        ThoughtType.OBSERVATION,
        Priority.P1,
        ThoughtVisibility.PUBLIC,
        "a",
        8,
        "widget calibration notes for the lab",
        [1.0, 0.0, 0.0, 0.0],
    ),
    (
        "t02",
        ThoughtType.OBSERVATION,
        Priority.P2,
        ThoughtVisibility.SELECTIVE,
        "a",
        7,
        "widget supply chain overview",
        [0.9, 0.1, 0.0, 0.0],
    ),
    (
        "t03",
        ThoughtType.OBSERVATION,
        Priority.P3,
        ThoughtVisibility.PRIVATE,
        "b",
        6,
        "gadget assembly instructions widget",
        [0.7, 0.7, 0.0, 0.0],
    ),
    (
        "t04",
        ThoughtType.OBSERVATION,
        Priority.P3,
        ThoughtVisibility.PUBLIC,
        "b",
        5,
        "sprocket maintenance log",
        [0.0, 1.0, 0.0, 0.0],
    ),
    (
        "t05",
        ThoughtType.OBSERVATION,
        Priority.P4,
        ThoughtVisibility.PUBLIC,
        "a",
        4,
        "widget sprocket compatibility table",
        [0.1, 0.9, 0.1, 0.0],
    ),
    (
        "t06",
        ThoughtType.TASK,
        Priority.P2,
        ThoughtVisibility.SELECTIVE,
        "b",
        3,
        "quarterly planning agenda",
        [0.0, 0.0, 1.0, 0.0],
    ),
    (
        "t07",
        ThoughtType.TASK,
        Priority.P1,
        ThoughtVisibility.PUBLIC,
        "a",
        9,
        "widget launch checklist",
        [0.5, 0.5, 0.5, 0.5],
    ),
    (
        "t08",
        ThoughtType.OBSERVATION,
        Priority.P4,
        ThoughtVisibility.SELECTIVE,
        "b",
        2,
        "unrelated gardening tips",
        [0.2, 0.2, 0.9, 0.0],
    ),
    (
        "t09",
        ThoughtType.OBSERVATION,
        Priority.P3,
        ThoughtVisibility.PUBLIC,
        "a",
        1,
        "widget old pricing",
        [1.0, 0.0, 0.0, 0.0],
    ),
    (
        "t10",
        ThoughtType.OBSERVATION,
        Priority.P3,
        ThoughtVisibility.PUBLIC,
        "a",
        1,
        "widget retired notes",
        [0.95, 0.05, 0.0, 0.0],
    ),
    (
        "r01",
        ThoughtType.REFLECTION,
        Priority.P2,
        ThoughtVisibility.PUBLIC,
        "a",
        10,
        "widget themes summary",
        [0.8, 0.6, 0.0, 0.0],
    ),
)
_INTERVALS: dict[str, tuple[str | None, str | None]] = {
    "t01": ("2026-01-01T00:00:00+00:00", None),
    "t02": (None, "2027-01-01T00:00:00+00:00"),
    "t03": ("2026-03-01T00:00:00+00:00", "2026-09-01T00:00:00+00:00"),
    "t05": ("2025-06-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00"),
}
_EDGES: tuple[tuple[str, str, EdgeType, float], ...] = (
    ("r01", "t03", EdgeType.CONSOLIDATED_FROM, 0.9),
    ("r01", "t04", EdgeType.CONSOLIDATED_FROM, 0.8),
    ("r01", "t05", EdgeType.CONSOLIDATED_FROM, 0.7),
    ("t01", "t02", EdgeType.ASSOCIATED, 0.8),
    ("t01", "t07", EdgeType.ASSOCIATED, 0.6),
    ("t02", "t05", EdgeType.ASSOCIATED, 0.5),
)


def freeze_clock() -> None:
    """Make every ``datetime.datetime.now`` in the engrava package return ``FROZEN_NOW``."""

    class Frozen(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
            return FROZEN_NOW if tz is None else FROZEN_NOW.astimezone(tz)

    frozen = types.ModuleType("datetime")
    frozen.__dict__.update(vars(datetime))
    frozen.datetime = Frozen  # type: ignore[attr-defined]  # a module standing in for datetime
    for name, module in list(sys.modules.items()):
        if name.startswith("engrava") and getattr(module, "datetime", None) is datetime:
            module.datetime = frozen  # type: ignore[attr-defined]  # as above


class Recorder:
    """Collects the statements a connection runs while ``active``."""

    def __init__(self) -> None:
        self.templates: list[str] = []
        self.statements: list[list[Any]] = []
        self.active = False

    def attach(self, connection: aiosqlite.Connection) -> None:
        """Wrap the connection's ``execute`` methods so each call is noted first."""
        for method in ("execute", "execute_fetchall", "executemany"):
            setattr(connection, method, self._wrap(method, getattr(connection, method)))

    def _wrap(self, method: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(sql: str, parameters: Any = None, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            if self.active:
                self._note(method, sql, parameters)
            return original(sql, parameters, *args, **kwargs)

        return wrapper

    def _note(self, method: str, sql: str, parameters: Any) -> None:  # noqa: ANN401
        text = f"{method}: {sql}"
        if text not in self.templates:
            self.templates.append(text)
        if method == "executemany":
            bound = [[repr(value) for value in row] for row in parameters]
        else:
            bound = [repr(value) for value in (parameters or [])]
        self.statements.append([self.templates.index(text), bound])


def _thought(row: tuple[Any, ...]) -> ThoughtRecord:
    thought_id, thought_type, priority, visibility, scope, cycle, text, _ = row
    valid_from, valid_until = _INTERVALS.get(thought_id, (None, None))
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=text,
        content=text,
        priority=priority,
        lifecycle_status=(
            LifecycleStatus.ARCHIVED if thought_id == "t10" else LifecycleStatus.ACTIVE
        ),
        created_cycle=cycle,
        updated_cycle=cycle,
        source="fixture",
        source_type=(
            KnowledgeSource.DREAMING
            if thought_type is ThoughtType.REFLECTION
            else KnowledgeSource.EXPERIENCE
        ),
        visibility=visibility,
        valid_from=valid_from,
        valid_until=valid_until,
        expires_at="2026-01-01T00:00:00+00:00" if thought_id == "t09" else None,
        metadata={
            "scope": scope,
            "visibility": "public" if visibility is ThoughtVisibility.PUBLIC else "private",
            "owner": "u1",
        },
    )


async def _populate(store: SqliteEngravaCore) -> None:
    for row in _ROWS:
        await store.create_thought(_thought(row))
        await store.store_embedding(row[0], row[7], model_name=MODEL)
    for index, (source, target, edge_type, weight) in enumerate(_EDGES):
        await store.create_edge(
            EdgeRecord(
                edge_id=f"e{index:02d}",
                from_thought_id=source,
                to_thought_id=target,
                edge_type=edge_type,
                weight=weight,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )


def _provider() -> CallbackProvider:
    return CallbackProvider(
        callback=lambda _text: list(NEAR), dimension=DIMENSION, model_name=MODEL
    )


def _search_result(result: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "results": [[thought_id, repr(score)] for thought_id, score in result.results],
        "backends": sorted(result.backends_used),
        "evicted": repr(result.reflections_evicted),
    }


Call = Callable[[SqliteEngravaCore], Awaitable[Any]]


def _calls(*, with_vec: bool) -> dict[str, Call]:
    """The read calls to record, by name. None of them passes a newer optional argument."""
    scope_a = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])
    public = VisibilityQueryFilter(allowed={"public"}, owner="u1")

    async def listed(store: SqliteEngravaCore, **kwargs: Any) -> list[str]:  # noqa: ANN401
        return [t.thought_id for t in await store.list_thoughts(**kwargs)]

    async def searched(store: SqliteEngravaCore, text: str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return _search_result(await store.search_hybrid(text, **kwargs))

    async def recalled(store: SqliteEngravaCore, text: str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return _search_result(await store.recall(text, **kwargs))

    vector_only = {"query_vector": NEAR, "fts_weight": 0.0}
    query_less = {"fts_weight": 0.0, "vector_weight": 0.0}
    filtered = {"thought_type": "OBSERVATION", "filters": scope_a, "visibility": public}
    calls: dict[str, Call] = {}
    if not with_vec:
        calls.update(
            {
                "list_default": listed,
                "list_every_filter": lambda s: listed(
                    s,
                    thought_type="OBSERVATION",
                    priority="P4",
                    lifecycle_status="ACTIVE",
                    min_cycle=1,
                    max_cycle=9,
                    visibility="public",
                    filters=scope_a,
                    limit=4,
                ),
                "list_exclude_visibility": lambda s: listed(s, exclude_visibility="private"),
                "list_created_at_expired": lambda s: listed(
                    s, include_expired=True, order_by="created_at", limit=20
                ),
                "list_updated_at_page": lambda s: listed(
                    s, order_by="updated_at", limit=3, offset=2
                ),
                "count_default": lambda s: s.count_thoughts(),
                "count_every_filter": lambda s: s.count_thoughts(
                    lifecycle_status="ACTIVE",
                    thought_type="OBSERVATION",
                    priority="P3",
                    include_expired=True,
                    filters=scope_a,
                ),
                "fts_only": lambda s: searched(s, "widget", top_k=5, vector_weight=0.0),
                "fts_only_filtered": lambda s: searched(
                    s, "widget", top_k=5, vector_weight=0.0, **filtered
                ),
                "fts_only_recency_now": lambda s: searched(
                    s, "widget", top_k=5, vector_weight=0.0, recency_now=RECENCY_NOW
                ),
                "query_less": lambda s: searched(s, "", top_k=4, **query_less),
                "query_less_cycle": lambda s: searched(
                    s, "", top_k=4, current_cycle=10, **query_less
                ),
                "query_less_filtered": lambda s: searched(s, "", top_k=4, **query_less, **filtered),
                "query_less_recency_now": lambda s: searched(
                    s, "", top_k=4, recency_now=RECENCY_NOW, **query_less
                ),
                "recall_fts": lambda s: recalled(s, "widget", top_k=5, current_cycle=10),
                "recall_fts_filtered": lambda s: recalled(s, "widget", top_k=5, **filtered),
                "recall_query_less": lambda s: recalled(s, "", top_k=4),
                "recall_query_less_filtered": lambda s: recalled(s, "", top_k=4, **filtered),
            }
        )
    calls.update(
        {
            "vector_only": lambda s: searched(s, "zzz", top_k=5, **vector_only),
            "vector_only_filtered": lambda s: searched(
                s, "zzz", top_k=5, **vector_only, **filtered
            ),
            "hybrid": lambda s: searched(s, "widget", query_vector=NEAR, top_k=5, current_cycle=10),
            "hybrid_filtered": lambda s: searched(
                s, "widget", query_vector=NEAR, top_k=5, current_cycle=10, **filtered
            ),
            "hybrid_collapse": lambda s: searched(
                s, "widget", query_vector=NEAR, top_k=5, collapse_key="$.scope"
            ),
            "hybrid_expansion": lambda s: searched(
                s, "themes summary", query_vector=NEAR, top_k=8, graph_weight=0.2
            ),
        }
    )
    return calls


async def _record(
    recorder: Recorder, label: str, store: SqliteEngravaCore, calls: dict[str, Call]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, call in calls.items():
        recorder.statements = []
        recorder.active = True
        try:
            result = await call(store)
        finally:
            recorder.active = False
        out[f"{label}.{name}"] = {"statements": recorder.statements, "result": result}
    return out


@dataclass(frozen=True)
class _StoreSpec:
    """One store to build, and the calls to record on it."""

    label: str
    vec0: bool
    provider: bool
    fts_weight_default: float | None
    calls: Callable[[], dict[str, Call]]


def _recall_calls(arm: str) -> dict[str, Call]:
    """``recall`` on a store with an embedding provider, unfiltered and with a column filter."""

    async def recalled(store: SqliteEngravaCore, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return _search_result(await store.recall("widget", **kwargs))

    return {
        f"recall_{arm}": lambda s: recalled(s, top_k=5, current_cycle=10),
        f"recall_{arm}_filtered": lambda s: recalled(s, top_k=5, thought_type="OBSERVATION"),
    }


def _provider_calls() -> dict[str, Call]:
    """Calls on a store with an embedding provider: the query is embedded by the store."""

    async def searched(store: SqliteEngravaCore, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return _search_result(await store.search_hybrid("widget", **kwargs))

    return {
        **_recall_calls("hybrid"),
        "search_vector_only": lambda s: searched(s, top_k=5, fts_weight=0.0),
        "search_hybrid": lambda s: searched(s, top_k=5, current_cycle=10),
    }


#: The stores, in recording order. A store whose ``fts_weight_default`` is ``0.0`` is the one
#: ``recall`` reaches the vector-only path through (``recall`` takes no weights of its own).
_STORES: tuple[_StoreSpec, ...] = (
    _StoreSpec("numpy", False, False, None, lambda: _calls(with_vec=False)),
    _StoreSpec("vec0", True, False, None, lambda: _calls(with_vec=True)),
    _StoreSpec("provider", False, True, None, _provider_calls),
    _StoreSpec("provider_vector", False, True, 0.0, lambda: _recall_calls("vector_only")),
    _StoreSpec("vec0_provider", True, True, None, lambda: _recall_calls("hybrid")),
    _StoreSpec("vec0_provider_vector", True, True, 0.0, lambda: _recall_calls("vector_only")),
)


async def record_all() -> dict[str, Any]:
    """Build the stores, make every call, and return the recording."""
    freeze_clock()
    recorder = Recorder()
    recorded: dict[str, Any] = {}

    async with contextlib.AsyncExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        built: list[tuple[_StoreSpec, SqliteEngravaCore]] = []
        for spec in _STORES:
            database = str(directory / f"{spec.label}.db") if spec.vec0 else ":memory:"
            connection = await aiosqlite.connect(database)
            stack.push_async_callback(connection.close)
            connection.row_factory = aiosqlite.Row
            store = SqliteEngravaCore(
                connection,
                embedding_provider=_provider() if spec.provider else None,
                search_config=(
                    SearchConfig(default_fts_weight=spec.fts_weight_default)
                    if spec.fts_weight_default is not None
                    else None
                ),
            )
            store._owns_connection = spec.vec0
            await store.ensure_schema()
            if spec.vec0:
                await store._configure_vector_backend(
                    backend_name="sqlite-vec", embedding_dimension=DIMENSION
                )
            await _populate(store)
            recorder.attach(connection)
            built.append((spec, store))

        for spec, store in built:
            recorded.update(await _record(recorder, spec.label, store, spec.calls()))
    return {"templates": recorder.templates, "calls": recorded}


def main() -> None:
    """Print the recording as JSON."""
    document = asyncio.run(record_all())
    json.dump(document, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
