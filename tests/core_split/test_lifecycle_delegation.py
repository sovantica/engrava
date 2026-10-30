"""The six facade stubs delegate completely and correctly to ``LifecycleService``.

Four checks. The first two read signatures and parse source with ``ast``
without running any of the moved bodies themselves (the AST tool and the
lifecycle suites already prove those unchanged); the third runs the moved
bodies through real subclasses, to prove reachability rather than shape; the
fourth runs one stub to see a forwarded parameter arrive:

1. **Signature parity.** Each service method's ``inspect.signature``, with
   ``self`` dropped, equals the facade stub's: same parameter names, kinds,
   defaults and annotations, in the same order. A drifted default or a
   dropped parameter on either side shows up here before it reaches a caller.
2. **Full keyword forwarding.** Each stub's body, read with ``ast`` rather
   than run, is its original docstring followed by exactly one statement:
   ``return await self._lifecycle.<name>(p1=p1, ..., pn=pn)``, every
   parameter forwarded by keyword, in signature order, with no stray
   ``*args``/``**kwargs`` and no parameter silently dropped.
3. **Override reachability (A3).** The moved bodies call these facade
   methods: ``update_thought``, ``update_edge``, ``list_thoughts``,
   ``retire_orphan_reflections`` and, for the orphan sweep's scope-aware liveness
   check, the two reads ``_consolidated_member_scope_states`` and
   ``_scope_key_of_thought_id``. Each
   call must go through the facade (``self._core.<name>(...)``), never to a
   sibling on the service, so a downstream subclass that overrides one of
   them still sees it. One case per call edge, eight in all. Each case
   asserts that the override ran. Where the calling code consumes the
   override's result, the case also asserts that it used that result (the real
   store would give another answer); the retirement path discards the record
   ``update_thought`` returns, so its case checks the awaited call and the
   retirement count instead.
4. **Forwarding, observed.** ``restore_thought(..., current_cycle=n)`` stamps
   ``n`` as the restored thought's ``updated_cycle``. No pre-existing runtime
   test detected a stub that dropped the argument (the static check in item 2
   does); this case observes the forwarding at runtime.
"""

from __future__ import annotations

import ast
import datetime
import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.config import HygienePolicyConfig
from engrava.domain.scope import DEFAULT_SCOPE_KEY, ScopeKey, scope_key_of_value
from engrava.infrastructure.sqlite.core.lifecycle import LifecycleService

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

#: The six public methods whose body moved to ``LifecycleService`` behind a
#: delegating stub.
_STUB_NAMES: tuple[str, ...] = (
    "cleanup_expired",
    "restore_thought",
    "invalidate_thought",
    "invalidate_edge",
    "run_hygiene",
    "retire_orphan_reflections",
)


def _params_without_self(signature: inspect.Signature) -> dict[str, inspect.Parameter]:
    """Return *signature*'s parameters, with a leading ``self`` dropped."""
    params = dict(signature.parameters)
    params.pop("self", None)
    return params


@pytest.mark.parametrize("name", _STUB_NAMES)
def test_service_signature_matches_the_facade_stub(name: str) -> None:
    """``LifecycleService.<name>``'s signature equals the facade stub's, modulo ``self``.

    A planted mutation this test must catch: change the default of ``now`` on
    ``LifecycleService.cleanup_expired`` -- the two signatures then disagree
    on that one parameter's default.
    """
    facade_sig = inspect.signature(getattr(SqliteEngravaCore, name))
    service_sig = inspect.signature(getattr(LifecycleService, name))

    facade_params = _params_without_self(facade_sig)
    service_params = _params_without_self(service_sig)

    assert list(service_params) == list(facade_params), (
        f"{name}: parameter names/order differ: "
        f"facade={list(facade_params)} service={list(service_params)}"
    )
    for param_name, facade_param in facade_params.items():
        service_param = service_params[param_name]
        assert service_param.kind == facade_param.kind, (
            f"{name}.{param_name}: kind differs: "
            f"facade={facade_param.kind} service={service_param.kind}"
        )
        assert service_param.default == facade_param.default, (
            f"{name}.{param_name}: default differs: "
            f"facade={facade_param.default!r} service={service_param.default!r}"
        )
        assert service_param.annotation == facade_param.annotation, (
            f"{name}.{param_name}: annotation differs: "
            f"facade={facade_param.annotation!r} service={service_param.annotation!r}"
        )
    assert service_sig.return_annotation == facade_sig.return_annotation, (
        f"{name}: return annotation differs: "
        f"facade={facade_sig.return_annotation!r} service={service_sig.return_annotation!r}"
    )


def _facade_method_node(name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Parse ``engrava_core.py`` from its live source and return ``SqliteEngravaCore.<name>``."""
    source_path = inspect.getsourcefile(SqliteEngravaCore)
    assert source_path is not None, "SqliteEngravaCore has no resolvable source file"
    tree = ast.parse(Path(source_path).read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SqliteEngravaCore"
    )
    return next(
        n
        for n in cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def _expected_forwarded_keywords(name: str) -> list[str]:
    """Return the parameter names the stub must forward, in signature order."""
    return list(_params_without_self(inspect.signature(getattr(SqliteEngravaCore, name))))


@pytest.mark.parametrize("name", _STUB_NAMES)
def test_stub_body_is_docstring_then_one_full_keyword_forwarding_call(name: str) -> None:
    """The stub's body is its docstring, then exactly one forwarding ``return``.

    Two planted mutations this test must catch: delete
    ``current_cycle=current_cycle`` from the ``restore_thought`` stub (a
    dropped parameter -- the keyword list then misses one name); and have the
    stub call ``self.cleanup_expired(...)`` instead of
    ``self._lifecycle.cleanup_expired(...)`` (the body is no longer the one
    expected shape at all).
    """
    node = _facade_method_node(name)

    assert len(node.body) == 2, (
        f"{name}: expected exactly [docstring, return-call], got {len(node.body)} statements"
    )
    docstring_stmt, return_stmt = node.body
    assert isinstance(docstring_stmt, ast.Expr), f"{name}: first statement is not an expression"
    assert isinstance(docstring_stmt.value, ast.Constant), (
        f"{name}: first statement is not a string constant"
    )
    assert isinstance(docstring_stmt.value.value, str), (
        f"{name}: first statement's constant is not a string"
    )

    assert isinstance(return_stmt, ast.Return), f"{name}: second statement is not a return"
    call_expr = return_stmt.value
    assert call_expr is not None, f"{name}: bare 'return' with no value"
    if isinstance(node, ast.AsyncFunctionDef):
        assert isinstance(call_expr, ast.Await), f"{name}: expected 'await' in an async stub"
        call: ast.expr = call_expr.value
    else:
        call = call_expr
    assert isinstance(call, ast.Call), f"{name}: return value is not a call"

    # The call target is self._lifecycle.<name>.
    assert isinstance(call.func, ast.Attribute), f"{name}: call target is not an attribute access"
    assert call.func.attr == name, f"{name}: call target method is {call.func.attr!r}"
    lifecycle_ref = call.func.value
    assert isinstance(lifecycle_ref, ast.Attribute), f"{name}: no self._lifecycle attribute chain"
    assert lifecycle_ref.attr == "_lifecycle", f"{name}: delegates through {lifecycle_ref.attr!r}"
    self_ref = lifecycle_ref.value
    assert isinstance(self_ref, ast.Name), f"{name}: innermost call receiver is not a bare name"
    assert self_ref.id == "self", f"{name}: innermost call receiver is {self_ref.id!r}"

    # Every parameter is forwarded by keyword, in signature order, nothing positional.
    assert call.args == [], f"{name}: stub forwards a positional argument"
    forwarded = [kw.arg for kw in call.keywords]
    expected = _expected_forwarded_keywords(name)
    assert forwarded == expected, f"{name}: forwarded={forwarded} expected={expected}"
    for keyword in call.keywords:
        assert isinstance(keyword.value, ast.Name), (
            f"{name}: keyword {keyword.arg!r}'s value is not a bare name"
        )
        assert keyword.value.id == keyword.arg, (
            f"{name}: keyword {keyword.arg!r} is forwarded as {keyword.value.id!r}"
        )


# ---------------------------------------------------------------------------
# 3. Override reachability (A3): one case per public call edge in the moved code
# ---------------------------------------------------------------------------

_CLOSE = "2025-04-01T00:00:00+00:00"

#: What an overriding ``update_thought`` returns: a record no store holds.
_MARKER_THOUGHT = ThoughtRecord(
    thought_id="override-marker",
    thought_type=ThoughtType.OBSERVATION,
    essence="override marker",
    content="returned by the override, written nowhere",
    priority=Priority.P3,
    lifecycle_status=LifecycleStatus.ACTIVE,
    created_cycle=0,
    updated_cycle=0,
    source="test",
)

#: What an overriding ``update_edge`` returns: an edge no store holds.
_MARKER_EDGE = EdgeRecord(
    edge_id="override-edge",
    from_thought_id="marker-a",
    to_thought_id="marker-b",
    edge_type=EdgeType.ASSOCIATED,
    weight=0.5,
    created_cycle=0,
)

_Call = tuple[tuple[object, ...], dict[str, object]]


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    """A fresh in-memory connection with foreign keys on, closed at teardown."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        await conn.close()


async def _open(
    store_class: type[SqliteEngravaCore],
    db: aiosqlite.Connection,
    *,
    hygiene_policy: HygienePolicyConfig | None = None,
) -> SqliteEngravaCore:
    """Build a schema-bootstrapped *store_class* over *db*."""
    store = store_class(db, hygiene_policy=hygiene_policy)
    await store.ensure_schema()
    return store


def _observation(thought_id: str) -> ThoughtRecord:
    """A minimal ACTIVE OBSERVATION."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=1,
        updated_cycle=1,
        source="test",
    )


def _orphan_reflection(thought_id: str) -> ThoughtRecord:
    """An ACTIVE, unprotected, dreaming-sourced REFLECTION with no source edges.

    The orphan sweep retires it: it has no resolvable ``CONSOLIDATED_FROM``
    edge and was written by dreaming.
    """
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.REFLECTION,
        essence=f"REFLECTION [{thought_id}]",
        content="{}",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=1,
        updated_cycle=1,
        source=f"dreaming:{thought_id}",
        source_type=KnowledgeSource.DREAMING,
    )


async def _seed_gc_eligible(store: SqliteEngravaCore, thought_id: str) -> None:
    """Store a thought that hygiene archived at cycle 0 (GC-eligible once the windows are 0)."""
    await store.create_thought(_observation(thought_id))
    await store.update_thought(
        thought_id, lifecycle_status=LifecycleStatus.ARCHIVED, archived_at_cycle=0
    )


async def _raw_lifecycle(db: aiosqlite.Connection, thought_id: str) -> str | None:
    """Read ``lifecycle_status`` straight from the row."""
    cursor = await db.execute(
        "SELECT lifecycle_status FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    return None if row is None else str(row["lifecycle_status"])


async def test_invalidate_thought_reaches_an_update_thought_override(
    db: aiosqlite.Connection,
) -> None:
    """``invalidate_thought`` writes through ``update_thought`` on the facade.

    A planted mutation this test (and architecture rule 7) must catch:
    ``invalidate_thought`` calling ``self.update_thought(...)`` instead of
    ``self._core.update_thought(...)`` inside ``LifecycleService``.
    """
    calls: list[_Call] = []

    class _Store(SqliteEngravaCore):
        async def update_thought(self, *args: object, **kwargs: object) -> ThoughtRecord:
            calls.append((args, kwargs))
            return _MARKER_THOUGHT

    store = await _open(_Store, db)
    await store.create_thought(_observation("t1"))

    result = await store.invalidate_thought("t1", _CLOSE)

    assert calls == [(("t1",), {"valid_until": _CLOSE})]
    assert result is _MARKER_THOUGHT


async def test_retire_orphan_reflections_reaches_an_update_thought_override(
    db: aiosqlite.Connection,
) -> None:
    """The sweep retires a reflection through ``update_thought`` on the facade.

    The override writes nothing, so the row staying ACTIVE shows that only
    the override ran, while the sweep counted the retirement it reported.
    """
    calls: list[_Call] = []

    class _Store(SqliteEngravaCore):
        async def update_thought(self, *args: object, **kwargs: object) -> ThoughtRecord:
            calls.append((args, kwargs))
            return _MARKER_THOUGHT

    store = await _open(_Store, db)
    await store.create_thought(_orphan_reflection("r1"))

    retired = await store.retire_orphan_reflections()

    assert calls == [(("r1",), {"lifecycle_status": LifecycleStatus.ARCHIVED})]
    assert retired == 1
    assert await _raw_lifecycle(db, "r1") == "ACTIVE"


async def test_invalidate_edge_reaches_an_update_edge_override(db: aiosqlite.Connection) -> None:
    """``invalidate_edge`` writes through ``update_edge`` on the facade."""
    calls: list[_Call] = []

    class _Store(SqliteEngravaCore):
        async def update_edge(self, *args: object, **kwargs: object) -> EdgeRecord:
            calls.append((args, kwargs))
            return _MARKER_EDGE

    store = await _open(_Store, db)
    await store.create_thought(_observation("t1"))
    await store.create_thought(_observation("t2"))
    await store.create_edge(
        EdgeRecord(
            edge_id="e1",
            from_thought_id="t1",
            to_thought_id="t2",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.5,
            created_cycle=1,
        )
    )

    result = await store.invalidate_edge("e1", _CLOSE)

    assert calls == [(("e1",), {"valid_until": _CLOSE})]
    assert result is _MARKER_EDGE


async def test_run_hygiene_candidate_listing_reaches_a_list_thoughts_override(
    db: aiosqlite.Connection,
) -> None:
    """``run_hygiene`` lists its candidate pool through ``list_thoughts`` on the facade.

    The real store is empty, so ``candidates_evaluated == 3`` is the
    override's pool and nothing else.
    """
    calls: list[dict[str, object]] = []
    pool = [_observation("c1"), _observation("c2"), _observation("c3")]

    class _Store(SqliteEngravaCore):
        async def list_thoughts(self, *args: object, **kwargs: object) -> list[ThoughtRecord]:
            calls.append(kwargs)
            return pool if kwargs["lifecycle_status"] == "ACTIVE" else []

    store = await _open(_Store, db, hygiene_policy=HygienePolicyConfig(enabled=True, dry_run=True))

    result = await store.run_hygiene(current_cycle=10)

    assert [call["lifecycle_status"] for call in calls] == ["ACTIVE", "CREATED"]
    assert result.candidates_evaluated == 3
    assert result.dry_run is True


async def test_retire_orphan_reflections_listing_reaches_a_list_thoughts_override(
    db: aiosqlite.Connection,
) -> None:
    """The sweep lists its candidate reflections through ``list_thoughts`` on the facade.

    The control read shows the real listing holds the orphan; the override
    lists nothing, so nothing is retired.
    """
    calls: list[dict[str, object]] = []

    class _Store(SqliteEngravaCore):
        async def list_thoughts(self, *args: object, **kwargs: object) -> list[ThoughtRecord]:
            calls.append(kwargs)
            return []

    store = await _open(_Store, db)
    await store.create_thought(_orphan_reflection("r1"))
    real_listing = await SqliteEngravaCore.list_thoughts(
        store, thought_type=ThoughtType.REFLECTION.value, lifecycle_status="ACTIVE"
    )
    assert [record.thought_id for record in real_listing] == ["r1"]

    retired = await store.retire_orphan_reflections()

    assert [(call["thought_type"], call["lifecycle_status"]) for call in calls] == [
        ("REFLECTION", "ACTIVE")
    ]
    assert retired == 0
    assert await _raw_lifecycle(db, "r1") == "ACTIVE"


async def test_the_orphan_check_reaches_a_consolidated_member_scope_states_override(
    db: aiosqlite.Connection,
) -> None:
    """``_is_retirable_orphan`` reads the sources' states through the facade.

    It runs inside ``retire_orphan_reflections``. The control read shows the
    real store has no source edge for the reflection (so it would retire it);
    the override reports a live source in the reflection's scope, so nothing
    is retired.
    """
    calls: list[_Call] = []

    class _Store(SqliteEngravaCore):
        async def _consolidated_member_scope_states(
            self, *args: object, **kwargs: object
        ) -> list[tuple[str, str, ScopeKey]]:
            calls.append((args, kwargs))
            return [("m1", LifecycleStatus.ACTIVE.value, DEFAULT_SCOPE_KEY)]

    store = await _open(_Store, db)
    await store.create_thought(_orphan_reflection("r1"))
    assert await SqliteEngravaCore._consolidated_member_scope_states(store, "r1") == []

    retired = await store.retire_orphan_reflections()

    assert calls == [(("r1",), {})]
    assert retired == 0
    assert await _raw_lifecycle(db, "r1") == "ACTIVE"


async def test_the_orphan_check_reaches_a_scope_key_of_thought_id_override(
    db: aiosqlite.Connection,
) -> None:
    """``_is_retirable_orphan`` reads the reflection's own scope through the facade.

    The source is live and in the real reflection's (default) scope, so the real
    store keeps the reflection. The override reports another scope for the
    reflection, which leaves the source out of it, and the reflection is retired.
    """
    calls: list[_Call] = []

    class _Store(SqliteEngravaCore):
        async def _scope_key_of_thought_id(
            self, *args: object, **kwargs: object
        ) -> ScopeKey | None:
            calls.append((args, kwargs))
            return scope_key_of_value("elsewhere")

    store = await _open(_Store, db)
    await store.create_thought(_orphan_reflection("r1"))
    await store.create_thought(_observation("m1"))
    await store.create_edge(
        EdgeRecord(
            edge_id="e1",
            from_thought_id="r1",
            to_thought_id="m1",
            edge_type=EdgeType.CONSOLIDATED_FROM,
            weight=1.0,
            created_cycle=1,
            source=KnowledgeSource.DREAMING,
        )
    )
    assert await SqliteEngravaCore._scope_key_of_thought_id(store, "r1") == DEFAULT_SCOPE_KEY

    retired = await store.retire_orphan_reflections()

    assert calls == [(("r1",), {})]
    assert retired == 1
    assert await _raw_lifecycle(db, "r1") == "ARCHIVED"


async def test_the_gc_stage_reaches_a_retire_orphan_reflections_override(
    db: aiosqlite.Connection,
) -> None:
    """``run_hygiene``'s GC stage calls ``retire_orphan_reflections`` on the facade.

    A planted mutation this test must catch: ``_hygiene_gc`` calling
    ``self.retire_orphan_reflections()`` instead of
    ``self._core.retire_orphan_reflections()`` -- the service has a method of
    that name, so the call would run, but never reach the override.

    The stage retires orphans only when a thought is GC-eligible. The first
    step calls the stage directly: the override reports seven retirements, and
    the outcome carries that number, where the real sweep finds none. The
    second step runs the public ``run_hygiene`` over a second eligible thought
    and sees the override called again.
    """
    calls: list[int] = []

    class _Store(SqliteEngravaCore):
        async def retire_orphan_reflections(self) -> int:
            calls.append(1)
            return 7

    policy = HygienePolicyConfig(
        enabled=True,
        auto_gc_enabled=True,
        gc_min_archive_age_cycles=0,
        gc_restore_window_seconds=0,
    )
    store = await _open(_Store, db, hygiene_policy=policy)

    # Step 1: the stage itself, whose outcome carries the override's number.
    await _seed_gc_eligible(store, "g1")
    outcome = await store._lifecycle._hygiene_gc(
        policy=policy, current_cycle=1000, now=datetime.datetime.now(datetime.UTC)
    )
    assert calls == [1]
    assert outcome.retired_count == 7

    # Step 2: the public run reaches the override through the same stage.
    await _seed_gc_eligible(store, "g2")
    result = await store.run_hygiene(current_cycle=1000)
    assert calls == [1, 1]
    assert result.gc_count == 1


# ---------------------------------------------------------------------------
# 4. A stub's forwarded parameter, observed by running the call
# ---------------------------------------------------------------------------


async def test_restore_thought_stub_forwards_current_cycle(db: aiosqlite.Connection) -> None:
    """A cycle given to the facade's ``restore_thought`` reaches the service body.

    The stub-shape test above reads source; this one runs the call. A stub that
    dropped ``current_cycle`` would still restore the thought, but leave its
    ``updated_cycle`` as it was.
    """
    store = await _open(SqliteEngravaCore, db)
    await store.create_thought(_observation("t1"))
    await store.update_thought("t1", lifecycle_status=LifecycleStatus.ARCHIVED)

    restored = await store.restore_thought("t1", current_cycle=7)

    assert restored.lifecycle_status is LifecycleStatus.ACTIVE
    assert restored.updated_cycle == 7
