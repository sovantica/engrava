"""The expert normalizer repairs two whole-query shapes and leaves every other input alone.

FTS5 accepts a phrase followed by an uppercase operator that touches its opening
parenthesis (``"well-architected" AND(x)``) and reads a phrase followed by a detached
star (``"alpha" *``) as a prefix query. The normalizer used to turn the first into an
expression FTS5 rejects (the search then lost its boolean meaning to the bare retry) and
to drop the star of the second without a failure. It now repairs exactly those two shapes,
matched against the whole query, and every other input keeps its previous expression
byte for byte.

Each case runs through a real ``thought_fts`` table: the ids a query returns, the
increment of ``fts_match_failure_count`` and the normalized expression are asserted
explicitly, and for the valid forms the normalized result is compared with the result of
handing the raw query to SQLite.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import (
    _normalize_fts_query,
    _query_is_expert_syntax,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_CORPUS: dict[str, str] = {
    "wa-x": "well-architected review plus x",
    "wa": "well-architected review",
    "x": "x marks the spot",
    "alpha": "alpha note",
    "alphabet": "alphabet soup",
    "beta": "beta only",
    "red-alpha": "red alpha",
    "alphabet-red": "alphabet red",
    "alpha-x-y": "alpha x y",
    "alpha-y-x": "alpha y x",
    "red-alpha-blue": "red alpha blue",
    "say-hi-x": 'say "hi" x',
    "say-hi": 'say "hi"',
    "alpha-smile": "alpha \N{GRINNING FACE}",
    "alpha-b": "alpha b",
}


def _thought(thought_id: str, content: str) -> ThoughtRecord:
    """Build a stored thought with the shared essence ``note`` and the given indexed content.

    Args:
        thought_id: Stable identifier used to assert retrieval.
        content: Text indexed by FTS5.

    Returns:
        A populated :class:`ThoughtRecord`.
    """
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="note",
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=ThoughtVisibility.SELECTIVE,
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """Return a store holding the distinguishing corpus.

    Yields:
        A :class:`SqliteEngravaCore` over an in-memory database.
    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    core = SqliteEngravaCore(conn)
    await core.ensure_schema()
    for thought_id, content in _CORPUS.items():
        await core.create_thought(_thought(thought_id, content))
    yield core
    await conn.close()


async def _run(core: SqliteEngravaCore, query: str) -> tuple[set[str], int]:
    """Run ``query`` through ``search_fts`` and report its ids and failure delta.

    Args:
        core: The store to search.
        query: The raw query.

    Returns:
        The returned thought ids and the increment of ``fts_match_failure_count``.
    """
    before = core.fts_match_failure_count
    rows = await core.search_fts(query, top_k=50)
    return {thought_id for thought_id, _ in rows}, core.fts_match_failure_count - before


async def _raw_sqlite_ids(core: SqliteEngravaCore, match: str) -> set[str]:
    """Hand ``match`` to SQLite's FTS5 as written.

    Args:
        core: The store whose connection is used.
        match: The raw ``MATCH`` argument.

    Returns:
        The ids of the thoughts it matches.
    """
    cursor = await core._db.execute(
        "SELECT t.thought_id FROM thought_fts f JOIN thought t ON t.rowid = f.rowid "
        "WHERE thought_fts MATCH ?",
        (match,),
    )
    return {row[0] for row in await cursor.fetchall()}


class Case(NamedTuple):
    """One query with its expected normalized expression, ids and failure delta."""

    query: str
    expression: str
    ids: frozenset[str]
    delta: int


def _case(query: str, expression: str, ids: set[str], delta: int = 0) -> Case:
    """Build a :class:`Case` from a mutable id set.

    Args:
        query: The raw query.
        expression: The expected normalized expression.
        ids: The expected thought ids.
        delta: The expected increment of ``fts_match_failure_count``.

    Returns:
        The case.
    """
    return Case(query, expression, frozenset(ids), delta)


#: Thoughts holding the token ``alpha`` (a phrase match), and those holding a token
#: that starts with it (a prefix match adds ``alphabet`` and ``alphabet-red``).
_ALPHA = {
    "alpha", "alpha-b", "alpha-smile", "alpha-x-y", "alpha-y-x", "red-alpha", "red-alpha-blue",
}  # fmt: skip
_ALPHA_PREFIX = _ALPHA | {"alphabet", "alphabet-red"}
_HAS_X = {"x", "wa-x", "alpha-x-y", "alpha-y-x", "say-hi-x"}

#: The two repaired whole-query shapes, with their distinguishing results.
_REPAIRED = (
    _case('"well-architected" AND(x)', '"well-architected" AND (x)', {"wa-x"}),
    _case('"well-architected" OR(x)', '"well-architected" OR (x)', _HAS_X | {"wa"}),
    _case('"well-architected" NOT(x)', '"well-architected" NOT (x)', {"wa"}),
    _case('"well-architected"\n\tAND(x)', '"well-architected" AND (x)', {"wa-x"}),
    _case('  "well-architected" AND(x)\r\n', '"well-architected" AND (x)', {"wa-x"}),
    _case('"say ""hi""" AND(x)', '"say ""hi""" AND (x)', {"say-hi-x"}),
    _case('"alpha" *', '"alpha"*', _ALPHA_PREFIX),
    _case('"alpha"\t\n *  ', '"alpha"*', _ALPHA_PREFIX),
)

#: Inputs outside the two shapes: the expression the previous normalizer produced.
_UNCHANGED = (
    # Classified bare: the expert rules never run.
    _case("alpha AND(x)", 'alpha OR "AND" OR x', _ALPHA | _HAS_X),
    _case("alpha *", "alpha", _ALPHA),
    _case("NEAR(a b)", "NEAR OR a OR b", {"alpha-b"}),
    _case('"" AND(x)', '"AND" OR x', _HAS_X),
    # Not the whole query, or not the exact shape.
    _case('"well-architected" AND(x )', '"well-architected" AND x', {"wa-x"}),
    _case(
        '"well-architected" AND(x)OR(b)',
        '"well-architected" AND x OR b)',
        _HAS_X | {"wa", "alpha-b"},
        1,
    ),
    _case('("alpha" AND(x) )', '("alpha" AND x)', {"alpha-x-y", "alpha-y-x"}),
    _case('"alpha" AND(x+y)', '"alpha" AND x y)', _ALPHA | _HAS_X, 1),
    _case('"alpha" AND(\N{GRINNING FACE})', '"alpha" AND)', _ALPHA, 1),
    _case('"one AND(x) end"', '"one AND x) end"', set()),
    _case('"red" + "alpha" *', '"red" "alpha"', {"red-alpha", "red-alpha-blue"}),
    _case('"alpha"\u00a0*', '"alpha"', _ALPHA),
    _case('"alpha"\f*', '"alpha"', _ALPHA),
    _case('"alpha"\v*', '"alpha"', _ALPHA),
    _case('("alpha") *', '("alpha")', _ALPHA),
    # A bareword that is itself an operator keeps the base path.
    _case('"alpha" AND(AND)', '"alpha" AND AND)', _ALPHA, 1),
    # A phrase FTS5 cannot take is not balanced for the rules.
    _case('"red alpha\x00 blue" *', '"red alpha blue"', {"red-alpha-blue"}),
    _case('"red alpha\udcff blue" *', '"red alpha blue"', {"red-alpha-blue"}),
    _case(
        '"red alpha\ud800 blue" AND(x)',
        '"red alpha blue" AND x)',
        _ALPHA | _HAS_X | {"alphabet-red"},
        1,
    ),
)


@pytest.mark.parametrize("case", _REPAIRED, ids=lambda case: repr(case.query))
async def test_repaired_shape_keeps_its_meaning(store: SqliteEngravaCore, case: Case) -> None:
    """A repaired query returns the rows FTS5 itself returns, with no failure counted."""
    assert _query_is_expert_syntax(case.query)
    ids, delta = await _run(store, case.query)
    assert ids == set(case.ids)
    assert delta == 0
    assert _normalize_fts_query(case.query) == case.expression
    assert await _raw_sqlite_ids(store, case.query.strip(" \t\n\r")) == set(case.ids)


@pytest.mark.parametrize("query", ["alpha AND(x)", "alpha *", "NEAR(a b)", '"" AND(x)'], ids=repr)
def test_these_inputs_are_classified_bare(query: str) -> None:
    """The expert rules never run on them: classification is unchanged."""
    assert _query_is_expert_syntax(query) is False


@pytest.mark.parametrize("case", _UNCHANGED, ids=lambda case: repr(case.query))
async def test_every_other_input_keeps_its_expression(store: SqliteEngravaCore, case: Case) -> None:
    """Outside the two shapes the expression, the ids and the failure count are unchanged."""
    assert _normalize_fts_query(case.query) == case.expression
    ids, delta = await _run(store, case.query)
    assert ids == set(case.ids)
    assert delta == case.delta


@pytest.mark.parametrize("query", ['"alpha"\f*', '"alpha"\v*', '("alpha") *'])
async def test_sqlite_rejects_the_shapes_left_alone(store: SqliteEngravaCore, query: str) -> None:
    """Form feed, vertical tab and a parenthesised phrase are not FTS5 prefix syntax."""
    with pytest.raises(aiosqlite.OperationalError):
        await _raw_sqlite_ids(store, query)


@pytest.mark.parametrize(
    ("query", "ids"),
    [
        ('"alpha beta"', set()),
        ('"alpha note"', {"alpha"}),
        ("alpha NOT beta", _ALPHA),
        ("alpha OR beta", _ALPHA | {"beta"}),
        ("alpha AND x", {"alpha-x-y", "alpha-y-x"}),
        ("alpha*", _ALPHA_PREFIX),
        ('"alphab"*', {"alphabet", "alphabet-red"}),
        ("content:soup", {"alphabet"}),
        ("essence:note", set(_CORPUS)),
        ('"well-architected" AND(x)', {"wa-x"}),
        ('"alpha" *', _ALPHA_PREFIX),
    ],
)
async def test_documented_expert_forms_match_raw_sqlite(
    store: SqliteEngravaCore, query: str, ids: set[str]
) -> None:
    """Every documented expert form returns what SQLite returns for the raw query."""
    result, delta = await _run(store, query)
    assert result == ids
    assert delta == 0
    assert await _raw_sqlite_ids(store, query) == ids
