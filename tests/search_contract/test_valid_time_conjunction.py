"""The valid-time and visibility filters are ANDed with every other filter, validated, forwarded.

* **Conjunction.** On a fixture holding every combination of the predicates (rows
  matching both, only the valid-time or visibility one, only the other filter,
  neither), each valid-time or visibility predicate combined with each kind of other
  filter returns exactly the rows matching both, on every arm. A valid-time or
  visibility predicate that replaced the compiled other filter, or the reverse,
  returns a superset.
* **Validation.** An unknown visibility string is refused at argument time, before
  any query.
* **Parity.** ``search_hybrid`` and ``recall`` declare the keywords on the store, the
  read protocol and the read-only view, and the view and ``recall`` forward them.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import (
    FieldOp,
    FieldPredicate,
    HybridSearchResult,
    MetadataFilter,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtVisibility,
    ValidTime,
    VisibilityQueryFilter,
)
from engrava.domain.protocols.engrava_read import EngravaReadProtocol
from engrava.infrastructure.read_only_store import _StoreReadsBeyondTheProtocol
from tests._valid_time_support import FACTORIAL_AT, factorial_ids, populate_factorial

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

NEAR = [1.0, 0.0, 0.0, 0.0]
TOP_K = 64
#: The valid-time and visibility predicates, with the factorial coordinates a row needs to pass.
NEW: dict[str, tuple[dict[str, Any], dict[str, str]]] = {
    "valid_time": ({"valid_time": ValidTime.at(FACTORIAL_AT)}, {"valid": "in"}),
    "thought_visibility": ({"thought_visibility": "public"}, {"visibility": "public"}),
    "exclude_thought_visibility": (
        {"exclude_thought_visibility": ThoughtVisibility.PRIVATE},
        {"visibility": "public"},
    ),
}
#: The existing filters, with the coordinates a row needs to pass each. The
#: metadata-ACL ``visibility=`` reads the ``visibility`` key of the metadata, which
#: varies independently of the column.
EXISTING: dict[str, tuple[dict[str, Any], dict[str, str]]] = {
    "filters": (
        {"filters": MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])},
        {"scope": "a"},
    ),
    "visibility_acl": (
        {"visibility": VisibilityQueryFilter(allowed={"public"})},
        {"meta": "public"},
    ),
    "thought_type": ({"thought_type": "TASK"}, {"kind": "task"}),
}


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store holding the factorial fixture, every row embedded."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    await populate_factorial(s, content="factorial row", vector=NEAR)
    try:
        yield s
    finally:
        await conn.close()


async def _fts(store: SqliteEngravaCore, call: dict[str, Any]) -> HybridSearchResult:
    return await store.search_hybrid("factorial", top_k=TOP_K, vector_weight=0.0, **call)


async def _vector(store: SqliteEngravaCore, call: dict[str, Any]) -> HybridSearchResult:
    return await store.search_hybrid(
        "zzz-no-fts-match", query_vector=NEAR, top_k=TOP_K, fts_weight=0.0, **call
    )


async def _hybrid(store: SqliteEngravaCore, call: dict[str, Any]) -> HybridSearchResult:
    return await store.search_hybrid("factorial", query_vector=NEAR, top_k=TOP_K, **call)


async def _query_less(store: SqliteEngravaCore, call: dict[str, Any]) -> HybridSearchResult:
    return await store.search_hybrid("", top_k=TOP_K, fts_weight=0.0, vector_weight=0.0, **call)


async def _recall(store: SqliteEngravaCore, call: dict[str, Any]) -> HybridSearchResult:
    return await store.recall("factorial", top_k=TOP_K, **call)


ARMS: dict[str, Callable[[SqliteEngravaCore, dict[str, Any]], Awaitable[HybridSearchResult]]] = {
    "fts": _fts,
    "vector": _vector,
    "hybrid": _hybrid,
    "query_less": _query_less,
    "recall": _recall,
}


def _ids(result: HybridSearchResult) -> set[str]:
    return {thought_id for thought_id, _ in result.results}


@pytest.mark.parametrize("arm", ARMS)
class TestConjunctionOnEveryArm:
    """Rows matching both predicates, only the valid-time or visibility one, only the other."""

    @pytest.mark.parametrize("existing", EXISTING)
    @pytest.mark.parametrize("new", NEW)
    async def test_only_rows_matching_both_are_returned(
        self, store: SqliteEngravaCore, arm: str, new: str, existing: str
    ) -> None:
        new_call, new_coordinates = NEW[new]
        existing_call, existing_coordinates = EXISTING[existing]
        expected = factorial_ids(**new_coordinates, **existing_coordinates)
        only_new = factorial_ids(**new_coordinates)
        only_existing = factorial_ids(**existing_coordinates)
        assert expected < only_new
        assert expected < only_existing
        run = ARMS[arm]

        assert _ids(await run(store, new_call)) == only_new
        assert _ids(await run(store, existing_call)) == only_existing
        assert _ids(await run(store, {**new_call, **existing_call})) == expected

    async def test_every_filter_at_once(self, store: SqliteEngravaCore, arm: str) -> None:
        call: dict[str, Any] = {}
        coordinates: dict[str, str] = {}
        for new_call, new_coordinates in NEW.values():
            call.update(new_call)
            coordinates.update(new_coordinates)
        for existing_call, existing_coordinates in EXISTING.values():
            call.update(existing_call)
            coordinates.update(existing_coordinates)
        expected = factorial_ids(**coordinates)
        assert len(expected) == 1

        assert _ids(await ARMS[arm](store, call)) == expected

    async def test_none_gives_the_same_results_as_omitting_the_arguments(
        self, store: SqliteEngravaCore, arm: str
    ) -> None:
        run = ARMS[arm]

        baseline = await run(store, {})
        explicit = await run(
            store,
            {"valid_time": None, "thought_visibility": None, "exclude_thought_visibility": None},
        )

        assert explicit.results == baseline.results
        assert explicit.backends_used == baseline.backends_used
        assert _ids(baseline) == factorial_ids()


class TestValidation:
    """An unknown visibility string is a caller error, raised before any query."""

    @pytest.fixture
    def no_query(self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch) -> None:
        async def refuse(*_args: object, **_kwargs: object) -> object:
            msg = "a query ran before the argument was refused"
            raise AssertionError(msg)

        monkeypatch.setattr(store._db, "execute", refuse)

    @pytest.mark.parametrize("argument", ["thought_visibility", "exclude_thought_visibility"])
    @pytest.mark.parametrize("bad", ["secret", "PUBLIC", "", " public", 5])
    @pytest.mark.parametrize("entry", ["search_hybrid", "recall"])
    async def test_an_unknown_value_raises_value_error(
        self,
        store: SqliteEngravaCore,
        no_query: None,
        entry: str,
        bad: object,
        argument: str,
    ) -> None:
        search = store.recall if entry == "recall" else store.search_hybrid
        call: dict[str, Any] = {argument: bad}

        with pytest.raises(ValueError, match=argument):
            await search("factorial", **call)

    async def test_a_member_and_its_string_select_the_same_rows(
        self, store: SqliteEngravaCore
    ) -> None:
        for member in ThoughtVisibility:
            by_member = await store.search_hybrid(
                "factorial", top_k=TOP_K, thought_visibility=member
            )
            by_string = await store.search_hybrid(
                "factorial", top_k=TOP_K, thought_visibility=member.value
            )

            assert by_member.results == by_string.results
            assert _ids(by_member) == factorial_ids(visibility=member.value)

    async def test_a_valid_value_no_row_holds_matches_nothing(
        self, store: SqliteEngravaCore
    ) -> None:
        result = await store.search_hybrid(
            "factorial", top_k=TOP_K, thought_visibility=ThoughtVisibility.SELECTIVE
        )

        assert result.results == []


KEYWORDS = ("valid_time", "thought_visibility", "exclude_thought_visibility")
ANNOTATIONS = {
    "valid_time": "ValidTime | None",
    "thought_visibility": "ThoughtVisibility | str | None",
    "exclude_thought_visibility": "ThoughtVisibility | str | None",
}


class TestParity:
    """The store, the read protocol, the beyond-protocol slice and the view agree."""

    @pytest.mark.parametrize(
        "method",
        [
            SqliteEngravaCore.search_hybrid,
            ReadOnlyEngrava.search_hybrid,
            EngravaReadProtocol.search_hybrid,
            _StoreReadsBeyondTheProtocol.search_hybrid,
            SqliteEngravaCore.recall,
            ReadOnlyEngrava.recall,
            EngravaReadProtocol.recall,
        ],
        ids=lambda method: method.__qualname__,
    )
    def test_each_declaration_has_the_three_keywords(self, method: Callable[..., object]) -> None:
        parameters = inspect.signature(method).parameters

        for keyword in KEYWORDS:
            assert parameters[keyword].kind is inspect.Parameter.KEYWORD_ONLY, keyword
            assert parameters[keyword].default is None, keyword
            assert parameters[keyword].annotation == ANNOTATIONS[keyword], keyword

    def test_the_keywords_sit_in_the_same_order_everywhere(self) -> None:
        for name in ("search_hybrid", "recall"):
            orders = {
                owner.__name__: [
                    key
                    for key in inspect.signature(getattr(owner, name)).parameters
                    if key in KEYWORDS
                ]
                for owner in (SqliteEngravaCore, ReadOnlyEngrava, EngravaReadProtocol)
            }

            assert set(map(tuple, orders.values())) == {KEYWORDS}, (name, orders)

    async def test_recall_forwards_all_three_to_search_hybrid(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> HybridSearchResult:
            captured.update(kwargs)
            return HybridSearchResult(results=[], backends_used=frozenset())

        monkeypatch.setattr(store, "search_hybrid", spy)
        predicate = ValidTime.at(FACTORIAL_AT)

        await store.recall(
            "factorial",
            valid_time=predicate,
            thought_visibility="public",
            exclude_thought_visibility=ThoughtVisibility.PRIVATE,
        )

        assert captured["valid_time"] is predicate
        assert captured["thought_visibility"] == "public"
        assert captured["exclude_thought_visibility"] is ThoughtVisibility.PRIVATE

    @pytest.mark.parametrize("entry", ["search_hybrid", "recall"])
    async def test_the_view_forwards_the_three_keywords_by_name(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, entry: str
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> HybridSearchResult:
            captured.update(kwargs)
            return HybridSearchResult(results=[], backends_used=frozenset())

        monkeypatch.setattr(store, entry, spy)
        predicate = ValidTime.at(FACTORIAL_AT)

        await getattr(ReadOnlyEngrava(store), entry)(
            "factorial",
            valid_time=predicate,
            thought_visibility="public",
            exclude_thought_visibility="private",
        )

        assert captured["valid_time"] is predicate
        assert captured["thought_visibility"] == "public"
        assert captured["exclude_thought_visibility"] == "private"

    @pytest.mark.parametrize("entry", ["search_hybrid", "recall"])
    async def test_the_view_returns_what_the_store_returns(
        self, store: SqliteEngravaCore, entry: str
    ) -> None:
        call: dict[str, Any] = {
            "valid_time": ValidTime.at(FACTORIAL_AT),
            "thought_visibility": "public",
            "top_k": TOP_K,
        }

        direct = await getattr(store, entry)("factorial", **call)
        through_view = await getattr(ReadOnlyEngrava(store), entry)("factorial", **call)

        assert through_view.results == direct.results
        assert _ids(through_view) == factorial_ids(valid="in", visibility="public")
