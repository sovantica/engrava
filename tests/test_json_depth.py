"""The nesting limit of the running SQLite is measured, and the partition key follows it.

The limit is the library's: 2000 levels before SQLite 3.42, 1000 since, and a build can
set its own. The store measures it once and hands it to the pure classifier, so the key of
a stored document and ``json_valid`` agree whichever SQLite runs the tests.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava.domain.scope import MALFORMED_SCOPE_KEY, scope_key_of_json, scope_key_of_value
from engrava.infrastructure.sqlite import engrava_core, json_depth
from engrava.infrastructure.sqlite.engrava_core import _scope_key_of_stored
from engrava.infrastructure.sqlite.json_depth import probe_json_max_depth, sqlite_json_max_depth
from tests._json_nesting_support import (
    SHAPES,
    nested_arrays,
    python_decodes,
    scope_a_where_decoded,
    with_siblings,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def _stubbed_json_valid(connection: sqlite3.Connection, limit: int) -> None:
    """Make ``connection``'s ``json_valid`` accept arrays nested up to ``limit`` levels."""

    def json_valid(document: str) -> int:
        return int(len(document) // 2 <= limit)

    connection.create_function("json_valid", 1, json_valid, deterministic=True)


def _sqlite_valid(document: str) -> bool:
    connection = sqlite3.connect(":memory:")
    try:
        return bool(connection.execute("SELECT json_valid(?)", (document,)).fetchone()[0])
    finally:
        connection.close()


class TestTheProbe:
    @pytest.mark.parametrize("limit", [1, 2, 17, 1000, 1500, 2000, 9999])
    def test_it_finds_the_limit_of_a_library_whatever_that_is(self, limit: int) -> None:
        """A connection whose ``json_valid`` stops at ``limit`` stands in for another SQLite."""
        connection = sqlite3.connect(":memory:")
        _stubbed_json_valid(connection, limit)

        assert probe_json_max_depth(connection) == limit

    def test_a_library_that_accepts_everything_is_reported_at_the_ceiling(self) -> None:
        connection = sqlite3.connect(":memory:")
        _stubbed_json_valid(connection, 10**9)

        assert probe_json_max_depth(connection, ceiling=64) == 64

    def test_a_library_without_json_is_refused(self) -> None:
        connection = sqlite3.connect(":memory:")
        _stubbed_json_valid(connection, 0)

        with pytest.raises(sqlite3.OperationalError, match="json_valid"):
            probe_json_max_depth(connection)

    def test_it_finds_the_limit_of_the_running_sqlite(self) -> None:
        limit = sqlite_json_max_depth()

        assert limit >= 1
        assert _sqlite_valid(nested_arrays(limit))
        assert not _sqlite_valid(nested_arrays(limit + 1))


class TestTheMeasurementIsKept:
    @pytest.fixture(autouse=True)
    def _fresh_cache(self) -> Iterator[None]:
        sqlite_json_max_depth.cache_clear()
        yield
        sqlite_json_max_depth.cache_clear()

    def test_it_is_measured_once_per_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[sqlite3.Connection] = []
        real = json_depth.probe_json_max_depth

        def counting(connection: sqlite3.Connection) -> int:
            calls.append(connection)
            return real(connection)

        monkeypatch.setattr(json_depth, "probe_json_max_depth", counting)

        first = sqlite_json_max_depth()
        second = sqlite_json_max_depth()

        assert first == second
        assert len(calls) == 1

    def test_the_throwaway_connection_is_closed_even_when_the_probe_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[sqlite3.Connection] = []

        def failing(connection: sqlite3.Connection) -> int:
            seen.append(connection)
            msg = "no json"
            raise sqlite3.OperationalError(msg)

        monkeypatch.setattr(json_depth, "probe_json_max_depth", failing)

        with pytest.raises(sqlite3.OperationalError, match="no json"):
            sqlite_json_max_depth()

        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            seen[0].execute("SELECT 1")


class TestThePartitionKeyAgreesWithJsonValid:
    """Around the measured limit, the key is malformed where ``json_valid`` says 0.

    Where it says 1 the key is malformed only for a document the interpreter cannot decode
    within its recursion limit (Python 3.11 near 1000 levels), so a document ``json_valid``
    accepts keeps its scope only where ``json.loads`` decodes it here.
    """

    @pytest.mark.parametrize("shape", sorted(SHAPES))
    @pytest.mark.parametrize("padded", [False, True], ids=["bare", "with-siblings"])
    @pytest.mark.parametrize("offset", [-1, 0, 1], ids=["limit-1", "limit", "limit+1"])
    def test_at_the_probed_limit(self, shape: str, padded: bool, offset: int) -> None:
        limit = sqlite_json_max_depth()
        depth = limit + offset
        document = with_siblings(SHAPES[shape], depth, limit) if padded else SHAPES[shape](depth)

        valid = _sqlite_valid(document)
        malformed = not valid or not python_decodes(document)

        assert valid == (offset <= 0)
        assert scope_key_of_json(document, max_depth=limit).is_malformed == malformed
        assert _scope_key_of_stored(document, codec="utf-8").is_malformed == malformed

    def test_a_stored_document_at_the_limit_keeps_its_scope(self) -> None:
        limit = sqlite_json_max_depth()
        at_the_limit = SHAPES["scope-beside-a-deep-key"](limit)
        one_too_deep = SHAPES["scope-beside-a-deep-key"](limit + 1)

        assert _scope_key_of_stored(at_the_limit, codec="utf-8") == scope_a_where_decoded(
            at_the_limit
        )
        assert _scope_key_of_stored(one_too_deep, codec="utf-8") == MALFORMED_SCOPE_KEY

    @pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
    def test_a_blob_in_a_utf16_database_follows_the_same_limit(self, codec: str) -> None:
        limit = sqlite_json_max_depth()
        at_the_limit = SHAPES["scope-beside-a-deep-key"](limit)
        one_too_deep = SHAPES["scope-beside-a-deep-key"](limit + 1)

        assert _scope_key_of_stored(at_the_limit.encode(codec), codec=codec) == (
            scope_a_where_decoded(at_the_limit)
        )
        assert _scope_key_of_stored(one_too_deep.encode(codec), codec=codec) == MALFORMED_SCOPE_KEY


class TestTheStoreUsesTheMeasuredLimit:
    @pytest.mark.parametrize("limit", [3, 1000, 1500, 2000])
    def test_a_stubbed_limit_moves_the_boundary(
        self, monkeypatch: pytest.MonkeyPatch, limit: int
    ) -> None:
        """Whatever the running SQLite is, a library that stops at ``limit`` moves the key's."""
        monkeypatch.setattr(engrava_core, "sqlite_json_max_depth", lambda: limit)
        shape = SHAPES["scope-beside-a-deep-key"]

        at_the_limit = shape(limit)

        within = _scope_key_of_stored(at_the_limit, codec="utf-8")
        past = _scope_key_of_stored(shape(limit + 1), codec="utf-8")

        assert within == scope_a_where_decoded(at_the_limit)
        assert past == MALFORMED_SCOPE_KEY

    @pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
    def test_a_utf16_blob_follows_a_stubbed_limit(
        self, monkeypatch: pytest.MonkeyPatch, codec: str
    ) -> None:
        """A limit shallow enough that every interpreter decodes the documents on both sides."""
        monkeypatch.setattr(engrava_core, "sqlite_json_max_depth", lambda: 3)
        shape = SHAPES["scope-beside-a-deep-key"]

        within = _scope_key_of_stored(shape(3).encode(codec), codec=codec)
        past = _scope_key_of_stored(shape(4).encode(codec), codec=codec)

        assert within == scope_key_of_value("a")
        assert past == MALFORMED_SCOPE_KEY
