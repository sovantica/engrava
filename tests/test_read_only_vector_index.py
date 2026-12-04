"""A read-only open searches through the sqlite-vec index when the index is current.

The open binds the existing index when the store class and the database can tell whether it
is current, the table exists at the configured width and the extension loads. Each search then
checks the counts in its own statement and leaves a stale index for NumPy, so the store never
needs to write. Anything else about the index sends the read-only store to NumPy.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import open_read_only
from engrava.config import EngravaConfig
from engrava.infrastructure.sqlite import vector_sqlite_vec
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    DIM,
    MODEL,
    THRESHOLD,
    generations,
    needs_sqlite_vec,
    open_core,
    store_vectors,
    thought,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

CORPUS = {"t1": AXIS_X, "t2": AXIS_Y, "t3": AXIS_Z}


def _config(path: Path, *, backend: str = "sqlite-vec", dimension: int = DIM) -> EngravaConfig:
    return EngravaConfig(database_path=path, vector_backend=backend, embedding_dimension=dimension)


def _snapshot(path: Path) -> dict[str, object]:
    """What a fresh connection sees of every ordinary table, plus the stamp."""
    connection = sqlite3.connect(path)
    try:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        contents: dict[str, object] = {}
        for name in names:
            try:
                contents[name] = connection.execute(
                    f'SELECT * FROM "{name}" ORDER BY 1'  # noqa: S608 -- a name from sqlite_master
                ).fetchall()
            except sqlite3.OperationalError:
                contents[name] = None  # a virtual table whose module is not loaded here
        contents["user_version"] = connection.execute("PRAGMA user_version").fetchone()[0]
        return contents
    finally:
        connection.close()


@pytest.fixture
async def current(tmp_path: Path) -> Path:
    """A database written wholly through sqlite-vec: its index is current."""
    path = tmp_path / "current.db"
    store = await open_core(path)
    try:
        await store_vectors(store, CORPUS)
        changes, mirrored = await generations(store._db)
        assert changes == mirrored
    finally:
        await store.close()
    return path


def _record_texts(record: logging.LogRecord) -> list[str]:
    """Every text a record carries: its message, its template, each argument, its rendering."""
    args = record.args
    values = list(args.values()) if isinstance(args, dict) else list(args or ())
    return [
        record.getMessage(),
        str(record.msg),
        *(str(value) for value in values),
        logging.Formatter().format(record),
    ]


def _assert_no_record_names(caplog: pytest.LogCaptureFixture, *needles: str) -> None:
    """No record at INFO or above carries any of *needles* anywhere in what it holds."""
    for record in caplog.records:
        if record.levelno < logging.INFO:
            continue
        for text in _record_texts(record):
            for needle in needles:
                assert needle not in text, (needle, record.name, record.levelname, text)


def _assert_one_fallback_line(caplog: pytest.LogCaptureFixture, path: Path, reason: str) -> None:
    """The open logged one INFO line that gives *reason*, and nothing names the database."""
    lines = [r for r in caplog.records if "NumPy vector backend" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].levelno == logging.INFO
    assert lines[0].getMessage() == (
        f"Read-only open uses the NumPy vector backend, not the configured sqlite-vec index: "
        f"{reason}"
    )
    _assert_no_record_names(caplog, str(path), path.name)


async def _numpy_write(path: Path) -> None:
    """Re-embed a thought on the NumPy backend, which leaves the index behind."""
    store = await open_core(path, backend="numpy")
    try:
        await store.store_embedding("t1", AXIS_Z, model_name=MODEL)
        await store._db.commit()
    finally:
        await store.close()


class TestACurrentIndex:
    async def test_the_store_binds_the_index_and_searches_through_it(
        self, current: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_read_only(current, config=_config(current)) as view:
            backend = view._inner._vector_backend
            assert backend is not None
            assert backend.tracked is True
            numpy_searches = 0
            real_numpy = view._inner._retrieval._search_similar_numpy

            async def counting(*args: object, **kwargs: object) -> object:
                nonlocal numpy_searches
                numpy_searches += 1
                return await real_numpy(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(view._inner._retrieval, "_search_similar_numpy", counting)
            statements: list[str] = []
            await view._inner._db.set_trace_callback(statements.append)
            hits = {
                thought_id: await view.search_similar(vector, top_k=1)
                for thought_id, vector in CORPUS.items()
            }
            await view._inner._db.set_trace_callback(None)

        assert numpy_searches == 0
        assert any("MATCH" in s and "embedding_vec" in s for s in statements)
        for thought_id, found in hits.items():
            assert [hit[0] for hit in found] == [thought_id]

    async def test_the_results_equal_a_read_write_sqlite_vec_search(self, current: Path) -> None:
        query = [0.9, 0.3, 0.1]
        writer = await open_core(current)
        try:
            expected = await writer.search_similar(query, top_k=3, threshold=0.0)
        finally:
            await writer.close()

        async with open_read_only(current, config=_config(current)) as view:
            found = await view.search_similar(query, top_k=3, threshold=0.0)

        assert [hit[0] for hit in found] == [hit[0] for hit in expected]
        assert [hit[1] for hit in found] == pytest.approx([hit[1] for hit in expected])
        assert len(found) == 3

    async def test_the_open_and_the_searches_write_nothing(self, current: Path) -> None:
        before = _snapshot(current)

        async with open_read_only(current, config=_config(current)) as view:
            assert view._inner._vector_backend is not None
            for vector in CORPUS.values():
                await view.search_similar(vector, top_k=2)

        assert _snapshot(current) == before


class TestAStaleIndex:
    async def test_the_store_binds_it_and_every_search_answers_through_numpy(
        self, current: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _numpy_write(current)

        async with open_read_only(current, config=_config(current)) as view:
            assert view._inner._vector_backend is not None
            numpy_searches = 0
            real_numpy = view._inner._retrieval._search_similar_numpy

            async def counting(*args: object, **kwargs: object) -> object:
                nonlocal numpy_searches
                numpy_searches += 1
                return await real_numpy(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(view._inner._retrieval, "_search_similar_numpy", counting)
            old = await view.search_similar(AXIS_X, top_k=3, threshold=THRESHOLD)
            moved = await view.search_similar(AXIS_Z, top_k=3, threshold=THRESHOLD)

        assert numpy_searches == 2
        # t1 now carries the z vector, and t3 had it already.
        assert old == []
        assert sorted(hit[0] for hit in moved) == ["t1", "t3"]

    async def test_a_writer_that_catches_up_makes_the_next_search_use_the_index(
        self, current: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _numpy_write(current)
        async with open_read_only(current, config=_config(current)) as view:
            numpy_searches = 0
            real_numpy = view._inner._retrieval._search_similar_numpy

            async def counting(*args: object, **kwargs: object) -> object:
                nonlocal numpy_searches
                numpy_searches += 1
                return await real_numpy(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(view._inner._retrieval, "_search_similar_numpy", counting)
            await view.search_similar(AXIS_Z, top_k=3, threshold=THRESHOLD)
            assert numpy_searches == 1

            writer = await open_core(current)  # the open rebuilds the index
            await writer.close()

            found = await view.search_similar(AXIS_Z, top_k=3, threshold=THRESHOLD)

        assert numpy_searches == 1
        assert sorted(hit[0] for hit in found) == ["t1", "t3"]


class TestWhenTheIndexCannotBeBound:
    @staticmethod
    async def _expect_numpy(
        path: Path, config: EngravaConfig, caplog: pytest.LogCaptureFixture, reason: str
    ) -> None:
        before = _snapshot(path)
        with caplog.at_level(logging.INFO):
            async with open_read_only(path, config=config) as view:
                assert view._inner._vector_backend is None
                found = await view.search_similar(AXIS_X, top_k=3, threshold=THRESHOLD)
                assert [hit[0] for hit in found] == ["t1"]
        _assert_one_fallback_line(caplog, path, reason)
        assert _snapshot(path) == before

    async def test_the_table_is_missing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "numpy.db"
        store = await open_core(path, backend="numpy")
        try:
            await store_vectors(store, CORPUS)
        finally:
            await store.close()

        await self._expect_numpy(path, _config(path), caplog, "the database has no index")

    async def test_the_extension_is_unavailable(
        self, current: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def unavailable(_db: aiosqlite.Connection) -> bool:
            return False

        monkeypatch.setattr(vector_sqlite_vec, "load_sqlite_vec", unavailable)

        await self._expect_numpy(
            current, _config(current), caplog, "the sqlite-vec extension cannot be loaded"
        )

    async def test_the_dimension_differs(
        self, current: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        await self._expect_numpy(
            current, _config(current, dimension=DIM + 1), caplog, f"the index is not {DIM + 1} wide"
        )

    async def test_the_counters_are_missing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "no-counters.db"
        store = await open_core(path)
        try:
            await store_vectors(store, CORPUS)
            await store._db.execute(
                "DELETE FROM _metadata WHERE key IN ('embedding_generation', "
                "'vector_index_generation')"
            )
            await store._db.commit()
        finally:
            await store.close()

        await self._expect_numpy(
            path, _config(path), caplog, "the store cannot tell whether the index is current"
        )

    async def test_the_store_class_does_not_keep_the_index_current(
        self, current: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        class ForkStore(SqliteEngravaCore):
            _KEEPS_VECTOR_INDEX_CURRENT = False

        before = _snapshot(current)
        with caplog.at_level(logging.INFO):
            store = await ForkStore._build_configured_store(
                _config(current),
                current,
                read_only=True,
                embeddings=None,
                embedding_provider=None,
                cycle_provider=None,
                write_lock_acquire_timeout_seconds=5.0,
                close_timeout_seconds=5.0,
            )
        try:
            assert store._vector_backend is None
            found = await store.search_similar(AXIS_X, top_k=3, threshold=THRESHOLD)
            assert [hit[0] for hit in found] == ["t1"]
        finally:
            await store.close()
        _assert_one_fallback_line(
            caplog, current, "the store cannot tell whether the index is current"
        )
        assert _snapshot(current) == before

    async def test_the_database_was_busy_while_the_open_looked_for_the_index(
        self, current: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def busy(_self: SqliteEngravaCore, budget: object = None) -> bool:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = 5  # SQLITE_BUSY  # type: ignore[attr-defined]
            raise error

        monkeypatch.setattr(SqliteEngravaCore, "_tracks_vector_index_currency", busy)

        await self._expect_numpy(
            current,
            _config(current),
            caplog,
            "the database was busy while the open looked for the index",
        )

    async def test_a_numpy_configuration_logs_nothing_and_binds_nothing(
        self, current: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            async with open_read_only(current, config=_config(current, backend="numpy")) as view:
                assert view._inner._vector_backend is None
        assert not [r for r in caplog.records if "NumPy vector backend" in r.getMessage()]


#: A path inside the installation, which a failed extension load names in its own text.
EXTENSION_PATH = "/opt/engrava-test-install/sqlite_vec/vec0.so"
LOAD_ERROR_TEXT = f"{EXTENSION_PATH}: cannot open shared object file"


def _fail_the_load(monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]) -> None:
    def failing(_connection: sqlite3.Connection) -> None:
        raise error_type(LOAD_ERROR_TEXT)

    monkeypatch.setattr(vector_sqlite_vec, "_load_sqlite_vec_sync", failing)


def _assert_the_loader_logged_the_type_and_hid_the_text(
    caplog: pytest.LogCaptureFixture, error_type: type[Exception]
) -> None:
    """One WARNING names the exception type only; the text is in one DEBUG record."""
    loader = [r for r in caplog.records if r.name == vector_sqlite_vec.logger.name]
    warnings = [r for r in loader if r.levelno >= logging.INFO]
    assert [(r.levelno, r.getMessage()) for r in warnings] == [
        (
            logging.WARNING,
            f"Cannot load sqlite-vec extension ({error_type.__name__}); falling back to numpy",
        )
    ]
    details = [r for r in loader if r.levelno == logging.DEBUG and EXTENSION_PATH in r.getMessage()]
    assert len(details) == 1
    _assert_no_record_names(caplog, EXTENSION_PATH, "cannot open shared object file")


class TestAFailedExtensionLoad:
    @pytest.mark.parametrize("error_type", [sqlite3.OperationalError, OSError, AttributeError])
    async def test_a_read_only_open_names_no_path_at_info_or_above(
        self,
        current: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        error_type: type[Exception],
    ) -> None:
        _fail_the_load(monkeypatch, error_type)

        with caplog.at_level(logging.DEBUG):
            async with open_read_only(current, config=_config(current)) as view:
                assert view._inner._vector_backend is None
                found = await view.search_similar(AXIS_X, top_k=3, threshold=THRESHOLD)
                assert [hit[0] for hit in found] == ["t1"]

        _assert_the_loader_logged_the_type_and_hid_the_text(caplog, error_type)
        _assert_one_fallback_line(caplog, current, "the sqlite-vec extension cannot be loaded")

    @pytest.mark.parametrize("error_type", [sqlite3.OperationalError, OSError, AttributeError])
    async def test_a_read_write_open_logs_the_same_pair(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        error_type: type[Exception],
    ) -> None:
        _fail_the_load(monkeypatch, error_type)

        with caplog.at_level(logging.DEBUG):
            store = await open_core(tmp_path / "read-write.db")
        try:
            assert store._vector_backend is None
        finally:
            await store.close()

        _assert_the_loader_logged_the_type_and_hid_the_text(caplog, error_type)


class TestAnIndexDroppedUnderABoundStore:
    async def test_the_next_search_answers_through_numpy(self, current: Path) -> None:
        async with open_read_only(current, config=_config(current)) as view:
            assert view._inner._vector_backend is not None
            other = await aiosqlite.connect(str(current))
            try:
                assert await vector_sqlite_vec.load_sqlite_vec(other)
                await other.execute("DROP TABLE embedding_vec")
                await other.commit()
            finally:
                await other.close()

            found = await view.search_similar(AXIS_X, top_k=3, threshold=THRESHOLD)

        assert [hit[0] for hit in found] == ["t1"]


class TestTheThoughtsAStaleReaderCannotSee:
    async def test_a_thought_created_after_the_open_is_found(self, current: Path) -> None:
        async with open_read_only(current, config=_config(current)) as view:
            writer = await open_core(current)
            try:
                await writer.create_thought(thought("late"))
                await writer.store_embedding("late", [0.5, 0.5, 0.0], model_name=MODEL)
            finally:
                await writer.close()

            found = await view.search_similar([0.5, 0.5, 0.0], top_k=3, threshold=0.9)

        assert [hit[0] for hit in found] == ["late"]
