"""``engrava restore --re-embed`` keeps the sqlite-vec width the configuration declares.

A sqlite-vec index is built at ``extensions.vector.dimension``. The single-file restore
builds its store without a vector backend, so nothing compared a provider's vectors with
that width and a mismatch produced rows the server could not open. The restore now checks
the width twice: before any destructive work, when the provider declares its width, and per
vector inside the import transaction, for a provider that learns its width on its first call.
A service restore with ``--clear --re-embed`` builds its index from the replacement corpus,
inside the restore transaction, instead of from the old one when the store opens.

The restore also embeds each bounded batch with one provider call, in the batch's own order.

Providers here are fakes resolved in place of the configured one; nothing opens a socket.
The sqlite-vec cases need the ``sqlite-vec`` package and are skipped without it.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner, Result

from engrava import LifecycleStatus, Priority, SqliteEngravaCore, ThoughtRecord, ThoughtType
from engrava.cli import main as cli_main
from engrava.cli.main import cli
from engrava.domain.exceptions import EmbeddingDimensionUnknownError

if TYPE_CHECKING:
    from pathlib import Path

_TABLES = ("thought", "edge", "embedding", "action", "journal_entry", "_metadata")

try:
    import sqlite_vec  # type: ignore[import-not-found,unused-ignore]
except ImportError:  # pragma: no cover -- exercised only without the extra
    sqlite_vec = None

needs_sqlite_vec = pytest.mark.skipif(sqlite_vec is None, reason="sqlite-vec is not installed")


def _vector_for(text: str, width: int) -> list[float]:
    """Return a vector that tells its input apart: the text's byte sum, then zeros."""
    return [float(sum(text.encode("utf-8")) % 251 + 1)] + [0.0] * (width - 1)


class FakeProvider:
    """A text-sensitive provider that records every call and can misbehave on a script.

    Args:
        width: The width of the vectors it returns.
        lazy: When true, ``dimension`` raises until the first embedding was produced.
        role_aware: When true, it also has the role capability, which restore must prefer.
        widths: Per input position (counted over the whole run), the width to return instead.
        drop_last: When true, a batch answer is one vector short.
        declared: The ``dimension`` it reports once it has produced a vector, when that is not
            the width of the vectors it returns (an inconsistent provider).
    """

    model_name = "fake-model"

    def __init__(
        self,
        width: int,
        *,
        lazy: bool = False,
        role_aware: bool = False,
        widths: dict[int, int] | None = None,
        drop_last: bool = False,
        declared: int | None = None,
    ) -> None:
        self._width = width
        self._declared = declared
        self._lazy = lazy
        self._learned = not lazy
        self._widths = widths or {}
        self._drop_last = drop_last
        self.inputs: list[str] = []
        self.calls: list[tuple[str, int]] = []
        self.closed = False
        if role_aware:
            self.query_prefix = ""
            self.document_prefix = ""
            self.embed_query = self._embed_one
            self.embed_document = self._embed_one
            self.embed_query_batch = self.embed_batch
            self.embed_document_batch = self._document_batch

    @property
    def dimension(self) -> int:
        if not self._learned:
            msg = "the width is learned from the first embedding"
            raise EmbeddingDimensionUnknownError(msg)
        return self._declared if self._declared is not None else self._width

    def _make(self, text: str) -> list[float]:
        width = self._widths.get(len(self.inputs), self._width)
        self.inputs.append(text)
        return _vector_for(text, width)

    async def _embed_one(self, text: str) -> list[float]:
        self.calls.append(("embed", 1))
        vector = self._make(text)
        self._learned = True
        return vector

    async def embed(self, text: str) -> list[float]:
        return await self._embed_one(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(("embed_batch", len(texts)))
        vectors = [self._make(text) for text in texts]
        self._learned = True
        return vectors[:-1] if self._drop_last else vectors

    async def _document_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(("embed_document_batch", len(texts)))
        vectors = [self._make(text) for text in texts]
        self._learned = True
        return vectors[:-1] if self._drop_last else vectors

    async def aclose(self) -> None:
        self.closed = True


def _use_provider(monkeypatch: pytest.MonkeyPatch, provider: FakeProvider) -> None:
    """Resolve ``provider`` wherever a restore resolves the configured one."""
    monkeypatch.setattr(cli_main, "resolve_embedding_provider", lambda _config: provider)
    monkeypatch.setattr("engrava.config.resolve_embedding_provider", lambda _config: provider)


def _config(
    tmp_path: Path, *, backend: str = "sqlite-vec", dimension: int = 384, service: bool = False
) -> Path:
    path = tmp_path / "engrava.yaml"
    lines = [
        f"database:\n  path: {tmp_path / 'target.db'}",
        "embeddings:\n  provider: ollama",
        f"extensions:\n  vector:\n    backend: {backend}\n    dimension: {dimension}",
    ]
    if service:
        lines.append(f"services:\n  data_dir: {tmp_path / 'services'}\n  default_service: svc")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _thought_data(
    thought_id: str, content: str | None = None, essence: str | None = None
) -> dict[str, Any]:
    return {
        "thought_id": thought_id,
        "thought_type": "OBSERVATION",
        "essence": essence if essence is not None else f"essence of {thought_id}",
        "content": content if content is not None else f"content of {thought_id}",
        "priority": "P2",
    }


def _snapshot(tmp_path: Path, thoughts: list[dict[str, Any]]) -> Path:
    path = tmp_path / "snapshot.jsonl"
    path.write_text(
        "".join(json.dumps({"_type": "thought", "data": data}) + "\n" for data in thoughts),
        encoding="utf-8",
    )
    return path


def _text_of(data: dict[str, Any]) -> str:
    return f"{data['essence']}\n{data['content']}"


def _seed_store(db_path: Path, *, wide_embedding: int | None = None) -> None:
    """Journal a thought into ``db_path``; optionally give it an embedding of that width."""

    async def _go() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(conn, journal_enabled=True)
            await store.ensure_schema()
            await store.create_thought(
                ThoughtRecord(
                    thought_id="keep",
                    essence="kept essence",
                    content="kept content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
            )
            await conn.execute(
                "INSERT OR REPLACE INTO _metadata (key, value) VALUES ('restore_epoch', '5')"
            )
            if wide_embedding is not None:
                await conn.execute(
                    "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                    "dimension, vector_blob, created_at) VALUES "
                    "('old', 'THOUGHT', 'keep', 'old-model', ?, ?, '2026-01-01T00:00:00+00:00')",
                    (wide_embedding, struct.pack(f"<{wide_embedding}f", *([0.5] * wide_embedding))),
                )
                await conn.execute(
                    "INSERT OR REPLACE INTO _metadata (key, value) VALUES "
                    "('embedding_model_name', 'old-model'), ('embedding_dimension', ?)",
                    (str(wide_embedding),),
                )
            await conn.commit()
        finally:
            await conn.close()

    asyncio.run(_go())


def _state(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()  # noqa: S608
            for table in _TABLES
        }
    finally:
        conn.close()


def _embeddings(db_path: Path) -> list[tuple[str, int, tuple[float, ...]]]:
    """Return ``(owner, declared dimension, vector)`` of every embedding row."""
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT owner_id, dimension, vector_blob FROM embedding ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    return [(owner, dim, struct.unpack(f"<{len(blob) // 4}f", blob)) for owner, dim, blob in rows]


def _restore(tmp_path: Path, snapshot: Path, *flags: str, config: Path) -> Result:
    return CliRunner().invoke(
        cli,
        [
            "--db",
            str(tmp_path / "target.db"),
            "--config",
            str(config),
            "restore",
            "-i",
            str(snapshot),
            *flags,
        ],
    )


# ---------------------------------------------------------------------------
# The single-file restore against a 384-wide sqlite-vec configuration
# ---------------------------------------------------------------------------


@needs_sqlite_vec
def test_a_known_wrong_width_is_refused_before_anything_is_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider(768)
    _use_provider(monkeypatch, provider)
    target = tmp_path / "target.db"
    _seed_store(target)
    before = _state(target)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path))

    assert result.exit_code == 1, result.output
    assert "384" in result.output
    assert "768" in result.output
    assert provider.inputs == []
    assert provider.closed
    assert _state(target) == before


@needs_sqlite_vec
def test_an_empty_snapshot_is_refused_for_a_known_wrong_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider(768)
    _use_provider(monkeypatch, provider)
    target = tmp_path / "target.db"
    _seed_store(target)
    before = _state(target)
    snapshot = tmp_path / "empty.jsonl"
    snapshot.write_text("", encoding="utf-8")

    result = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path))

    assert result.exit_code == 1, result.output
    assert provider.calls == []
    assert provider.closed
    assert _state(target) == before


@needs_sqlite_vec
def test_a_lazy_wrong_width_is_refused_inside_the_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider(768, lazy=True)
    _use_provider(monkeypatch, provider)
    target = tmp_path / "target.db"
    _seed_store(target)
    before = _state(target)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path))

    assert result.exit_code == 1, result.output
    assert "vector dimension mismatch for thought 'a'" in result.output
    assert "store expects 384, got 768" in result.output
    assert "unexpected" not in result.output
    assert provider.closed
    assert _state(target) == before


@needs_sqlite_vec
def test_a_bad_width_late_in_a_batch_rolls_everything_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider(384, lazy=True, widths={2: 100})
    _use_provider(monkeypatch, provider)
    target = tmp_path / "target.db"
    _seed_store(target)
    before = _state(target)
    snapshot = _snapshot(tmp_path, [_thought_data(name) for name in ("a", "b", "c", "d")])

    result = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path))

    assert result.exit_code == 1, result.output
    assert "vector dimension mismatch for thought 'c'" in result.output
    assert _state(target) == before


@needs_sqlite_vec
@pytest.mark.parametrize("lazy", [False, True], ids=["known", "lazy"])
def test_the_configured_width_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lazy: bool
) -> None:
    provider = FakeProvider(384, lazy=lazy)
    _use_provider(monkeypatch, provider)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path))

    assert result.exit_code == 0, result.output
    assert [(owner, dim) for owner, dim, _ in _embeddings(tmp_path / "target.db")] == [
        ("a", 384),
        ("b", 384),
    ]


@needs_sqlite_vec
def test_a_changed_configured_width_rebuilds_the_index_at_the_new_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])
    _use_provider(monkeypatch, FakeProvider(384))
    first = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path))
    assert first.exit_code == 0, first.output
    _use_provider(monkeypatch, FakeProvider(768))

    second = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, dimension=768)
    )

    assert second.exit_code == 0, second.output
    assert {dim for _, dim, _ in _embeddings(tmp_path / "target.db")} == {768}

    async def _reopen() -> None:
        store = await SqliteEngravaCore.from_config(_config(tmp_path, dimension=768))
        await store.close()

    asyncio.run(_reopen())
    conn = sqlite3.connect(str(tmp_path / "target.db"))
    try:
        (declaration,) = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'embedding_vec'"
        ).fetchone()
    finally:
        conn.close()
    assert "float[768]" in declaration


def test_numpy_ignores_the_configured_width_and_checks_the_providers_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])
    config = _config(tmp_path, backend="numpy", dimension=384)
    _use_provider(monkeypatch, FakeProvider(768))

    restored = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=config)

    assert restored.exit_code == 0, restored.output
    assert {dim for _, dim, _ in _embeddings(tmp_path / "target.db")} == {768}

    _use_provider(monkeypatch, FakeProvider(768, widths={1: 100}))
    refused = _restore(tmp_path, snapshot, "--clear", "--re-embed", config=config)

    assert refused.exit_code == 1, refused.output
    assert "returned 100 dimensions; expected 768" in refused.output


# ---------------------------------------------------------------------------
# The service restore
# ---------------------------------------------------------------------------


def _service_db(tmp_path: Path) -> Path:
    return tmp_path / "services" / "svc.db"


def _seed_service(tmp_path: Path, *, wide_embedding: int | None = None) -> Path:
    path = _service_db(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _seed_store(path, wide_embedding=wide_embedding)
    return path


def _raw_vec_rows(db_path: Path) -> dict[int, bytes]:
    """Return ``embedding_vec`` as ``{rowid: vector bytes}``, read without reopening the store."""
    assert sqlite_vec is not None
    conn = sqlite3.connect(str(db_path))
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return dict(conn.execute("SELECT rowid, embedding FROM embedding_vec"))
    finally:
        conn.close()


def _embedding_rows(db_path: Path) -> dict[int, bytes]:
    """Return the canonical ``embedding`` rows as ``{rowid: vector_blob}``."""
    conn = sqlite3.connect(str(db_path))
    try:
        return dict(conn.execute("SELECT rowid, vector_blob FROM embedding"))
    finally:
        conn.close()


@needs_sqlite_vec
def test_a_service_refuses_a_known_wrong_width_through_its_opener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_provider(monkeypatch, FakeProvider(768))
    seeded = _seed_service(tmp_path)
    before = _state(seeded)
    snapshot = _snapshot(tmp_path, [_thought_data("a")])

    result = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, service=True)
    )

    assert result.exit_code == 1, result.output
    assert "384" in result.output
    assert "768" in result.output
    assert _state(seeded) == before


@needs_sqlite_vec
def test_a_service_refuses_a_lazy_wrong_width_and_names_the_thought(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_provider(monkeypatch, FakeProvider(768, lazy=True))
    seeded = _seed_service(tmp_path)
    before = _state(seeded)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, service=True)
    )

    assert result.exit_code == 1, result.output
    assert "vector dimension mismatch for thought 'a'" in result.output
    assert _state(seeded) == before


@needs_sqlite_vec
def test_a_service_over_an_old_corpus_of_another_width_gets_the_new_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_provider(monkeypatch, FakeProvider(384))
    seeded = _seed_service(tmp_path, wide_embedding=768)
    a, b = _thought_data("a"), _thought_data("b")
    snapshot = _snapshot(tmp_path, [a, b])

    result = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, service=True)
    )

    assert result.exit_code == 0, result.output
    assert [(owner, dim) for owner, dim, _ in _embeddings(seeded)] == [("a", 384), ("b", 384)]
    # Read before the service is reopened: a normal open could build a missing index. The index
    # holds exactly the replacement vectors, rowid for rowid.
    expected = {
        row: struct.pack("<384f", *_vector_for(_text_of(data), 384))
        for row, data in zip(sorted(_embedding_rows(seeded)), (a, b), strict=True)
    }
    assert _embedding_rows(seeded) == expected
    assert _raw_vec_rows(seeded) == expected


@needs_sqlite_vec
def test_a_failed_index_build_rolls_the_whole_service_restore_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider(8193)
    _use_provider(monkeypatch, provider)
    seeded = _seed_service(tmp_path, wide_embedding=3)
    before = _state(seeded)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(
        tmp_path,
        snapshot,
        "--clear",
        "--re-embed",
        config=_config(tmp_path, dimension=8193, service=True),
    )

    assert result.exit_code == 1, result.output
    assert "Restored" not in result.output
    # The index build failed on the rejected width, not an earlier provider-width check.
    assert "vec0 constructor error" in result.output
    assert "8193" in result.output
    # The replacement batch ran: the opener's own index build did not refuse it first.
    assert len(provider.inputs) == 2
    assert _state(seeded) == before


# ---------------------------------------------------------------------------
# One provider call per bounded batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role_aware", [False, True], ids=["plain", "role-aware"])
def test_each_batch_is_one_provider_call_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role_aware: bool
) -> None:
    provider = FakeProvider(4, role_aware=role_aware)
    _use_provider(monkeypatch, provider)
    monkeypatch.setattr(cli_main, "_REEMBED_BATCH_SIZE", 2)
    # "same" is a prefix of "same and more": inputs that overlap must still pair one to one.
    contents = {"a": "same", "b": "same and more", "c": "other", "d": "same", "e": "last"}
    thoughts = [_thought_data(name, content) for name, content in contents.items()]
    # A thought whose own essence is a prefix of its content: restore keeps its own input
    # rule, essence + newline + content, and does not apply bulk_store's prefix rule.
    thoughts[1] = _thought_data("b", "same and more", essence="same")
    snapshot = _snapshot(tmp_path, thoughts)

    result = _restore(
        tmp_path,
        snapshot,
        "--re-embed",
        config=_config(tmp_path, backend="numpy"),
    )

    assert result.exit_code == 0, result.output
    method = "embed_document_batch" if role_aware else "embed_batch"
    assert provider.calls == [(method, 2), (method, 2), (method, 1)]
    assert provider.inputs == [_text_of(data) for data in thoughts]
    assert provider.inputs[1] == "same\nsame and more"
    stored = {owner: vector for owner, _, vector in _embeddings(tmp_path / "target.db")}
    assert stored == {
        data["thought_id"]: tuple(_vector_for(_text_of(data), 4)) for data in thoughts
    }


def test_a_repeated_id_in_one_batch_keeps_the_per_occurrence_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider(4)
    _use_provider(monkeypatch, provider)
    first = _thought_data("A", "first text")
    second = _thought_data("A", "second text")
    snapshot = _snapshot(tmp_path, [first, _thought_data("B"), second])

    result = _restore(tmp_path, snapshot, "--re-embed", config=_config(tmp_path, backend="numpy"))

    assert result.exit_code == 0, result.output
    # The thought is read when the batch is embedded, so both occurrences carry the latest text.
    assert provider.inputs == [_text_of(second), _text_of(_thought_data("B")), _text_of(second)]
    assert provider.calls == [("embed_batch", 3)]
    text_b = _text_of(_thought_data("B"))
    assert [(owner, vector) for owner, _, vector in _embeddings(tmp_path / "target.db")] == [
        ("A", tuple(_vector_for(_text_of(second), 4))),
        ("B", tuple(_vector_for(text_b, 4))),
        ("A", tuple(_vector_for(_text_of(second), 4))),
    ]


def test_a_wrong_count_from_the_provider_rolls_the_restore_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_provider(monkeypatch, FakeProvider(4, drop_last=True))
    target = tmp_path / "target.db"
    _seed_store(target)
    before = _state(target)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, backend="numpy")
    )

    assert result.exit_code == 1, result.output
    assert "unexpected" not in result.output
    assert _state(target) == before


@pytest.mark.parametrize("service", [False, True], ids=["single-file", "service"])
@needs_sqlite_vec
def test_a_provider_that_declares_another_width_than_it_returns_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: bool
) -> None:
    """Vectors match the configured 384, but the provider declares 768 once it has learned it.

    The identity stamped into ``_metadata`` would then say 768 over 384-wide rows.
    """
    _use_provider(monkeypatch, FakeProvider(384, lazy=True, declared=768))
    target = _seed_service(tmp_path) if service else tmp_path / "target.db"
    if not service:
        _seed_store(target)
    before = _state(target)
    snapshot = _snapshot(tmp_path, [_thought_data("a"), _thought_data("b")])

    result = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, service=service)
    )

    assert result.exit_code == 1, result.output
    assert "returned 384 dimensions; expected 768" in result.output
    assert _state(target) == before


@needs_sqlite_vec
def test_a_service_needs_a_usable_sqlite_vec_before_it_clears_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With sqlite-vec unloadable there is no index to build: refused, nothing replaced."""

    async def _not_loaded(_db: object) -> bool:
        return False

    monkeypatch.setattr(
        "engrava.infrastructure.sqlite.vector_sqlite_vec.load_sqlite_vec", _not_loaded
    )
    provider = FakeProvider(384)
    _use_provider(monkeypatch, provider)
    seeded = _seed_service(tmp_path, wide_embedding=3)
    before = _state(seeded)
    snapshot = _snapshot(tmp_path, [_thought_data("a")])

    result = _restore(
        tmp_path, snapshot, "--clear", "--re-embed", config=_config(tmp_path, service=True)
    )

    assert result.exit_code == 1, result.output
    assert "engrava[vec]" in result.output
    assert provider.inputs == []
    assert _state(seeded) == before
