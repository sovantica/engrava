"""The text and the type name of an exception a provider, a hook or a judge raised are read safely.

Where engrava puts the exception that caller code raised into its own message (the auto-embed
failure under ``require_embedding``, the benchmark's LLM judge error) the text is read through
the guarded reader: an exception whose ``__str__`` raises gives a fixed placeholder, so engrava's
error is the one that propagates.

Where it records or logs only the exception's *type name* (the backfill's per-thought outcome, the
auto-embed warning, the two dreaming rollback records) the name is read through the guarded type
name reader. A class whose metaclass makes ``__name__`` raise is recorded as
``<type name unavailable>`` and the call goes on as it does for an ordinary failure; a class whose
``__name__`` is a ``str`` subclass is recorded as an exact ``str``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import CorruptRecordError, EmbeddingGenerationError, SqliteEngravaCore
from engrava.benchmarks.longmemeval.evaluate import LLMJudgeError, evaluate_llm
from tests._embedding_coverage_support import ScriptedProvider, make_thought, open_core
from tests._hostile_exception_names import NAMES, Ordinary, armed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava.domain.models.embedding import EmbeddingRecord


class _StrRaises(Exception):  # noqa: N818 -- a test double
    """An exception whose ``__str__`` and ``__repr__`` raise."""

    def __str__(self) -> str:
        msg = "str exploded"
        raise RuntimeError(msg)

    def __repr__(self) -> str:
        msg = "repr exploded"
        raise RuntimeError(msg)


class _StrRaisesCorrupt(Exception):  # noqa: N818 -- a test double
    """An exception whose ``__str__`` raises ``CorruptRecordError``."""

    def __str__(self) -> str:
        kind = "thought"
        raise CorruptRecordError(kind, "t-1")


class _RaisingProvider(ScriptedProvider):
    """A provider whose every call raises *error*."""

    def __init__(self, error: BaseException | None = None) -> None:
        super().__init__()
        self.error = error

    async def embed(self, text: str) -> list[float]:
        if self.error is not None:
            raise self.error
        return await super().embed(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self.error is not None:
            raise self.error
        return await super().embed_batch(texts)


@pytest.fixture
async def closing() -> AsyncIterator[list[SqliteEngravaCore]]:
    stores: list[SqliteEngravaCore] = []
    try:
        yield stores
    finally:
        for store in stores:
            await store.close()


def _assert_exact_str(value: object, expected: str) -> None:
    assert type(value) is str
    assert value == expected


# ---------------------------------------------------------------------------
# The auto-embed failure under require_embedding (the provider's text)
# ---------------------------------------------------------------------------


async def _auto_embed_store(
    path: Path, provider: ScriptedProvider, *, require_embedding: bool
) -> SqliteEngravaCore:
    db = await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(
        db,
        embedding_provider=provider,  # type: ignore[arg-type]  # a structural fake
        auto_embed=True,
        require_embedding=require_embedding,
    )
    store._owns_connection = True
    await store.ensure_schema()
    return store


class TestTheAutoEmbedFailureCarriesTheProvidersText:
    PREFIX = "Failed to auto-embed thought t-1: "

    async def test_an_ordinary_error_gives_its_text(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        error = Ordinary("provider said no")
        store = await _auto_embed_store(
            tmp_path / "a.db", _RaisingProvider(error), require_embedding=True
        )
        closing.append(store)

        with pytest.raises(EmbeddingGenerationError) as caught:
            await store.create_thought(make_thought("t-1"))

        assert str(caught.value).startswith(f"{self.PREFIX}provider said no. The embedding")
        assert caught.value.__cause__ is error

    async def test_an_error_whose_str_raises_still_gives_engravas_error(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        error = _StrRaises()
        store = await _auto_embed_store(
            tmp_path / "b.db", _RaisingProvider(error), require_embedding=True
        )
        closing.append(store)

        with pytest.raises(EmbeddingGenerationError) as caught:
            await store.create_thought(make_thought("t-1"))

        assert str(caught.value).startswith(f"{self.PREFIX}<str() raised>. The embedding")
        assert caught.value.__cause__ is error

    async def test_an_error_whose_str_raises_corrupt_record_error_propagates_it(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await _auto_embed_store(
            tmp_path / "c.db", _RaisingProvider(_StrRaisesCorrupt()), require_embedding=True
        )
        closing.append(store)

        with pytest.raises(CorruptRecordError):
            await store.create_thought(make_thought("t-1"))


# ---------------------------------------------------------------------------
# The benchmark's LLM judge (the judge's description)
# ---------------------------------------------------------------------------


class _Judge:
    def __init__(self, error: BaseException) -> None:
        self._error = error

    async def judge(self, *, system: str, user: str) -> str:
        del system, user
        raise self._error


async def _judged(error: BaseException) -> None:
    await evaluate_llm("answer", ["chunk"], "question?", judge=_Judge(error))


class TestTheJudgesErrorIsDescribedSafely:
    async def test_an_ordinary_error_is_named_and_quoted(self) -> None:
        with pytest.raises(LLMJudgeError) as caught:
            await _judged(RuntimeError("boom"))

        assert str(caught.value) == "LLM judge raised: RuntimeError: boom"

    async def test_an_error_whose_repr_and_str_raise_gives_the_placeholder(self) -> None:
        error = _StrRaises()
        with pytest.raises(LLMJudgeError) as caught:
            await _judged(error)

        assert str(caught.value) == "LLM judge raised: _StrRaises: <str() raised>"
        assert caught.value.__cause__ is error

    async def test_an_error_whose_str_raises_corrupt_record_error_propagates_it(self) -> None:
        with pytest.raises(CorruptRecordError):
            await _judged(_StrRaisesCorrupt())


# ---------------------------------------------------------------------------
# The backfill's per-thought outcome and its two warnings (the provider's and the store's)
# ---------------------------------------------------------------------------


class TestTheBackfillRecordsTheTypeName:
    @NAMES
    async def test_a_batch_the_provider_failed(
        self,
        tmp_path: Path,
        closing: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        error_type: type[Exception],
        expected: str,
    ) -> None:
        store = await open_core(
            tmp_path / "batch.db",
            _RaisingProvider(error_type("the batch failed")),
            auto_embed=False,
        )
        closing.append(store)
        await store.create_thought(make_thought("t-1"))

        with caplog.at_level(logging.WARNING), armed():
            result = await store.backfill_embeddings(batch_size=2)

        assert result.embedded == []
        assert result.failed == {"t-1": expected}
        _assert_exact_str(result.failed["t-1"], expected)
        [record] = [
            r for r in caplog.records if "the provider failed for a batch" in r.getMessage()
        ]
        _assert_exact_str(record.args[1], expected)  # type: ignore[index]

    @NAMES
    async def test_a_vector_the_store_refused(
        self,
        tmp_path: Path,
        closing: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
        *,
        error_type: type[Exception],
        expected: str,
    ) -> None:
        store = await open_core(tmp_path / "refused.db", _RaisingProvider(), auto_embed=False)
        closing.append(store)
        await store.create_thought(make_thought("t-1"))
        await store.create_thought(make_thought("t-2"))

        async def refuse(
            thought_id: str, vector: list[float], *, model_name: str = "default"
        ) -> EmbeddingRecord:
            msg = f"the store refused {thought_id}"
            raise error_type(msg)

        monkeypatch.setattr(store, "store_embedding", refuse)

        with caplog.at_level(logging.WARNING), armed():
            result = await store.backfill_embeddings(batch_size=2)

        assert result.failed == {"t-1": expected, "t-2": expected}
        for value in result.failed.values():
            _assert_exact_str(value, expected)
        refusals = [r for r in caplog.records if "the store refused the vector" in r.getMessage()]
        assert len(refusals) == 2
        for record in refusals:
            _assert_exact_str(record.args[1], expected)  # type: ignore[index]


# ---------------------------------------------------------------------------
# The auto-embed failure warning (the provider's type name), in both modes
# ---------------------------------------------------------------------------


class TestTheAutoEmbedWarningNamesTheType:
    @NAMES
    @pytest.mark.parametrize("require_embedding", [False, True])
    async def test_the_warning_carries_the_name_and_the_call_fails_as_it_always_did(
        self,
        tmp_path: Path,
        closing: list[SqliteEngravaCore],
        caplog: pytest.LogCaptureFixture,
        error_type: type[Exception],
        expected: str,
        *,
        require_embedding: bool,
    ) -> None:
        error = error_type("the provider failed")
        store = await _auto_embed_store(
            tmp_path / "warn.db", _RaisingProvider(error), require_embedding=require_embedding
        )
        closing.append(store)

        with caplog.at_level(logging.WARNING):
            if require_embedding:
                with pytest.raises(EmbeddingGenerationError) as caught, armed():
                    await store.create_thought(make_thought("t-1"))
                assert caught.value.__cause__ is error
            else:
                with pytest.raises(error_type) as plain, armed():
                    await store.create_thought(make_thought("t-1"))
                assert plain.value is error

        [record] = [r for r in caplog.records if r.getMessage().startswith("Auto-embed failed")]
        assert record.args is not None
        assert record.args[0] == "t-1"  # type: ignore[index]
        _assert_exact_str(record.args[1], expected)  # type: ignore[index]
