"""``engrava recall`` says on stderr when it did not use vector search.

A successful ``recall`` prints one ``Note:`` line per notice the search raised: that no
embedding provider is configured, or that the vector arm found nothing because the store
holds no embedding at all. stdout, the
``--json`` payload and the exit code never change; a failed ``recall`` prints neither
note; the library's own ``UserWarning`` is not what the command prints.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import warnings
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import CallbackProvider, SqliteEngravaCore
from engrava.cli import memory_commands
from engrava.cli.main import cli
from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.core._search_notices import NoticeId
from tests._recall_note_text import N1_LINE, N2_LINE
from tests._search_notice_support import NO_EMBEDDINGS, open_store, reset_flags
from tests._search_notice_support import provider as library_provider
from tests.test_schema_version_gate import _behind_db, _head_db

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from click.testing import Result

    from engrava.cli.config import EngravaCLIConfig
    from engrava.cli.store_resolution import ResolvedStore

_LIBRARY_N1_START = "Vector search was skipped"
_LIBRARY_N2_START = "Vector search returned no matches"

#: stdout of ``recall launch`` on :func:`_library_db`, as it was before the notes existed.
_TABLE = (
    b"thought_id  score               essence                            \n"
    b"----------  ------------------  -----------------------------------\n"
    b"t-1         0.5142857142857143  The launch is scheduled for Tuesday\n"
)
#: The CSV header ends in CRLF, as the csv writer makes it, at the base and now.
_CSV = b"thought_id,score,essence\r\nt-1,0.5142857142857143,The launch is scheduled for Tuesday\n"
_FORMAT_JSON = (
    b'[\n  {\n    "thought_id": "t-1",\n    "score": 0.5142857142857143,\n'
    b'    "essence": "The launch is scheduled for Tuesday"\n  }\n]\n'
)
_LOCAL_JSON = (
    b'{"schema": "engrava.cli.recall.v1", "query": "launch", "top_k": 10, '
    b'"backends_used": ["fts5", "priority"], "results": [{"thought_id": "t-1", '
    b'"score": 0.5142857142857143, "essence": "The launch is scheduled for Tuesday"}]}\n'
)

_DIM = 8


def _embed(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [(digest[i] + 1) / 256.0 for i in range(_DIM)]


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("ENGRAVA_DB", raising=False)
    monkeypatch.delenv("ENGRAVA_CONFIG", raising=False)
    reset_flags()
    yield
    reset_flags()


def _thought(thought_id: str, text: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=text,
        content=text,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=ThoughtVisibility.SELECTIVE,
    )


def _library_db(path: Path) -> Path:
    """A database with two fixed-id thoughts and no embedding."""

    async def build() -> None:
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        await store.ensure_schema()
        await store.create_thought(_thought("t-1", "The launch is scheduled for Tuesday"))
        await store.create_thought(_thought("t-2", "Dinner reservation is on Friday"))
        await conn.commit()
        await conn.close()

    asyncio.run(build())
    return path


def _invoke(*args: str) -> tuple[Result, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = CliRunner().invoke(cli, list(args))
    return result, caught


def _invoke_rendered(*args: str) -> Result:
    """Run the CLI with warnings written where Python writes them: to the command's stderr."""

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        *_: object,
        **__: object,
    ) -> None:
        sys.stderr.write(warnings.formatwarning(message, category, filename, lineno))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = show
        return CliRunner().invoke(cli, list(args))


def _library_notices(caught: list[warnings.WarningMessage]) -> list[str]:
    """The library notices recorded, as ``"N1"`` (provider missing) and ``"N2"`` (no embeddings)."""
    labels = {_LIBRARY_N1_START: "N1", _LIBRARY_N2_START: "N2"}
    return [labels[start] for w in caught for start in labels if str(w.message).startswith(start)]


class TestTheProviderMissingNote:
    def test_it_prints_exactly_the_n1_line_and_no_library_text(self, tmp_path: Path) -> None:
        db = _library_db(tmp_path / "plain.db")

        result, caught = _invoke("--db", str(db), "recall", "launch")

        assert result.exit_code == 0, result.output
        assert result.stderr == N1_LINE + "\n"
        assert _library_notices(caught) == []

    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            (["recall", "launch"], _TABLE),
            (["--format", "csv", "recall", "launch"], _CSV),
            (["--format", "json", "recall", "launch"], _FORMAT_JSON),
            (["recall", "launch", "--json"], _LOCAL_JSON),
        ],
        ids=["table", "csv", "global-json", "local-json"],
    )
    def test_stdout_and_exit_code_are_what_they_were_before_the_note(
        self, tmp_path: Path, args: list[str], expected: bytes
    ) -> None:
        db = _library_db(tmp_path / "plain.db")

        result, _caught = _invoke("--db", str(db), *args)

        assert (result.exit_code, result.stdout_bytes) == (0, expected)

    @pytest.mark.parametrize(
        "args",
        [
            ["recall", "launch"],
            ["--format", "csv", "recall", "launch"],
            ["--format", "json", "recall", "launch"],
            ["recall", "launch", "--json"],
        ],
        ids=["table", "csv", "global-json", "local-json"],
    )
    def test_stderr_is_exactly_the_note_in_every_format(
        self, tmp_path: Path, args: list[str]
    ) -> None:
        db = _library_db(tmp_path / "plain.db")

        result, caught = _invoke("--db", str(db), *args)

        assert result.stderr_bytes == (N1_LINE + "\n").encode()
        assert _library_notices(caught) == []

    def test_the_note_comes_after_the_schema_warning_on_a_behind_schema_read(
        self, tmp_path: Path
    ) -> None:
        db = _behind_db(tmp_path)

        result, _caught = _invoke("--db", str(db), "recall", "c")

        assert result.exit_code == 0, result.output
        lines = result.stderr.splitlines()
        assert lines[-1] == N1_LINE
        assert len(lines) >= 2
        assert "migrate" in " ".join(lines[:-1])

    def test_a_head_schema_database_through_the_default_path_gets_the_note_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _head_db(tmp_path, name="engrava.db")

        result, _caught = _invoke("recall", "essence")

        assert result.stderr == N1_LINE + "\n"

    def test_it_is_one_ascii_line_that_ends_with_the_link_and_has_no_hide_instruction(self) -> None:
        assert "\n" not in N1_LINE
        assert N1_LINE.isascii()
        assert N1_LINE.strip() == N1_LINE
        assert N1_LINE.endswith("https://docs.engrava.ai/guides/embeddings/")
        lowered = N1_LINE.lower()
        assert "hide" not in lowered
        assert "default_vector_weight" not in lowered
        assert "engrava.yaml" not in lowered
        assert memory_commands._RECALL_NOTES[NoticeId.PROVIDER_MISSING] == N1_LINE

    def test_the_documented_remedy_silences_it(self, tmp_path: Path) -> None:
        db = _head_db(tmp_path)
        config = tmp_path / "engrava.yaml"
        config.write_text(
            f"database:\n  path: {db}\nsearch:\n  default_vector_weight: 0\n", encoding="utf-8"
        )

        result, caught = _invoke("--config", str(config), "recall", "essence")

        assert result.exit_code == 0, result.output
        assert result.stderr == ""
        assert _library_notices(caught) == []

    def test_a_config_over_a_behind_schema_database_is_still_refused(self, tmp_path: Path) -> None:
        db = _behind_db(tmp_path)
        config = tmp_path / "engrava.yaml"
        config.write_text(
            f"database:\n  path: {db}\nsearch:\n  default_vector_weight: 0\n", encoding="utf-8"
        )

        result, _caught = _invoke("--config", str(config), "recall", "c")

        assert result.exit_code == 1
        assert result.stdout == ""
        assert "Note:" not in result.stderr

    def test_two_processes_each_print_the_note(self, tmp_path: Path) -> None:
        db = _library_db(tmp_path / "plain.db")
        env = {k: v for k, v in os.environ.items() if not k.startswith("ENGRAVA_")}
        program = "from engrava.cli.main import cli; cli()"

        runs = [
            subprocess.run(  # noqa: S603 -- fixed argv built from this interpreter
                [sys.executable, "-c", program, "--db", str(db), "recall", "launch"],
                capture_output=True,
                text=True,
                env=env,
                cwd=tmp_path,
                check=False,
            )
            for _ in range(2)
        ]

        assert [run.returncode for run in runs] == [0, 0]
        assert [run.stderr for run in runs] == [N1_LINE + "\n", N1_LINE + "\n"]
        assert [run.stdout.encode() for run in runs] == [_TABLE, _TABLE]

    def test_other_commands_never_note(self, tmp_path: Path) -> None:
        db = tmp_path / "other.db"
        runner = CliRunner()

        first = runner.invoke(cli, ["--db", str(db), "remember", "alpha"])
        second = runner.invoke(cli, ["--db", str(db), "remember", "beta"])
        link = runner.invoke(
            cli,
            [
                "--db",
                str(db),
                "link",
                first.stdout.strip(),
                second.stdout.strip(),
                "--type",
                "ASSOCIATED",
            ],
        )
        query = runner.invoke(cli, ["--db", str(db), "query", "FIND thoughts"])

        for result in (first, second, link, query):
            assert result.exit_code == 0, result.output
            assert "Note:" not in result.stderr


def _patch_store(
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider: CallbackProvider | None,
    configure: Callable[[SqliteEngravaCore], None] | None = None,
    close_error: Exception | None = None,
) -> None:
    @contextlib.asynccontextmanager
    async def opened(
        resolved: ResolvedStore, cfg: EngravaCLIConfig, *, create: bool, command: str
    ) -> AsyncIterator[SqliteEngravaCore]:
        del cfg, create, command
        conn = await aiosqlite.connect(resolved.db_path)
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn, embedding_provider=provider, auto_embed=False)
        if configure is not None:
            configure(store)
        try:
            yield store
        finally:
            await conn.close()
        if close_error is not None:
            raise close_error

    monkeypatch.setattr(memory_commands, "_opened_full_store", opened)


def _provider() -> CallbackProvider:
    return CallbackProvider(callback=_embed, dimension=_DIM, model_name="cli-notes-model")


class TestTheNoEmbeddingsNote:
    def test_it_prints_exactly_the_n2_line_and_the_vector_arm_ran(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")
        _patch_store(monkeypatch, provider=_provider())

        result, caught = _invoke("--db", str(db), "recall", "launch", "--json")

        assert result.exit_code == 0, result.output
        assert result.stderr == N2_LINE + "\n"
        assert "vector" in json.loads(result.stdout)["backends_used"]
        assert _library_notices(caught) == []

    def test_a_library_notice_earlier_in_the_process_does_not_stop_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")
        _patch_store(monkeypatch, provider=_provider())

        async def library_recall() -> list[warnings.WarningMessage]:
            async with open_store(provider=library_provider()) as store:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    await store.recall("alpha")
                return caught

        earlier = asyncio.run(library_recall())
        assert [str(w.message) for w in earlier] == [NO_EMBEDDINGS]

        result, _caught = _invoke("--db", str(db), "recall", "launch")

        assert result.stderr == N2_LINE + "\n"

    def test_a_nested_search_on_another_store_gets_its_own_warning_and_adds_no_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")
        other = _library_db(tmp_path / "other.db")

        class _NestingProvider(CallbackProvider):
            async def embed(self, text: str) -> list[float]:
                conn = await aiosqlite.connect(other)
                conn.row_factory = aiosqlite.Row
                try:
                    await SqliteEngravaCore(conn).search_hybrid("launch")
                finally:
                    await conn.close()
                return await super().embed(text)

        _patch_store(
            monkeypatch,
            provider=_NestingProvider(callback=_embed, dimension=_DIM, model_name="nesting"),
        )

        result, caught = _invoke("--db", str(db), "recall", "launch")

        assert result.stderr == N2_LINE + "\n"
        assert _library_notices(caught) == ["N1"]

    def test_a_child_task_started_inside_recall_gets_its_own_warning_and_adds_no_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")
        other = _library_db(tmp_path / "other.db")

        async def child() -> None:
            conn = await aiosqlite.connect(other)
            conn.row_factory = aiosqlite.Row
            try:
                await SqliteEngravaCore(conn).search_hybrid("launch")
            finally:
                await conn.close()

        class _SpawningProvider(CallbackProvider):
            async def embed(self, text: str) -> list[float]:
                await asyncio.create_task(child())
                return await super().embed(text)

        _patch_store(
            monkeypatch,
            provider=_SpawningProvider(callback=_embed, dimension=_DIM, model_name="spawning"),
        )

        result, caught = _invoke("--db", str(db), "recall", "launch")

        assert result.stderr == N2_LINE + "\n"
        assert _library_notices(caught) == ["N1"]


class TestAFailedRecallPrintsNoNote:
    def test_an_unrelated_warning_then_a_failure_leaves_the_error_object_last(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")

        def configure(store: SqliteEngravaCore) -> None:
            real = store.recall

            async def recall(*args: object, **kwargs: object) -> object:
                await real(*args, **kwargs)  # type: ignore[arg-type]  # a test double
                warnings.warn("an unrelated warning", UserWarning, stacklevel=1)
                msg = "injected failure after the search"
                raise RuntimeError(msg)

            store.recall = recall  # type: ignore[method-assign,assignment]

        _patch_store(monkeypatch, provider=None, configure=configure)

        result = _invoke_rendered("--db", str(db), "recall", "launch", "--json")

        assert result.exit_code == 1
        assert "an unrelated warning" in result.stderr
        assert "Note:" not in result.stderr
        assert json.loads(result.stderr.strip().splitlines()[-1])["error"] == "unexpected_error"

    def test_a_close_failure_after_stdout_leaves_the_error_object_last(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")
        _patch_store(monkeypatch, provider=None, close_error=RuntimeError("injected close failure"))

        result, _caught = _invoke("--db", str(db), "recall", "launch", "--json")

        assert result.exit_code == 1
        assert json.loads(result.stdout)["schema"] == "engrava.cli.recall.v1"
        assert result.output.index('"schema": "engrava.cli.recall.v1"') < result.output.index(
            '"error"'
        )
        assert "Note:" not in result.stderr
        assert json.loads(result.stderr.strip().splitlines()[-1])["error"] == "unexpected_error"

    def test_a_hydration_failure_prints_no_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")

        def configure(store: SqliteEngravaCore) -> None:
            async def broken(_thought_id: str) -> object:
                msg = "injected hydration failure"
                raise RuntimeError(msg)

            store.get_thought = broken  # type: ignore[method-assign,assignment]

        _patch_store(monkeypatch, provider=None, configure=configure)

        result, _caught = _invoke("--db", str(db), "recall", "launch")

        assert result.exit_code == 1
        assert "Note:" not in result.stderr

    def test_an_unrelated_library_warning_inside_recall_still_reaches_stderr_before_the_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = _library_db(tmp_path / "plain.db")

        def configure(store: SqliteEngravaCore) -> None:
            real = store.recall

            async def recall(*args: object, **kwargs: object) -> object:
                warnings.warn("an unrelated warning", UserWarning, stacklevel=1)
                return await real(*args, **kwargs)  # type: ignore[arg-type]  # a test double

            store.recall = recall  # type: ignore[method-assign,assignment]

        _patch_store(monkeypatch, provider=None, configure=configure)

        result = _invoke_rendered("--db", str(db), "recall", "launch")

        assert result.exit_code == 0, result.output
        assert result.stderr.count("UserWarning: an unrelated warning") == 1
        assert result.stderr.endswith(N1_LINE + "\n")
        warning_at = result.stderr.index("UserWarning: an unrelated warning")
        assert warning_at < result.stderr.index(N1_LINE)
