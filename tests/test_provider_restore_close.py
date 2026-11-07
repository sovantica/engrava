"""``restore --re-embed`` closes the provider the CLI resolved for itself, on every exit.

The CLI has no store to close it, so ``restore`` closes it by the same bounded, shielded rule a
store uses, with the store's default bound: on success, on a failed import and when the close
raises, and it returns within about one bound when the close blocks. The provider is resolved
through ``resolve_embedding_provider`` in ``engrava.cli.main``, which these tests replace with a
spy over a real provider whose HTTP client talks to a ``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import (
    LifecycleStatus,
    OllamaProvider,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.main import cli
from tests._provider_close_support import (
    WITHIN_S,
    Http,
    Probe,
    record_provider_wait_timeouts,
    route_to_mock_transport,
)

if TYPE_CHECKING:
    from pathlib import Path

BOUND = 0.4
CLI_LOGGER = "engrava.cli.main"


@pytest.fixture(autouse=True)
def http(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Route every client a provider builds to a mock transport, and record each one."""
    monkeypatch.setattr("engrava.cli.main._CLOSE_TIMEOUT_SECONDS", BOUND)
    return route_to_mock_transport(monkeypatch)


def _snapshot(tmp_path: Path) -> Path:
    """Write a snapshot of a database that holds one thought."""
    source = tmp_path / "source.db"

    async def seed() -> None:
        conn = await aiosqlite.connect(str(source))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        await store.ensure_schema()
        await store.create_thought(
            ThoughtRecord(
                thought_id="t-1",
                essence="essence",
                content="content",
                thought_type=ThoughtType.OBSERVATION,
                source="test",
                lifecycle_status=LifecycleStatus.ACTIVE,
                priority=Priority.P2,
                created_cycle=1,
                updated_cycle=1,
            )
        )
        await conn.commit()
        await conn.close()

    asyncio.run(seed())
    snapshot = tmp_path / "snapshot.jsonl"
    result = CliRunner().invoke(cli, ["--db", str(source), "snapshot", "-o", str(snapshot)])
    assert result.exit_code == 0, result.output
    return snapshot


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "engrava.yaml"
    path.write_text(
        f"database:\n  path: {tmp_path / 'target.db'}\nembeddings:\n  provider: ollama\n",
        encoding="utf-8",
    )
    return path


def _resolver(
    monkeypatch: pytest.MonkeyPatch,
    *,
    failure: BaseException | None = None,
    block: bool = False,
) -> tuple[Probe, list[Any]]:
    """Replace the CLI's resolver with one that returns a provider with a probe on ``aclose``."""
    provider = OllamaProvider(dimension=3)
    probe = Probe(provider.aclose, failure=failure, block=block)
    provider.aclose = probe  # type: ignore[method-assign]
    resolved: list[Any] = []

    def resolve(config: Any) -> OllamaProvider:  # noqa: ANN401
        resolved.append(config)
        return provider

    monkeypatch.setattr("engrava.cli.main.resolve_embedding_provider", resolve)
    return probe, resolved


def _restore(tmp_path: Path, snapshot: Path, *flags: str) -> Any:  # noqa: ANN401
    arguments = [
        "--db",
        str(tmp_path / "target.db"),
        "--config",
        str(_config(tmp_path)),
        "restore",
        "-i",
        str(snapshot),
        *flags,
    ]
    return CliRunner().invoke(cli, arguments)


def test_restore_closes_the_provider_it_resolved(
    tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, resolved = _resolver(monkeypatch)

    result = _restore(tmp_path, _snapshot(tmp_path), "--re-embed")

    assert result.exit_code == 0, result.output
    assert len(resolved) == 1
    assert probe.calls == 1
    assert probe.finished is True
    assert http.requests
    assert http.clients[-1].is_closed is True


def test_restore_closes_the_provider_after_a_failed_import(
    tmp_path: Path, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, _ = _resolver(monkeypatch)
    snapshot = tmp_path / "bad.jsonl"
    snapshot.write_text("this is not a snapshot record\n", encoding="utf-8")

    result = _restore(tmp_path, snapshot, "--re-embed")

    assert result.exit_code != 0
    assert probe.calls == 1
    assert probe.finished is True


def test_restore_resolves_and_closes_nothing_without_re_embed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, resolved = _resolver(monkeypatch)

    result = _restore(tmp_path, _snapshot(tmp_path), "--skip-embeddings")

    assert result.exit_code == 0, result.output
    assert resolved == []
    assert probe.calls == 0


def test_a_failing_provider_close_does_not_fail_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=CLI_LOGGER)
    probe, _ = _resolver(monkeypatch, failure=RuntimeError("provider close failed"))

    result = _restore(tmp_path, _snapshot(tmp_path), "--re-embed")

    assert result.exit_code == 0, result.output
    assert probe.calls == 1
    records = [r for r in caplog.records if "embedding provider" in r.getMessage()]
    assert len(records) == 1
    assert records[0].name == CLI_LOGGER
    assert records[0].exc_info is None
    assert "RuntimeError" in records[0].getMessage()


def test_a_failing_provider_close_does_not_replace_the_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, _ = _resolver(monkeypatch, failure=RuntimeError("provider close failed"))
    snapshot = tmp_path / "bad.jsonl"
    snapshot.write_text("this is not a snapshot record\n", encoding="utf-8")

    result = _restore(tmp_path, snapshot, "--re-embed")

    assert result.exit_code == 1
    assert probe.calls == 1
    assert "provider close failed" not in result.output


def test_a_blocked_provider_close_costs_restore_one_bound_and_the_runner_then_cancels_it(
    tmp_path: Path,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The one-shot command cannot keep the late close: the runner cancels it when it returns."""
    caplog.set_level(logging.WARNING, logger=CLI_LOGGER)
    probe, _ = _resolver(monkeypatch, block=True)
    snapshot = _snapshot(tmp_path)
    timeouts = record_provider_wait_timeouts(monkeypatch)

    result = _restore(tmp_path, snapshot, "--re-embed")
    assert probe.started_at is not None
    waited = time.monotonic() - probe.started_at

    assert result.exit_code == 0, result.output
    assert timeouts == [BOUND]
    assert BOUND * 0.9 <= waited < WITHIN_S
    # What happens at runner shutdown: the close that outlasted the bound is cancelled, so it
    # never ran to its end, its client stays open until the process exits, and it is logged.
    assert probe.cancelled is True
    assert probe.finished is False
    assert http.clients[-1].is_closed is False
    records = [r for r in caplog.records if "embedding provider" in r.getMessage()]
    assert len(records) == 1
    assert "CancelledError" in records[0].getMessage()
