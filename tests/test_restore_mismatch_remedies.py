"""The restore CLI's embedding-mismatch message names remedies that work.

A restore that finds an embedding identity or vector width that disagrees fails
before it commits, and the message says how to proceed. Which flags repair the
failure depends on whose rows disagree:

* the target's own rows against its stored model, or against each other: the
  check runs before any snapshot row is read and whether or not
  ``--skip-embeddings`` is given, and ``--re-embed`` refuses a target that holds
  embeddings, so only ``--clear`` (with a flag that settles the stored model)
  repairs it;
* a row in the snapshot against the target's reference: ``--skip-embeddings``
  repairs it, ``--re-embed`` only together with ``--clear`` on a target that
  holds embeddings.

Each test builds the failing state afresh for every command it runs, because a
repaired state would hide the next command's result. The commands a message
offers are read out of the message itself (they are the double-quoted flag sets),
so a message that offers a command the state does not accept is caught by running
what it says.
"""

from __future__ import annotations

import asyncio
import re
import shlex
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava import (
    CallbackProvider,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
)
from engrava.cli import main as cli_main
from engrava.cli.main import cli

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_SNAPSHOT_MODEL = "m-a"
_SNAPSHOT_DIMENSION = 4
_OFFER = re.compile(r'"(--[^"]+)"')

_TARGET_OFFERS = {
    "--clear --clear-identity",
    "--clear --skip-embeddings",
    "--clear --re-embed",
}
_SNAPSHOT_OFFERS = {"--skip-embeddings", "--clear --re-embed"}


def _provider(model_name: str, dimension: int) -> CallbackProvider:
    """Return a stub provider that never touches the network."""
    return CallbackProvider(
        callback=lambda _text: [0.5] * dimension,
        dimension=dimension,
        model_name=model_name,
    )


def _thought(thought_id: str) -> ThoughtRecord:
    """Return a minimal active OBSERVATION."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=1,
        updated_cycle=1,
        source="test",
    )


async def _build(path: Path, model: str, dimension: int, *thought_ids: str) -> None:
    """Create a database locked to ``model`` / ``dimension`` with one embedding per thought."""
    async with open_store(str(path), embedding_provider=_provider(model, dimension)) as store:
        for thought_id in thought_ids:
            await store.create_thought(_thought(thought_id))
            await store.store_embedding(thought_id, [0.5] * dimension, model_name=model)


def _edit(path: Path, *statements: str) -> None:
    """Run raw SQL against a database, to build a state the store itself refuses to."""
    conn = sqlite3.connect(str(path))
    try:
        for statement in statements:
            conn.execute(statement)
        conn.commit()
    finally:
        conn.close()


@dataclass(frozen=True)
class _State:
    """One failing restore: how to build the target and what the message must say."""

    build: Callable[[Path], None]
    heads: tuple[str, ...]
    offers: set[str]


def _snapshot_vs_other_model(path: Path) -> None:
    asyncio.run(_build(path, "m-b", 4, "x1"))


def _snapshot_vs_other_width(path: Path) -> None:
    asyncio.run(_build(path, _SNAPSHOT_MODEL, 8, "x1"))


def _own_rows_vs_stored_model(path: Path) -> None:
    asyncio.run(_build(path, _SNAPSHOT_MODEL, 4, "x1"))
    _edit(path, "UPDATE _metadata SET value = 'm-b' WHERE key = 'embedding_model_name'")


def _own_rows_vs_stored_width(path: Path) -> None:
    asyncio.run(_build(path, _SNAPSHOT_MODEL, 4, "x1"))
    _edit(path, "UPDATE _metadata SET value = '8' WHERE key = 'embedding_dimension'")


def _own_rows_disagree_without_a_stored_model(path: Path) -> None:
    asyncio.run(_build(path, _SNAPSHOT_MODEL, 4, "x1", "x2"))
    _edit(
        path,
        "UPDATE embedding SET model_name = 'm-z' WHERE owner_id = 'x2'",
        "DELETE FROM _metadata WHERE key IN ('embedding_model_name', 'embedding_dimension')",
    )


_SNAPSHOT_ROW = "but a row in the snapshot declares 'm-a' at dimension 4."
_OWN_ROW = "but one of the target's existing embedding rows declares 'm-a' at dimension 4."

_STATES: dict[str, _State] = {
    "snapshot-vs-other-model": _State(
        _snapshot_vs_other_model,
        ("the target's stored embedding model declares 'm-b' at dimension 4, " + _SNAPSHOT_ROW,),
        _SNAPSHOT_OFFERS,
    ),
    "snapshot-vs-other-width": _State(
        _snapshot_vs_other_width,
        ("the target's stored embedding model declares 'm-a' at dimension 8, " + _SNAPSHOT_ROW,),
        _SNAPSHOT_OFFERS,
    ),
    "own-rows-vs-stored-model": _State(
        _own_rows_vs_stored_model,
        ("the target's stored embedding model declares 'm-b' at dimension 4, " + _OWN_ROW,),
        _TARGET_OFFERS,
    ),
    "own-rows-vs-stored-width": _State(
        _own_rows_vs_stored_width,
        ("the target's stored embedding model declares 'm-a' at dimension 8, " + _OWN_ROW,),
        _TARGET_OFFERS,
    ),
    "own-rows-disagree-without-a-stored-model": _State(
        _own_rows_disagree_without_a_stored_model,
        # Which of the two disagreeing identities comes first is up to SQLite.
        (
            "Embedding model mismatch: the target's existing embedding rows declares '",
            "'m-a' at dimension 4",
            "'m-z' at dimension 4",
            "but one of the target's existing embedding rows declares '",
        ),
        _TARGET_OFFERS,
    ),
}


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """Write a snapshot of a database whose one embedding is ``m-a`` at dimension 4."""
    source = tmp_path / "source.db"
    asyncio.run(_build(source, _SNAPSHOT_MODEL, _SNAPSHOT_DIMENSION, "s1"))
    out = tmp_path / "snap.jsonl"
    result = CliRunner().invoke(cli, ["--db", str(source), "snapshot", "-o", str(out)])
    assert result.exit_code == 0, result.output
    return out


class _Restorer:
    """Run ``engrava restore`` against a freshly built failing state."""

    def __init__(self, tmp_path: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._tmp_path = tmp_path
        self._snapshot = snapshot
        self._monkeypatch = monkeypatch
        self._runs = 0

    def run(self, state: _State, flags: list[str]) -> tuple[int, str, Path]:
        """Build the state anew, restore with ``flags``, return code, output and target."""
        self._runs += 1
        target = self._tmp_path / f"target-{self._runs}.db"
        state.build(target)
        provider = _provider("m-c", 4)
        self._monkeypatch.setattr(cli_main, "resolve_embedding_provider", lambda _cfg: provider)
        result = CliRunner().invoke(
            cli, ["--db", str(target), "restore", "-i", str(self._snapshot), *flags]
        )
        return result.exit_code, " ".join(result.output.split()), target


@pytest.fixture
def restorer(tmp_path: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> _Restorer:
    """Return a restorer bound to this test's snapshot."""
    return _Restorer(tmp_path, snapshot, monkeypatch)


def _offered(message: str) -> set[str]:
    """Return the flag sets a message offers: its double-quoted ``--`` commands."""
    return set(_OFFER.findall(message))


def _thought_ids(target: Path) -> set[str]:
    """Return the thought ids stored in a database."""
    conn = sqlite3.connect(str(target))
    try:
        return {row[0] for row in conn.execute("SELECT thought_id FROM thought")}
    finally:
        conn.close()


@pytest.mark.parametrize("name", list(_STATES))
def test_a_mismatch_fails_with_exit_one_and_names_both_identities(
    restorer: _Restorer, name: str
) -> None:
    state = _STATES[name]
    code, output, _target = restorer.run(state, [])
    assert code == 1
    assert output.startswith("Error: Embedding model mismatch: ")
    for head in state.heads:
        assert head in output


@pytest.mark.parametrize("name", list(_STATES))
def test_the_message_offers_exactly_the_commands_for_its_state(
    restorer: _Restorer, name: str
) -> None:
    state = _STATES[name]
    _code, output, _target = restorer.run(state, [])
    assert _offered(output) == state.offers


@pytest.mark.parametrize("name", list(_STATES))
def test_every_command_the_message_offers_succeeds_on_a_fresh_failing_state(
    restorer: _Restorer, name: str
) -> None:
    state = _STATES[name]
    _code, output, _target = restorer.run(state, [])
    offered = sorted(_offered(output))
    assert offered, "the message offers no command"
    for alternative in offered:
        code, text, target = restorer.run(state, shlex.split(alternative))
        assert code == 0, f"{alternative!r} failed: {text}"
        assert "s1" in _thought_ids(target), alternative


@pytest.mark.parametrize(
    "name", [name for name, state in _STATES.items() if state.offers == _TARGET_OFFERS]
)
def test_the_target_message_never_offers_a_flag_without_clear(
    restorer: _Restorer, name: str
) -> None:
    _code, output, _target = restorer.run(_STATES[name], [])
    offered = _offered(output)
    assert offered
    assert all("--clear" in alternative.split() for alternative in offered)


@pytest.mark.parametrize(
    "name", [name for name, state in _STATES.items() if state.offers == _SNAPSHOT_OFFERS]
)
def test_the_snapshot_message_never_offers_re_embed_without_clear(
    restorer: _Restorer, name: str
) -> None:
    _code, output, _target = restorer.run(_STATES[name], [])
    for alternative in _offered(output):
        words = alternative.split()
        assert "--re-embed" not in words or "--clear" in words


@pytest.mark.parametrize(
    "name", [name for name, state in _STATES.items() if state.offers == _TARGET_OFFERS]
)
@pytest.mark.parametrize("flag", ["--re-embed", "--skip-embeddings"])
def test_the_flags_the_target_message_rules_out_do_not_repair_the_target(
    restorer: _Restorer, name: str, flag: str
) -> None:
    code, output, target = restorer.run(_STATES[name], [flag])
    assert code == 1, output
    assert "s1" not in _thought_ids(target)


@pytest.mark.parametrize(
    "name", [name for name, state in _STATES.items() if state.offers == _SNAPSHOT_OFFERS]
)
def test_re_embed_alone_is_refused_for_a_snapshot_mismatch_on_a_target_with_embeddings(
    restorer: _Restorer, name: str
) -> None:
    code, output, _target = restorer.run(_STATES[name], ["--re-embed"])
    assert code == 1
    assert "--re-embed requires an empty embedding target or --clear" in output
