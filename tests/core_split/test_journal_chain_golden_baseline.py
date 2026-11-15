"""Journal hash-chain golden for one deterministic scripted sequence.

Runs one deterministic scripted sequence -- create, update, a TTL expiry
through ``cleanup_expired``, ``run_hygiene`` under a fixed policy, an update that
requests no field change, a restore, and a delete -- against a frozen wall clock and a
static cycle provider, then records each journal entry's ``mutation_type`` and
``entry_hash``.

The second hash format binds every column of an entry, including its ``entry_id`` (a
random UUID) and its ``created_at``. The run therefore freezes both: the wall clock through
``datetime.datetime``, as ``create_thought`` and ``update_thought`` also stamp their own
timestamps from it into the journalled delta, and the entry ids through the module attribute
``journal_writer`` reads them from (no production seam). The golden data file keeps two keys:

- ``second_format``: the hashes of the run as this release writes them;
- ``first_format``: the hashes the same run produced before the second format existed
  (recorded then, not regenerated). The test recomputes a first-format chain over the entries
  the run journaled (each parent the previous recomputed hash) and compares it with them, so
  the data file still proves that no journaled content (``mutation_type``, ``target_id`` or
  ``delta``) changed.
"""

from __future__ import annotations

import contextlib
import datetime
import itertools
import json
import types
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite

from engrava import HygienePolicyConfig, LifecycleStatus, Priority, ThoughtType
from engrava.cycle_providers import StaticCycleProvider
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite import journal_writer as journal_writer_module
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from tests.test_timestamp_canonical_form import _NOW, _FixedClock

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest

_DATA_PATH = Path(__file__).parent / "data" / "journal_chain_golden.json"

#: Deliberately far in the past relative to the frozen "now" below, so a
#: thought stamped with it is already expired / already cold under any
#: cycle/recency signal the scripted run exercises.
_LONG_AGO = "2000-01-01T00:00:00+00:00"


@contextlib.contextmanager
def _frozen_entry_ids() -> Iterator[None]:
    """Make each journal ``entry_id`` the next of a fixed sequence while the block runs.

    Swaps the module attribute ``journal_writer`` reads ``uuid4`` through and restores it in
    a ``finally``; nothing else that uses ``uuid4`` is affected.
    """
    counter = itertools.count(1)
    original = journal_writer_module._uuid
    journal_writer_module._uuid = types.SimpleNamespace(
        uuid4=lambda: f"00000000-0000-4000-8000-{next(counter):012d}"
    )
    try:
        yield
    finally:
        journal_writer_module._uuid = original


def _thought(thought_id: str, **overrides: object) -> ThoughtRecord:
    defaults: dict[str, object] = {
        "thought_type": ThoughtType.OBSERVATION,
        "essence": "scripted essence",
        "content": "scripted content",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "created_cycle": 0,
        "updated_cycle": 0,
        "source": "golden-script",
    }
    defaults.update(overrides)
    return ThoughtRecord(thought_id=thought_id, **defaults)


async def _run_scripted_sequence() -> list[dict[str, object]]:
    """Run the scripted sequence (clock and entry ids frozen by the caller); return its rows."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(
        conn,
        journal_enabled=True,
        ttl_strategy="archive",
        hygiene_policy=HygienePolicyConfig(
            enabled=True,
            eviction_threshold=0.9,
            protected_priorities=(),
            check_every_n_cycles=1,
            min_inactivity_age_seconds=0,
        ),
        cycle_provider=StaticCycleProvider(value=500),
    )
    await store.ensure_schema()

    fixed_iso = _NOW.isoformat()

    # create
    await store.create_thought(_thought("t-create", created_at=fixed_iso, updated_at=fixed_iso))
    # update
    await store.update_thought("t-create", essence="updated essence")
    # a thought already expired relative to the frozen "now"
    await store.create_thought(
        _thought(
            "t-ttl",
            created_at=_LONG_AGO,
            updated_at=_LONG_AGO,
            expires_at="2000-01-02T00:00:00+00:00",
        )
    )
    # TTL expiry through cleanup_expired
    await store.cleanup_expired(now=fixed_iso)
    # a cold thought the fixed hygiene policy archives
    await store.create_thought(
        _thought(
            "t-eligible",
            updated_cycle=0,
            action_outcome_score=0.0,
            created_at=_LONG_AGO,
            updated_at=_LONG_AGO,
        )
    )
    # run_hygiene with a fixed policy (current_cycle omitted -> the static provider)
    await store.run_hygiene(now=_NOW)
    # an update that requests no field change: the hygiene run above already archived
    # "t-create", and restating its status would raise, so the status is omitted; the
    # write still stamps ``updated_at``, bumps the revision and journals
    await store.update_thought("t-create")
    # restore (current_cycle omitted -> the static provider)
    await store.restore_thought("t-create")
    # delete
    await store.delete_thought("t-create")

    cursor = await conn.execute(
        "SELECT sequence_number, mutation_type, target_id, entry_hash, "
        "       entry_id, delta, parent_hash, created_at "
        "FROM journal_entry ORDER BY sequence_number ASC"
    )
    rows = await cursor.fetchall()
    result = [dict(row) for row in rows]
    await conn.close()
    return result


def _recorded() -> dict[str, list[dict[str, object]]]:
    recorded: dict[str, list[dict[str, object]]] = json.loads(
        _DATA_PATH.read_text(encoding="utf-8")
    )
    return recorded


def _second_format_hashes(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The rows as the golden keeps them: position, mutation, target and hash."""
    keys = ("sequence_number", "mutation_type", "target_id", "entry_hash")
    return [{key: row[key] for key in keys} for row in rows]


def _first_format_hashes(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Recompute the first-format chain over the journaled content, parent by parent."""
    recomputed: list[dict[str, object]] = []
    parent: str | None = None
    for row in rows:
        entry_hash = JournalWriter.compute_hash(
            int(str(row["sequence_number"])),
            str(row["mutation_type"]),
            None if row["target_id"] is None else str(row["target_id"]),
            json.loads(str(row["delta"])),
            parent,
        )
        recomputed.append(
            {
                "sequence_number": row["sequence_number"],
                "mutation_type": row["mutation_type"],
                "target_id": row["target_id"],
                "entry_hash": entry_hash,
            }
        )
        parent = entry_hash
    return recomputed


async def render_second_format_golden() -> list[dict[str, object]]:
    """Run the script under the frozen entry ids and return its second-format hashes.

    The caller freezes the wall clock (the test with ``monkeypatch``, the regeneration
    script by hand), which cannot be done from here without a fixture.
    """
    with _frozen_entry_ids():
        return _second_format_hashes(await _run_scripted_sequence())


async def test_journal_chain_matches_the_recorded_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripted run's mutation types and second-format hashes match the recorded golden.

    A planted mutation this test must catch: swap two
    appends in the scripted run's write path -- the sequence of
    ``mutation_type``/``target_id`` pairs, and every downstream
    ``entry_hash`` the chain links from that point on, then diverges from the
    checked-in golden.
    """
    monkeypatch.setattr(datetime, "datetime", _FixedClock)

    live = await render_second_format_golden()

    assert live == _recorded()["second_format"], (
        "the journal hash chain produced by the scripted run drifted from the "
        "recorded golden; if this is an intended behaviour change, regenerate "
        "tests/core_split/data/journal_chain_golden.json "
        "(scripts/regenerate_core_split_baselines.py --write)"
    )


async def test_the_second_format_values_are_reproducible_across_two_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two runs over a frozen clock and frozen entry ids journal byte-identical rows."""
    monkeypatch.setattr(datetime, "datetime", _FixedClock)

    with _frozen_entry_ids():
        first = await _run_scripted_sequence()
    with _frozen_entry_ids():
        second = await _run_scripted_sequence()

    assert first == second
    assert len({row["entry_hash"] for row in first}) == len(first)
    for row in first:
        assert row["entry_hash"] == JournalWriter.compute_entry_hash(
            sequence_number=int(str(row["sequence_number"])),
            entry_id=str(row["entry_id"]),
            mutation_type=str(row["mutation_type"]),
            target_id=None if row["target_id"] is None else str(row["target_id"]),
            delta_text=str(row["delta"]),
            parent_hash=None if row["parent_hash"] is None else str(row["parent_hash"]),
            created_at=str(row["created_at"]),
        )


async def test_the_journaled_content_is_what_the_first_format_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first-format chain recomputed over the run equals the hashes recorded before.

    The second format changes how an entry is hashed, not what is journaled: the same run
    still produces entries whose ``mutation_type``, ``target_id`` and ``delta`` hash, in the
    first format and parent by parent, to the values recorded when only that format existed.
    """
    monkeypatch.setattr(datetime, "datetime", _FixedClock)

    with _frozen_entry_ids():
        rows = await _run_scripted_sequence()

    assert _first_format_hashes(rows) == _recorded()["first_format"]
