"""Journal hash-chain golden for one deterministic scripted sequence.

Runs one deterministic scripted sequence -- create, update, a TTL expiry
through ``cleanup_expired``, ``run_hygiene`` under a fixed policy, an update that
requests no field change, a restore, and a delete -- against a frozen wall clock and a
static cycle provider, then records each journal entry's ``mutation_type`` and
``entry_hash``.

``JournalWriter.compute_hash`` deliberately excludes ``entry_id`` (a random
UUID) and ``created_at`` from its preimage, so the hash chain is reproducible
across runs on its own; the frozen clock is needed because ``create_thought``
and ``update_thought`` stamp ``created_at``/``updated_at`` from the wall clock
when the caller omits them, and those stamps land inside the journalled
delta the hash *does* cover.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite

from engrava import HygienePolicyConfig, LifecycleStatus, Priority, ThoughtType
from engrava.cycle_providers import StaticCycleProvider
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests.test_timestamp_canonical_form import _NOW, _FixedClock

if TYPE_CHECKING:
    import pytest

_DATA_PATH = Path(__file__).parent / "data" / "journal_chain_golden.json"

#: Deliberately far in the past relative to the frozen "now" below, so a
#: thought stamped with it is already expired / already cold under any
#: cycle/recency signal the scripted run exercises.
_LONG_AGO = "2000-01-01T00:00:00+00:00"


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
    """Run the frozen-clock scripted sequence and return its journal entries."""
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
        "SELECT sequence_number, mutation_type, target_id, entry_hash "
        "FROM journal_entry ORDER BY sequence_number ASC"
    )
    rows = await cursor.fetchall()
    result = [dict(row) for row in rows]
    await conn.close()
    return result


async def test_journal_chain_matches_the_recorded_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripted run's mutation types and chain hashes match the recorded golden.

    A planted mutation this test must catch: swap two
    appends in the scripted run's write path -- the sequence of
    ``mutation_type``/``target_id`` pairs, and every downstream
    ``entry_hash`` the chain links from that point on, then diverges from the
    checked-in golden.
    """
    monkeypatch.setattr(datetime, "datetime", _FixedClock)

    checked_in = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    live = await _run_scripted_sequence()

    assert live == checked_in, (
        "the journal hash chain produced by the scripted run drifted from the "
        "recorded golden; if this is an intended behaviour change, regenerate "
        "tests/core_split/data/journal_chain_golden.json"
    )
