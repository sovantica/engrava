"""``expires_after_seconds`` must be a positive ``int`` whose expiry fits a ``datetime``.

``0`` and negative values used to store an already-expired thought, ``True`` was read
as ``1`` second, and ``10**12`` raised a raw ``OverflowError``. Every entry point that
takes the argument now refuses those with a ``ValueError`` naming it, before any lookup
or write, on the hit path and the miss path alike. A dedup hit keeps its own TTL.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.domain.protocols.engrava_core import EngravaCoreProtocol

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    Entry = Callable[[SqliteEngravaCore, ThoughtRecord, object], Awaitable[object]]

_BAD_TTLS: list[object] = [0, -5, True, False, 10**12, 10**30, 1.5, "60"]
_FAR_FUTURE = "2999-01-01T00:00:00+00:00"


def _thought(thought_id: str, content: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


async def _plain(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: object) -> object:
    return await store.create_thought(thought, expires_after_seconds=ttl)  # type: ignore[arg-type]


async def _dedup(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: object) -> object:
    return await store.create_thought(thought, expires_after_seconds=ttl, deduplicate=True)  # type: ignore[arg-type]


async def _get_or_create(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: object) -> object:
    return await store.get_or_create(thought, expires_after_seconds=ttl)  # type: ignore[arg-type]


async def _upsert(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: object) -> object:
    return await store.upsert_by_hash(thought, expires_after_seconds=ttl)  # type: ignore[arg-type]


_ENTRY_POINTS = [
    pytest.param(_plain, id="create_thought"),
    pytest.param(_dedup, id="create_thought-deduplicate"),
    pytest.param(_get_or_create, id="get_or_create"),
    pytest.param(_upsert, id="upsert_by_hash"),
]
# The entry points that can resolve to an existing row (a hit).
_HIT_ENTRY_POINTS = _ENTRY_POINTS[1:]


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    yield s
    await conn.close()


async def _snapshot(store: SqliteEngravaCore) -> list[tuple[object, ...]]:
    """Every column of every thought row: a refused call must leave all of it alone."""
    cursor = await store._db.execute("SELECT * FROM thought ORDER BY thought_id")
    return [tuple(row) for row in await cursor.fetchall()]


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
@pytest.mark.parametrize("ttl", _BAD_TTLS, ids=repr)
class TestAnInvalidTtlIsRefusedOnTheMissPath:
    async def test_value_error_naming_the_argument_and_no_row(
        self, store: SqliteEngravaCore, entry: Entry, ttl: object
    ) -> None:
        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await entry(store, _thought("new", "fresh content"), ttl)

        assert type(excinfo.value) is ValueError
        assert await _snapshot(store) == []


@pytest.mark.parametrize("entry", _HIT_ENTRY_POINTS)
@pytest.mark.parametrize("ttl", _BAD_TTLS, ids=repr)
class TestAnInvalidTtlIsRefusedOnTheHitPath:
    async def test_value_error_and_no_confirmation_bump(
        self, store: SqliteEngravaCore, entry: Entry, ttl: object
    ) -> None:
        await store.create_thought(_thought("old", "shared content"))
        before = await _snapshot(store)

        with pytest.raises(ValueError, match="expires_after_seconds"):
            await entry(store, _thought("again", "shared content"), ttl)

        assert await _snapshot(store) == before


class TestTheTokenGuardedUpsertChecksTheArgumentToo:
    @pytest.mark.parametrize("ttl", [0, True, 10**12], ids=repr)
    async def test_an_invalid_ttl_is_refused_before_the_token_is_read(
        self, store: SqliteEngravaCore, ttl: object
    ) -> None:
        await store.create_thought(_thought("old", "shared content"))
        versioned = await store.get_thought_versioned("old")
        assert versioned is not None
        before = await _snapshot(store)

        with pytest.raises(ValueError, match="expires_after_seconds"):
            await store.upsert_by_hash(
                _thought("again", "shared content"),
                expires_after_seconds=ttl,  # type: ignore[arg-type]
                expected_revision=versioned.token,
            )

        assert await _snapshot(store) == before


class TestAValidTtlStillWorks:
    @pytest.mark.parametrize("entry", _ENTRY_POINTS)
    async def test_sixty_seconds_stores_an_expiry_on_a_new_row(
        self, store: SqliteEngravaCore, entry: Entry
    ) -> None:
        await entry(store, _thought("new", "fresh content"), 60)

        cursor = await store._db.execute("SELECT expires_at FROM thought WHERE thought_id = 'new'")
        row = await cursor.fetchone()
        assert row is not None
        assert row["expires_at"] is not None

    async def test_none_means_no_ttl(self, store: SqliteEngravaCore) -> None:
        created = await store.create_thought(_thought("new", "fresh content"))

        assert created.expires_at is None

    async def test_a_large_ttl_whose_expiry_fits_is_accepted(
        self, store: SqliteEngravaCore
    ) -> None:
        created = await store.create_thought(
            _thought("new", "fresh content"), expires_after_seconds=10**9
        )

        assert created.expires_at is not None
        assert created.expires_at > "2050"


@pytest.mark.parametrize("entry", _HIT_ENTRY_POINTS)
class TestADedupHitKeepsItsOwnTtl:
    async def test_expires_at_of_a_row_without_one_stays_unset(
        self, store: SqliteEngravaCore, entry: Entry
    ) -> None:
        await store.create_thought(_thought("old", "shared content"))

        await entry(store, _thought("again", "shared content"), 60)

        cursor = await store._db.execute("SELECT expires_at FROM thought")
        assert [row["expires_at"] for row in await cursor.fetchall()] == [None]

    async def test_expires_at_of_a_row_with_one_is_not_replaced(
        self, store: SqliteEngravaCore, entry: Entry
    ) -> None:
        await store.create_thought(
            _thought("old", "shared content").model_copy(update={"expires_at": _FAR_FUTURE})
        )

        await entry(store, _thought("again", "shared content"), 60)

        cursor = await store._db.execute("SELECT expires_at FROM thought")
        assert [row["expires_at"] for row in await cursor.fetchall()] == [_FAR_FUTURE]


class TestTheHitStillCountsAsAConfirmation:
    async def test_create_thought_deduplicate_bumps_the_count_once(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_thought("old", "shared content"))

        hit = await store.create_thought(
            _thought("again", "shared content"), expires_after_seconds=60, deduplicate=True
        )

        assert hit.thought_id == "old"
        assert hit.confirmation_count == 1
        assert hit.expires_at is None

    async def test_get_or_create_reports_a_hit_and_bumps_the_count(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_thought("old", "shared content"))

        hit, created = await store.get_or_create(
            _thought("again", "shared content"), expires_after_seconds=60
        )

        assert created is False
        assert hit.thought_id == "old"
        assert hit.confirmation_count == 1
        assert hit.expires_at is None


class TestTheDocstringsSayWhatAHitDoes:
    @pytest.mark.parametrize(
        "method",
        [
            SqliteEngravaCore.create_thought,
            SqliteEngravaCore.get_or_create,
            SqliteEngravaCore.upsert_by_hash,
            EngravaCoreProtocol.create_thought,
            EngravaCoreProtocol.get_or_create,
            EngravaCoreProtocol.upsert_by_hash,
        ],
        ids=lambda m: f"{m.__qualname__}",
    )
    def test_the_ttl_parameter_is_documented_as_insert_only_with_the_value_rule(
        self, method: Callable[..., Awaitable[object]]
    ) -> None:
        doc = " ".join((method.__doc__ or "").split())

        assert "expires_at" in doc
        assert "unchanged" in doc
        assert "positive" in doc
