"""A ``bulk_store`` started inside another one leaves the outer batch's embed suppression alone.

While a batch runs, per-row auto-embed is suppressed and the inserted rows are embedded in one
provider call at the end. An ``on_store`` hook may start an inner ``bulk_store``; when that
inner batch ends or fails, it must restore the suppression it found, not clear it, or the
rest of the outer batch embeds row by row. Both embedding entry points are spied on.
"""

from __future__ import annotations

import pytest

from engrava import EngravaError, ThoughtRecord
from tests._token_support import thought
from tests._vetoed_insert_support import RecordingHooks, audit_count, build_store, vetoed


async def test_a_vetoed_inner_batch_does_not_re_enable_per_row_embedding() -> None:
    hooks = RecordingHooks()
    db, store, provider = await build_store(audited=True, hooks=hooks)
    errors: list[BaseException] = []
    try:

        async def inner_vetoed_batch(stored: ThoughtRecord) -> None:
            if stored.thought_id != "o-1":
                return
            with pytest.raises(EngravaError) as raised:
                await store.bulk_store([vetoed("veto-inner")])
            errors.append(raised.value)

        hooks.inside = inner_vetoed_batch
        await store.bulk_store([thought("o-1"), thought("o-2"), thought("o-3")])

        assert [type(error) for error in errors] == [EngravaError]
        assert "veto-inner" in str(errors[0])
        assert provider.single_calls == []
        assert [len(batch) for batch in provider.batch_calls] == [3]
        assert await audit_count(db) == 0
    finally:
        await db.close()


async def test_a_failed_inner_batch_does_not_re_enable_per_row_embedding() -> None:
    """The flag bug is independent of the veto: any failing inner batch cleared it."""
    hooks = RecordingHooks()
    db, store, provider = await build_store(hooks=hooks)
    try:

        async def inner_failing_batch(stored: ThoughtRecord) -> None:
            if stored.thought_id != "o-1":
                return
            with pytest.raises(ValueError, match="already exists"):
                await store.bulk_store([thought("o-1")])

        hooks.inside = inner_failing_batch
        await store.bulk_store([thought("o-1"), thought("o-2"), thought("o-3")])

        assert provider.single_calls == []
        assert [len(batch) for batch in provider.batch_calls] == [3]
    finally:
        await db.close()
