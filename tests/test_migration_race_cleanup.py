"""A child that never finishes is terminated or killed, and joined, by the test's cleanup.

The two-process tests share one rule: a ``finally`` reaps every child, so a stuck
one can neither outlive the test nor leave a lock behind. This proves the rule
with a child that ignores ``SIGTERM`` and never returns, run through the same
orchestration the migration tests use, under a short bound.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from tests import _migration_race_support as support
from tests._migration_race_support import ChildSpec, run_held_then_peer

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from pathlib import Path

#: The bound on the whole run, escalation included.
_TEST_BOUND_SECONDS = 30.0


def test_a_stuck_child_is_killed_and_joined_within_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(support, "GRACE_SECONDS", 1.0)
    spawned: list[BaseProcess] = []
    started = time.monotonic()
    try:
        with pytest.raises(AssertionError, match="did not finish within"):
            run_held_then_peer(
                ChildSpec("stuck", str(tmp_path / "unused.db")),
                ChildSpec("core", str(tmp_path / "peer.db")),
                tmp_path,
                spawned,
                join_seconds=1.0,
            )
        elapsed = time.monotonic() - started

        stuck = next(process for process in spawned if process.name == "held")
        # SIGTERM was ignored, so only the kill can have ended it; it was joined.
        assert stuck.is_alive() is False
        assert stuck.exitcode == -9
        assert all(not process.is_alive() for process in spawned)
        assert elapsed < _TEST_BOUND_SECONDS
    finally:
        for process in spawned:
            if process.is_alive():
                process.kill()
                process.join(5.0)
