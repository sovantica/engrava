"""Regenerate (or verify) the checked-in core-split baseline data files.

The three data files under ``tests/core_split/data/`` -- the public-surface
snapshot, the schema fingerprint and the journal-chain golden -- are read-only
regression baselines for the staged collaborator decomposition of
``SqliteEngravaCore`` into ``engrava/infrastructure/sqlite/core/``. Each gate
test recomputes the live equivalent and compares it to the checked-in file;
none of them rewrites its file on mismatch.

This script renders every data file with the exact same functions the gate
tests themselves compare against (imported, not duplicated), so there is one
source for the render logic:

    python scripts/regenerate_core_split_baselines.py             # check (default)
    python scripts/regenerate_core_split_baselines.py --check     # check, explicitly
    python scripts/regenerate_core_split_baselines.py --write     # rewrite the data files

``--check`` and ``--write`` are mutually exclusive. Neither flag means
``--check``.

**An extraction never regenerates these files** -- a collaborator move must
pass every gate byte-identical to the base, which is the whole point of the
baseline. A work step that changes the public surface, the schema or the
journal *on purpose* regenerates in the same commit, and its review reads the
data diff like any other code change.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tests.core_split.test_journal_chain_golden_baseline import (
    _DATA_PATH as JOURNAL_CHAIN_GOLDEN_PATH,
)
from tests.core_split.test_journal_chain_golden_baseline import (
    render_second_format_golden,
)
from tests.core_split.test_public_surface_snapshot import (
    _DATA_PATH as PUBLIC_SURFACE_SNAPSHOT_PATH,
)
from tests.core_split.test_public_surface_snapshot import (
    _render_live_snapshot,
)
from tests.core_split.test_schema_fingerprint_baseline import (
    _DATA_PATH as SCHEMA_FINGERPRINT_PATH,
)
from tests.core_split.test_schema_fingerprint_baseline import (
    _SEED_VERSIONS,
    _fingerprint_for,
)
from tests.test_timestamp_canonical_form import _FixedClock

#: Per-file JSON serialisation, matched to how each file was first written so
#: ``--write`` reproduces byte-identical output when nothing actually
#: changed. ``journal_chain_golden.json`` keeps insertion order (``first_format``
#: before ``second_format``, each row in the SELECT's own column order:
#: ``sequence_number``, ``mutation_type``, ``target_id``, ``entry_hash``); the other two
#: are key-sorted.
_SORT_KEYS: dict[Path, bool] = {
    PUBLIC_SURFACE_SNAPSHOT_PATH: True,
    SCHEMA_FINGERPRINT_PATH: True,
    JOURNAL_CHAIN_GOLDEN_PATH: False,
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 on drift without writing. The default when neither flag is given.",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="Rewrite the data files.",
    )
    return parser.parse_args()


async def _render_schema_fingerprint() -> dict[str, object]:
    """Render every seed's fingerprint with the exact function the test uses."""
    return {str(seed): await _fingerprint_for(seed) for seed in _SEED_VERSIONS}


async def _render_journal_chain_golden() -> dict[str, object]:
    """Render the journal-chain golden under the same frozen clock the test uses.

    The scripted run stamps wall-clock timestamps through ``datetime.datetime``; the
    test freezes it with ``pytest``'s ``monkeypatch``, which is not available outside a
    test. This swaps the same way, around the same call, and restores it in a
    ``finally`` even if the scripted run itself raises. The ``second_format`` key is
    rendered; the ``first_format`` key is the record of the hashes the same run produced
    before that format existed, so it is carried over from the checked-in file.
    """
    recorded = json.loads(JOURNAL_CHAIN_GOLDEN_PATH.read_text(encoding="utf-8"))
    original_datetime = datetime.datetime
    datetime.datetime = _FixedClock  # type: ignore[misc]
    try:
        second_format = await render_second_format_golden()
    finally:
        datetime.datetime = original_datetime  # type: ignore[misc]
    return {"first_format": recorded["first_format"], "second_format": second_format}


def _render_all() -> list[tuple[Path, object]]:
    """Render every baseline data file to its canonical in-memory value."""
    return [
        (PUBLIC_SURFACE_SNAPSHOT_PATH, _render_live_snapshot()),
        (SCHEMA_FINGERPRINT_PATH, asyncio.run(_render_schema_fingerprint())),
        (JOURNAL_CHAIN_GOLDEN_PATH, asyncio.run(_render_journal_chain_golden())),
    ]


def _canonical_text(path: Path, data: object) -> str:
    """Serialise ``data`` exactly as the checked-in file at ``path`` is formatted."""
    return json.dumps(data, indent=2, sort_keys=_SORT_KEYS[path]) + "\n"


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    targets = [(path, _canonical_text(path, data)) for path, data in _render_all()]

    if not args.write:
        stale = [
            path
            for path, content in targets
            if not path.exists() or path.read_text(encoding="utf-8") != content
        ]
        for path in stale:
            print(f"STALE: {path.relative_to(REPOSITORY_ROOT)}")
        if stale:
            print(
                "Core-split baselines are out of date; run: "
                "python scripts/regenerate_core_split_baselines.py --write"
            )
            return 1
        print("Core-split baselines are up to date.")
        return 0

    for path, content in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
