"""Label propagation does not depend on the order the dream edges are read in.

Dreaming reads the ``ASSOCIATED`` dream edges newest first (``created_cycle`` then
``edge_id``, both descending) and builds the adjacency from them in that order.
The clusters must come out the same whichever order the same edges were read in,
and whichever hash seed the interpreter started with, and they come back ordered
by their smallest member.

The store is the five-thought path ``a - b - d`` with ``d`` also joined to ``c``
and ``e``.  The two stores below hold the same four edges; only the edge ids differ,
so the read order is ``ab, bd, cd, de`` in one and ``ab, cd, bd, de`` in the other.
``min_cluster_size`` is 2 because the default of 3 would drop ``{a, b}`` and make the
order check vacuous.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import json
    import sys

    import aiosqlite

    from engrava import SqliteEngravaCore
    from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
    from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
    from engrava.domain.models.thought import ThoughtRecord
    from engrava.domain.scope import DEFAULT_SCOPE_KEY
    from engrava.extensions.dreaming import DreamingExtension

    # Edge ids are assigned so that, read newest first (edge_id descending), the
    # edges arrive in exactly the order given on the command line.
    order = json.loads(sys.argv[1])


    def thought(thought_id):
        return ThoughtRecord(
            thought_id=thought_id,
            thought_type=ThoughtType.OBSERVATION,
            essence="test",
            content="content " + thought_id,
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            created_cycle=0,
            updated_cycle=0,
            source="test",
        )


    async def main():
        db = await aiosqlite.connect(":memory:")
        db.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(db=db)
        await store.ensure_schema()
        for thought_id in "abcde":
            await store.create_thought(thought(thought_id))
        rows = [
            ("e-%02d" % (len(order) - index), pair[0], pair[1])
            for index, pair in enumerate(order)
        ]
        await db.executemany(
            "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
            "created_cycle, source, decay_multiplier, valid_from, valid_until, metadata_json) "
            "VALUES (?, ?, ?, 'ASSOCIATED', 1.0, 1, 'DREAMING', 1.0, NULL, NULL, '{}')",
            rows,
        )
        await db.commit()
        read = [
            (edge.from_thought_id, edge.to_thought_id)
            for edge in await store.list_edges(limit=100)
        ]
        assert read == [tuple(pair) for pair in order], read
        extension = DreamingExtension(
            config=DreamingConfig(
                enabled=True,
                promote_threshold=1.0,
                gates=DreamingGates(
                    min_age_cycles=0,
                    allow_zero_confirmation=True,
                    min_cluster_size=2,
                    cluster_algorithm="lpa",
                    clustering_min_new_candidates=0,
                    cluster_quality_gating_enabled=False,
                ),
                edges=EdgeCreationConfig(enabled=False),
            )
        )
        clusters = await extension._build_clusters(store, 1, DEFAULT_SCOPE_KEY)
        print(json.dumps([sorted(cluster) for cluster in clusters]))
        await db.close()


    asyncio.run(main())
    """
)

_READ_ORDERS = {
    "ab-bd-cd-de": [["a", "b"], ["b", "d"], ["c", "d"], ["d", "e"]],
    "ab-cd-bd-de": [["a", "b"], ["c", "d"], ["b", "d"], ["d", "e"]],
}


def _clusters(order: list[list[str]], hash_seed: int) -> list[list[str]]:
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _SCRIPT, json.dumps(order)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    result: list[list[str]] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


@pytest.mark.parametrize("hash_seed", [1, 2])
@pytest.mark.parametrize("read_order", sorted(_READ_ORDERS))
def test_clusters_do_not_depend_on_edge_read_order_or_hash_seed(
    read_order: str, hash_seed: int
) -> None:
    """Both read orders give the same clusters, ordered by their smallest member."""
    assert _clusters(_READ_ORDERS[read_order], hash_seed) == [["a", "b"], ["c", "d", "e"]]
