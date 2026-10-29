"""Shared fixtures for the embedding coverage and backfill tests.

``ScriptedProvider`` is an embedding provider a test scripts: it fails on chosen
texts or chosen batch calls, returns a wrong-width vector for chosen texts, and
records every text it was asked to embed.

``build_population`` fills a store with one thought of each kind the coverage
rules tell apart (see ``Population``), so the metrics tests and the backfill
tests read one and the same database.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import aiosqlite

from engrava import (
    DreamingConfig,
    DreamingExtension,
    DreamingGates,
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.domain.dreaming import CENTROID_MODEL_NAME

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

DIMENSION = 4
MODEL = "scripted-model"
FAIL_MARKER = "FAILME"
WRONG_WIDTH_MARKER = "WRONGWIDTH"


class ProviderOutageError(RuntimeError):
    """The error a scripted provider raises for a failed call."""


def constant_vector(text: str) -> list[float]:
    """Return the same unit vector for every text, so any group of texts is one tight cluster."""
    del text
    return [1.0] + [0.0] * (DIMENSION - 1)


def hashed_vector(text: str) -> list[float]:
    """Return a vector derived from the text, so different texts get different vectors."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [(digest[index] + 1) / 256.0 for index in range(DIMENSION)]


class ScriptedProvider:
    """An embedding provider whose failures and vectors a test scripts.

    Args:
        vector: Maps the embedded text to its vector.
        dimension: The width the provider declares.
        model_name: The model name the provider declares.
        fail_marker: A text containing it makes the call that carries it raise.
        wrong_width_marker: A text containing it gets a vector one short of the
            declared width instead of its proper vector.
        fail_batch_calls: 1-based numbers of ``embed_batch`` calls that raise.
        before_batch: Awaited with the batch's texts at the start of every batch
            call, so a test can change the database while a batch is in flight.
    """

    def __init__(
        self,
        *,
        vector: Callable[[str], list[float]] = constant_vector,
        dimension: int = DIMENSION,
        model_name: str = MODEL,
        fail_marker: str | None = None,
        wrong_width_marker: str | None = None,
        fail_batch_calls: frozenset[int] = frozenset(),
        before_batch: Callable[[list[str]], Awaitable[None]] | None = None,
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self.fail_marker = fail_marker
        self.wrong_width_marker = wrong_width_marker
        self.fail_batch_calls = fail_batch_calls
        self.before_batch = before_batch
        self._vector = vector
        self.single_calls: list[str] = []
        self.batch_calls: list[list[str]] = []

    def _produce(self, text: str) -> list[float]:
        if self.fail_marker is not None and self.fail_marker in text:
            msg = "provider outage"
            raise ProviderOutageError(msg)
        if self.wrong_width_marker is not None and self.wrong_width_marker in text:
            return [0.5] * (self.dimension - 1)
        return self._vector(text)

    async def embed(self, text: str) -> list[float]:
        """Embed one text, or raise when the script says so."""
        self.single_calls.append(text)
        return self._produce(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, or raise when the script says so."""
        self.batch_calls.append(list(texts))
        if self.before_batch is not None:
            await self.before_batch(texts)
        if len(self.batch_calls) in self.fail_batch_calls:
            msg = "provider outage"
            raise ProviderOutageError(msg)
        return [self._produce(text) for text in texts]

    @property
    def embedded_texts(self) -> list[str]:
        """Every text the provider was asked to embed, in call order."""
        return [*self.single_calls, *(text for batch in self.batch_calls for text in batch)]


class RoleAwareScriptedProvider(ScriptedProvider):
    """The same provider with the document-role methods and a document prefix.

    A document-role vector differs from the raw one for the same text, which is
    what lets a test tell the role-aware route from a direct ``embed_batch``.
    """

    query_prefix = ""
    document_prefix = "passage: "

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("vector", hashed_vector)
        super().__init__(**kwargs)  # type: ignore[arg-type]  # forwarded keyword arguments
        self.document_calls: list[list[str]] = []

    async def embed_query(self, text: str) -> list[float]:
        """Embed a query with the query-role prefix (none here)."""
        return await self.embed(self.query_prefix + text)

    async def embed_document(self, text: str) -> list[float]:
        """Embed one document with the document-role prefix."""
        self.document_calls.append([text])
        return self._produce(self.document_prefix + text)

    async def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed several queries."""
        return [await self.embed_query(text) for text in texts]

    async def embed_document_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed several documents with the document-role prefix."""
        self.document_calls.append(list(texts))
        if self.before_batch is not None:
            await self.before_batch(texts)
        if len(self.document_calls) in self.fail_batch_calls:
            msg = "provider outage"
            raise ProviderOutageError(msg)
        return [self._produce(self.document_prefix + text) for text in texts]


def make_thought(
    thought_id: str,
    *,
    content: str | None = None,
    essence: str | None = None,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    source_type: KnowledgeSource = KnowledgeSource.EXPERIENCE,
    created_at: str | None = None,
) -> ThoughtRecord:
    """Build a thought; the content defaults to a text unique to the id."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence if essence is not None else f"essence of {thought_id}",
        content=content if content is not None else f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        source_type=source_type,
        created_at=created_at,
    )


async def open_core(
    path: Path,
    provider: ScriptedProvider | None,
    *,
    auto_embed: bool = True,
    journal: bool = False,
    connection: aiosqlite.Connection | None = None,
) -> SqliteEngravaCore:
    """Open a head-schema store on a file, or on an already-open connection.

    Args:
        path: The database file, used when no connection is given.
        provider: The embedding provider, or ``None`` for a store without one.
        auto_embed: Whether a created thought is embedded at once.
        journal: Whether the audit journal is on.
        connection: Reuse this connection instead of opening the file.

    Returns:
        The store. One that opened its own connection closes it on ``close()``.
    """
    owns = connection is None
    db = connection if connection is not None else await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    store = SqliteEngravaCore(
        db,
        embedding_provider=provider,  # type: ignore[arg-type]  # a structural fake
        auto_embed=auto_embed,
        journal_enabled=journal,
    )
    store._owns_connection = owns
    await store.ensure_schema()
    return store


async def try_create(store: SqliteEngravaCore, thought: ThoughtRecord) -> bool:
    """Create a thought; return whether its auto-embed succeeded.

    A provider failure leaves the thought committed without a vector and
    re-raises, which is the case these tests are about.
    """
    try:
        await store.create_thought(thought)
    except ProviderOutageError:
        return False
    return True


_CLEAN_CONTENTS = (
    "[USER] I practised violin pieces in the morning",
    "[USER] Played violin scales after breakfast yesterday",
    "[USER] Recorded violin etudes for my teacher",
)


def _clean_members(prefix: str) -> list[ThoughtRecord]:
    return [
        ThoughtRecord(
            thought_id=f"{prefix}-{index}",
            thought_type=ThoughtType.OBSERVATION,
            essence=content[:60],
            content=content,
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            created_cycle=0,
            updated_cycle=0,
            source="test",
            metadata={"source": {"is_self": False, "confidence": "high"}},
        )
        for index, content in enumerate(_CLEAN_CONTENTS)
    ]


@dataclass
class Population:
    """A database holding one thought of each kind the coverage rules tell apart.

    ``store`` has a provider that fails on texts containing ``FAIL_MARKER``;
    ``quiet`` is a second store on the same connection with the same provider
    and auto-embed off.

    Attributes:
        embedded: Eligible thoughts that own a vector (``m-a-*``, ``m-b-*`` and
            ``two-rows``; the last owns two rows).
        missing: Eligible thoughts without one, in creation order: ``fail-1``
            and ``fail-2`` (auto-embed failed; ``fail-2`` also owns a row whose
            owner type is not ``THOUGHT``), ``quiet-1`` and ``quiet-2``
            (created with auto-embed off) and ``caller-reflection`` (a
            REFLECTION a caller made).
        excluded: Thoughts that are not eligible: two dreaming reflections made
            by ``_create_reflections`` (``reflection-a`` with its centroid row
            deleted afterwards, as a build before 0.8.0 left it, and
            ``reflection-b`` with its centroid stored),
            ``orphan-dream`` (source type ``DREAMING``, no lineage edge) and
            ``lineage-reflection`` (a REFLECTION of another source type with a
            ``CONSOLIDATED_FROM`` edge).
    """

    store: SqliteEngravaCore
    quiet: SqliteEngravaCore
    provider: ScriptedProvider
    embedded: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)

    async def close(self) -> None:
        """Close the shared connection."""
        await self.store.close()


async def _dream(quiet: SqliteEngravaCore, members: list[str], *, centroid_fails: bool) -> str:
    """Make a reflection of *members* through dreaming's own ``_create_reflections``.

    With ``centroid_fails`` the reflection ends up without a vector. Dreaming no
    longer leaves one behind when its centroid write fails: it deletes the
    reflection and tries the cluster again on the next pass. So a dreaming
    reflection with no vector can only come from a database written before 0.8.0,
    whose build kept the reflection when the centroid write failed, or from a
    centroid row lost later. The fixture builds that state the way such a file
    holds it: the reflection is created normally, then its centroid row is
    deleted with plain SQL (and from the vector index, if the store has one).

    Args:
        quiet: The store the reflection is created in.
        members: The thought ids to consolidate.
        centroid_fails: Whether to leave the reflection without its centroid.

    Returns:
        The new reflection's id.
    """
    gates = DreamingGates(
        min_confirmations=0,
        min_age_cycles=0,
        max_promoted_per_run=20,
        min_cluster_size=2,
        cluster_algorithm="agglomerative",
        clustering_min_new_candidates=0,
        cluster_similarity_threshold=0.5,
    )
    extension = DreamingExtension(
        config=DreamingConfig(enabled=True, gates=gates, clustering_backend="numpy")
    )
    cursor = await quiet._db.execute(
        "SELECT thought_id FROM thought WHERE thought_type = 'REFLECTION'"
    )
    before = {row[0] for row in await cursor.fetchall()}
    created = await extension._create_reflections(quiet, [frozenset(members)], current_cycle=10)
    assert created == 1
    cursor = await quiet._db.execute(
        "SELECT thought_id FROM thought WHERE thought_type = 'REFLECTION'"
    )
    after = {row[0] for row in await cursor.fetchall()}
    (new_id,) = after - before
    if centroid_fails:
        cursor = await quiet._db.execute(
            "SELECT rowid FROM embedding WHERE owner_id = ? AND model_name = ?",
            (new_id, CENTROID_MODEL_NAME),
        )
        for row in await cursor.fetchall():
            if quiet._vector_backend is not None:
                await quiet._vector_backend.delete_embedding(quiet._db, rowid=int(row[0]))
        await quiet._db.execute(
            "DELETE FROM embedding WHERE owner_id = ? AND model_name = ?",
            (new_id, CENTROID_MODEL_NAME),
        )
        await quiet._db.commit()
    return str(new_id)


async def build_population(path: Path, *, journal: bool = False) -> Population:
    """Build the population described on :class:`Population`.

    Args:
        path: The database file.
        journal: Whether the audit journal is on.

    Returns:
        The stores and the ids of each kind of thought.
    """
    provider = ScriptedProvider(fail_marker=FAIL_MARKER)
    store = await open_core(path, provider, journal=journal)
    quiet = await open_core(path, provider, auto_embed=False, journal=journal, connection=store._db)
    population = Population(store=store, quiet=quiet, provider=provider)

    group_a = _clean_members("m-a")
    group_b = _clean_members("m-b")
    for member in [*group_a, *group_b]:
        assert await try_create(store, member)
    population.embedded += [m.thought_id for m in [*group_a, *group_b]]

    assert await try_create(store, make_thought("two-rows"))
    await store.store_embedding(
        "two-rows", constant_vector(""), model_name=MODEL, embedding_id="emb-two-rows-extra"
    )
    population.embedded.append("two-rows")

    for thought_id in ("fail-1", "fail-2"):
        created = await try_create(
            store, make_thought(thought_id, content=f"{FAIL_MARKER} content of {thought_id}")
        )
        assert not created
        population.missing.append(thought_id)
    await store._db.execute(
        "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension, "
        "vector_blob, created_at) VALUES ('emb-not-a-thought', 'ACTION', 'fail-2', ?, 1, "
        "x'0000803f', '2026-01-01T00:00:00+00:00')",
        (MODEL,),
    )
    await store._db.commit()

    for thought_id in ("quiet-1", "quiet-2"):
        assert await try_create(quiet, make_thought(thought_id))
        population.missing.append(thought_id)
    assert await try_create(
        quiet, make_thought("caller-reflection", thought_type=ThoughtType.REFLECTION)
    )
    population.missing.append("caller-reflection")

    population.excluded.append(
        await _dream(quiet, ["m-a-0", "m-a-1", "m-a-2"], centroid_fails=True)
    )
    population.excluded.append(
        await _dream(quiet, ["m-b-0", "m-b-1", "m-b-2"], centroid_fails=False)
    )

    assert await try_create(
        quiet,
        make_thought(
            "orphan-dream",
            thought_type=ThoughtType.REFLECTION,
            source_type=KnowledgeSource.DREAMING,
        ),
    )
    population.excluded.append("orphan-dream")
    assert await try_create(
        quiet, make_thought("lineage-reflection", thought_type=ThoughtType.REFLECTION)
    )
    await quiet.create_edge(
        EdgeRecord(
            edge_id="edge-lineage",
            from_thought_id="lineage-reflection",
            to_thought_id="m-a-0",
            edge_type=EdgeType.CONSOLIDATED_FROM,
            weight=1.0,
            created_cycle=0,
        )
    )
    population.excluded.append("lineage-reflection")
    return population
