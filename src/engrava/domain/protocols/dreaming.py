"""Backend-independent capability protocols for Dreaming consolidation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from engrava.domain.dreaming import ConsolidationResult
    from engrava.domain.enums import EdgeType, KnowledgeSource
    from engrava.domain.models.edge import EdgeRecord
    from engrava.domain.models.embedding import EmbeddingRecord
    from engrava.domain.models.filters import MetadataFilter
    from engrava.domain.models.thought import ThoughtRecord
    from engrava.domain.models.versioned import RevisionToken
    from engrava.domain.scope import ScopeKey


@runtime_checkable
class DreamingStoreProtocol(Protocol):
    """The sixteen persistence capabilities required by Dreaming.

    The protocol deliberately models only operations used by consolidation.
    It lets Dreaming run against compatible stores without depending on a
    concrete backend or inheriting the much broader core persistence surface.
    """

    async def count_thoughts(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
    ) -> int:
        """Count thoughts matching Dreaming's candidate filters.

        ``filters`` is a metadata predicate over the thought's own metadata:
        Dreaming passes the filter that selects one scope partition.
        """
        ...

    async def create_edge(self, edge: EdgeRecord) -> EdgeRecord:
        """Persist an edge created during consolidation."""
        ...

    async def create_thought(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Persist a reflection created during consolidation."""
        ...

    async def delete_thought(self, thought_id: str) -> bool:
        """Remove a thought, used to undo a reflection left incomplete by a failed create."""
        ...

    async def get_edges(
        self,
        thought_id: str,
        *,
        direction: str = "BOTH",
    ) -> list[EdgeRecord]:
        """Retrieve edges connected to a thought."""
        ...

    async def get_embedding(self, thought_id: str) -> EmbeddingRecord | None:
        """Retrieve a thought embedding when present."""
        ...

    async def get_thought(self, thought_id: str) -> ThoughtRecord | None:
        """Retrieve a thought by identifier."""
        ...

    async def list_edges(
        self,
        *,
        edge_type: EdgeType | None = None,
        source: KnowledgeSource | None = None,
        endpoint_filters: MetadataFilter | None = None,
        limit: int = 5000,
    ) -> list[EdgeRecord]:
        """List edges used to build the consolidation graph.

        ``endpoint_filters`` keeps an edge only when both endpoints match the
        metadata predicate, applied before ``limit``: Dreaming passes the filter
        that selects one scope partition.
        """
        ...

    async def list_thoughts(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        filters: MetadataFilter | None = None,
        limit: int = 50,
    ) -> list[ThoughtRecord]:
        """List bounded candidate thoughts for consolidation.

        ``filters`` is a metadata predicate over the thought's own metadata,
        applied before ``limit``: Dreaming passes the filter that selects one
        scope partition.
        """
        ...

    async def retire_orphan_reflections(self) -> int:
        """Retire orphan reflections (the orphan sweep; the Dreaming docs give its two branches)."""
        ...

    async def scope_partitions(
        self,
        *,
        lifecycle_status: str = "ACTIVE",
    ) -> list[ScopeKey]:
        """Return the distinct scope partition keys of the thoughts in a lifecycle status.

        One key per scope: the default scope (the absent key and a JSON
        ``null``), each scope name, each off-grammar legacy value, and one key
        for every thought whose metadata is not valid JSON. Dreaming
        consolidates the default key and the keys within the scope grammar, one
        partition at a time, and skips the others.
        """
        ...

    async def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        filters: MetadataFilter | None = None,
    ) -> list[tuple[str, float]]:
        """Find live thoughts similar to an embedding vector.

        ``filters`` is a metadata predicate applied before ``top_k``: a thought
        it excludes is never a neighbour and never takes a slot.
        """
        ...

    async def store_embedding(
        self,
        thought_id: str,
        vector: list[float],
        *,
        model_name: str = "all-MiniLM-L12-v2",
    ) -> EmbeddingRecord:
        """Persist a reflection centroid embedding."""
        ...

    def suspend_auto_commit(self) -> AbstractAsyncContextManager[None]:
        """Open a store-owned transaction window for grouped writes."""
        ...

    async def thought_exists_by_source(
        self,
        *,
        source: str,
        thought_type_value: str,
        filters: MetadataFilter | None = None,
    ) -> bool:
        """Check reflection idempotence by deterministic source value.

        ``filters`` is a metadata predicate over the thought's own metadata: only
        a thought that passes it counts, so a reflection in another scope does
        not stand in for this scope's.
        """
        ...

    async def update_thought(
        self,
        thought_id: str,
        *,
        expected_revision: RevisionToken | None = None,
        **changes: object,
    ) -> ThoughtRecord:
        """Update a thought promoted during consolidation."""
        ...


@runtime_checkable
class DreamingConsolidatorProtocol(Protocol):
    """A backend-independent consolidator installable on a store facade."""

    async def run_consolidation(
        self,
        store: DreamingStoreProtocol,
        current_cycle: int,
    ) -> ConsolidationResult:
        """Run one consolidation pass against the supplied store capabilities."""
        ...
