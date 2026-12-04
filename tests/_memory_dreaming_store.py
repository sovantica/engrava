"""A dreaming store that holds everything in Python dictionaries and runs no SQL.

It implements ``DreamingStoreProtocol`` as the protocol declares it, nothing more,
so a test can run a consolidation against a store that is not SQLite and see which
members the extension actually uses. Filters are evaluated in Python for the one
path the scope convention uses (``$.scope``); any other path is a test error.
"""

from __future__ import annotations

import contextlib
import math
import struct
from typing import TYPE_CHECKING

from engrava.domain.enums import EdgeType, KnowledgeSource, LifecycleStatus
from engrava.domain.exceptions import DuplicateEdgeError
from engrava.domain.models.embedding import EmbeddingRecord
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter
from engrava.domain.models.thought import ThoughtRecord
from engrava.domain.scope import ScopeKey, scope_key_of_metadata

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.edge import EdgeRecord


def _scope_of(thought: ThoughtRecord) -> object:
    return (thought.metadata or {}).get("scope")


def _passes(filters: MetadataFilter | None, thought: ThoughtRecord) -> bool:
    if filters is None:
        return True
    for predicate in filters.predicates:
        assert isinstance(predicate, FieldPredicate)
        assert predicate.path == "$.scope", predicate.path
        value = _scope_of(thought)
        if predicate.op is FieldOp.EQ:
            if value != predicate.value:
                return False
        elif value not in predicate.value:  # type: ignore[operator]
            return False
    return True


class MemoryDreamingStore:
    """Thoughts, edges and vectors in dictionaries."""

    def __init__(self) -> None:
        self.thoughts: dict[str, ThoughtRecord] = {}
        self.edges: dict[str, EdgeRecord] = {}
        self.vectors: dict[str, list[float]] = {}
        self.calls: list[str] = []

    # -- reads ---------------------------------------------------------------

    async def count_thoughts(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
    ) -> int:
        self.calls.append("count_thoughts")
        return len(
            self._select(
                lifecycle_status=lifecycle_status,
                thought_type=thought_type,
                priority=priority,
                filters=filters,
            )
        )

    async def list_thoughts(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        filters: MetadataFilter | None = None,
        limit: int = 50,
    ) -> list[ThoughtRecord]:
        self.calls.append("list_thoughts")
        selected = self._select(
            lifecycle_status=lifecycle_status, thought_type=thought_type, filters=filters
        )
        selected.sort(key=lambda t: (t.updated_cycle, t.thought_id), reverse=True)
        return selected[:limit]

    async def list_edges(
        self,
        *,
        edge_type: EdgeType | None = None,
        source: KnowledgeSource | None = None,
        endpoint_filters: MetadataFilter | None = None,
        limit: int = 5000,
    ) -> list[EdgeRecord]:
        self.calls.append("list_edges")
        kept = []
        for edge in self.edges.values():
            if edge_type is not None and edge.edge_type != edge_type:
                continue
            if source is not None and edge.source != source:
                continue
            ends = (self.thoughts.get(edge.from_thought_id), self.thoughts.get(edge.to_thought_id))
            if endpoint_filters is not None and not all(
                end is not None and _passes(endpoint_filters, end) for end in ends
            ):
                continue
            kept.append(edge)
        kept.sort(key=lambda e: (e.created_cycle, e.edge_id), reverse=True)
        return kept[:limit]

    async def get_edges(self, thought_id: str, *, direction: str = "BOTH") -> list[EdgeRecord]:
        self.calls.append("get_edges")
        return [
            e
            for e in self.edges.values()
            if (direction in {"BOTH", "OUT"} and e.from_thought_id == thought_id)
            or (direction in {"BOTH", "IN"} and e.to_thought_id == thought_id)
        ]

    async def get_embedding(self, thought_id: str) -> EmbeddingRecord | None:
        vector = self.vectors.get(thought_id)
        if vector is None:
            return None
        return EmbeddingRecord(
            embedding_id=f"emb-{thought_id}",
            owner_type="THOUGHT",
            owner_id=thought_id,
            model_name="memory",
            dimension=len(vector),
            vector_blob=struct.pack(f"{len(vector)}f", *vector),
            created_at="2026-01-01T00:00:00+00:00",
        )

    async def get_thought(self, thought_id: str) -> ThoughtRecord | None:
        return self.thoughts.get(thought_id)

    async def scope_partitions(self, *, lifecycle_status: str = "ACTIVE") -> list[ScopeKey]:
        self.calls.append("scope_partitions")
        keys = {
            scope_key_of_metadata(t.metadata or {})
            for t in self.thoughts.values()
            if t.lifecycle_status.value == lifecycle_status
        }
        return list(keys)

    async def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        filters: MetadataFilter | None = None,
    ) -> list[tuple[str, float]]:
        self.calls.append("search_similar")
        norm = math.sqrt(sum(x * x for x in query_vector))
        scored = []
        for thought_id, vector in self.vectors.items():
            thought = self.thoughts[thought_id]
            if thought.lifecycle_status is LifecycleStatus.ARCHIVED or not _passes(
                filters, thought
            ):
                continue
            other = math.sqrt(sum(x * x for x in vector))
            cosine = sum(a * b for a, b in zip(query_vector, vector, strict=True)) / (norm * other)
            if cosine > threshold:
                scored.append((thought_id, cosine))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    async def thought_exists_by_source(
        self,
        *,
        source: str,
        thought_type_value: str,
        filters: MetadataFilter | None = None,
    ) -> bool:
        self.calls.append("thought_exists_by_source")
        return any(
            t.source == source
            and t.thought_type.value == thought_type_value
            and _passes(filters, t)
            for t in self.thoughts.values()
        )

    # -- writes --------------------------------------------------------------

    async def create_edge(self, edge: EdgeRecord) -> EdgeRecord:
        for existing in self.edges.values():
            if (existing.from_thought_id, existing.to_thought_id, existing.edge_type) == (
                edge.from_thought_id,
                edge.to_thought_id,
                edge.edge_type,
            ):
                raise DuplicateEdgeError(
                    edge.from_thought_id, edge.to_thought_id, edge.edge_type.value
                )
        self.edges[edge.edge_id] = edge
        return edge

    async def create_thought(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.thoughts[thought.thought_id] = thought
        return thought

    async def delete_thought(self, thought_id: str) -> bool:
        return self.thoughts.pop(thought_id, None) is not None

    async def retire_orphan_reflections(self) -> int:
        return 0

    async def store_embedding(
        self, thought_id: str, vector: list[float], *, model_name: str = "memory"
    ) -> EmbeddingRecord:
        self.vectors[thought_id] = list(vector)
        record = await self.get_embedding(thought_id)
        assert record is not None
        return record

    @contextlib.asynccontextmanager
    async def suspend_auto_commit(self) -> AsyncIterator[None]:
        yield

    async def update_thought(
        self, thought_id: str, *, expected_revision: object = None, **changes: object
    ) -> ThoughtRecord:
        updated = ThoughtRecord.model_validate(
            {**self.thoughts[thought_id].model_dump(), **changes}
        )
        self.thoughts[thought_id] = updated
        return updated

    # -- helpers -------------------------------------------------------------

    def _select(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
    ) -> list[ThoughtRecord]:
        return [
            t
            for t in self.thoughts.values()
            if (lifecycle_status is None or t.lifecycle_status.value == lifecycle_status)
            and (thought_type is None or t.thought_type.value == thought_type)
            and (priority is None or t.priority.value == priority)
            and _passes(filters, t)
        ]
