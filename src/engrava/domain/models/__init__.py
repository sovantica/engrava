"""Core domain models — frozen Pydantic entities."""

from engrava.domain.models.action import ActionRecord
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.embedding import EmbeddingBackfillResult, EmbeddingRecord
from engrava.domain.models.filters import (
    FieldOp,
    FieldPredicate,
    FilterScalar,
    MetadataFilter,
    ValidTime,
    VisibilityQueryFilter,
)
from engrava.domain.models.metrics import (
    EdgeCounts,
    EmbeddingCoverage,
    EngravaMetrics,
    LatencyHistogram,
    StorageFootprint,
    ThoughtCounts,
)
from engrava.domain.models.provenance import ProvenanceContext
from engrava.domain.models.search import HybridSearchResult
from engrava.domain.models.supersession import SupersessionResult
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.domain.models.ttl import CleanupResult, CleanupStrategy

__all__ = [
    "ActionRecord",
    "CleanupResult",
    "CleanupStrategy",
    "EdgeCounts",
    "EdgeRecord",
    "EmbeddingBackfillResult",
    "EmbeddingCoverage",
    "EmbeddingRecord",
    "EngravaMetrics",
    "FieldOp",
    "FieldPredicate",
    "FilterScalar",
    "HybridSearchResult",
    "LatencyHistogram",
    "MetadataFilter",
    "MetadataValue",
    "ProvenanceContext",
    "StorageFootprint",
    "SupersessionResult",
    "ThoughtCounts",
    "ThoughtRecord",
    "ValidTime",
    "VisibilityQueryFilter",
]
