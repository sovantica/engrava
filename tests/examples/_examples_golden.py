"""The complete loaded value of each example configuration, pinned.

``examples/*.yaml`` are read by users as the shape of a working configuration, so each of the four
files is loaded with ``engrava.config.load_config`` and the whole loaded object, every field
including the defaults the file does not set, is compared for equality with the value written
here. A change to any field of any example fails, and whoever changes an example, or a default
that an example inherits, updates the value in the same commit. The value is a plain dict built
from the loaded object by :func:`loaded_dict`: a path is its text, a set is a sorted list.

``DEFAULTS`` is the loaded value of a configuration that sets only the database; each file's
golden is that, with what the file sets on top of it. The composition is only the notation: each
golden is a complete dict, and equality with it pins every field.
"""

from __future__ import annotations

import dataclasses
from pathlib import PurePath
from typing import Any


def loaded_dict(value: Any) -> Any:  # noqa: ANN401
    """Return a loaded configuration as plain data: dicts, lists, text, numbers and ``None``."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: loaded_dict(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, set | frozenset):
        return sorted(value)
    if isinstance(value, tuple | list):
        return [loaded_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: loaded_dict(item) for key, item in value.items()}
    return value


#: A configuration that sets only the database path: every other field at its default.
DEFAULTS: dict[str, Any] = {
    "database_path": "engrava.db",
    "wal_mode": True,
    "hooks_class": None,
    "vector_backend": "numpy",
    "embedding_dimension": 384,
    "dreaming": None,
    "hygiene_policy": None,
    "embeddings": None,
    "search": {
        "default_fts_weight": 0.3,
        "default_vector_weight": 0.55,
        "default_recency_weight": 0.1,
        "default_priority_weight": 0.05,
        "default_graph_weight": 0.0,
        "recency_half_life": 50,
        "recency_now_half_life_seconds": 604800,
        "priority_boost_p1": 1.0,
        "priority_boost_p2": 0.6,
        "priority_boost_p3": 0.3,
        "priority_boost_p4": 0.0,
        "graph_edge_decay": 0.5,
        "max_neighbors_per_candidate": 5,
        "reflection_boost": 1.0,
        "graph_expansion_enabled": True,
        "graph_expansion_top_n": 5,
        "graph_expansion_propagation_factor": 0.7,
        "graph_expansion_max_sources_per_reflection": 20,
        "graph_expansion_reflection_source_ceiling": 50,
        "reflection_topk_cap": 0.3,
        "collapse_pool_factor": 4,
        "vec0_overfetch_factor": 4,
    },
    "services": None,
    "journal": {"enabled": False, "verify_on_open": False},
    "ttl": {"strategy": "archive", "check_every_n_operations": 0, "default_ttl_seconds": None},
    "metrics": {"window_size": 1000, "enabled": True},
    "ingest": {"deduplication_enabled": True},
    "derive": {"enabled": False, "on_error": "log", "max_derived_per_source": 32},
    "extension_manifest_paths": [],
    "extension_discover": False,
}

#: ``config.yaml``: the reference configuration; it turns dreaming consolidation on.
CONFIG_YAML: dict[str, Any] = {
    **DEFAULTS,
    "dreaming": {
        "enabled": True,
        "schedule_every_n_cycles": 100,
        "promote_threshold": 0.55,
        "signals": {
            "recency": 0.25,
            "staleness": 0.2,
            "confirmation": 0.2,
            "confidence": 0.15,
            "frequency": 0.2,
            "action_outcome": 0.15,
        },
        "gates": {
            "min_confirmations": 2,
            "min_age_cycles": 1,
            "max_promoted_per_run": 20,
            "allow_zero_confirmation": True,
            "min_cluster_size": 3,
            "cluster_similarity_threshold": 0.7,
            "cluster_algorithm": "lpa",
            "enable_reflections": True,
            "cold_start_clustering": False,
            "cluster_allowed_types": ["OBSERVATION"],
            "clustering_min_new_candidates": 50,
            "max_cluster_size": 200,
            "cluster_quality_gating_enabled": True,
            "cluster_quality_persona_threshold": 0.75,
            "cluster_quality_cohesion_threshold": 0.4,
            "cluster_quality_external_homogeneity_threshold": 0.95,
            "cluster_quality_ne_consistency_threshold": 0.6,
            "cluster_quality_require_meaningful_keyphrases": True,
        },
        "candidates_limit": 200,
        "edges": {"enabled": True, "top_k": 1, "min_similarity": 0.7, "edge_weight_factor": 0.5},
        "clustering_backend": "numpy",
        "top_keyphrases_count": 3,
        "top_member_excerpts_count": 5,
        "member_excerpt_max_chars": 150,
        "max_p1_fraction": 0.05,
        "promote_targets": "OBS_ONLY",
        "reflection_default_priority": "P2",
        "eligible_perspectives": None,
        "self_filter_mode": "any",
        "min_source_confidence": "low",
        "excluded_content_types": ["code"],
        "eligible_content_types": None,
        "boilerplate_threshold": 0.3,
        "boilerplate_min_corpus_size": 5,
        "boilerplate_min_keyphrases_per_refl": 1,
        "access_tracking_enabled": True,
        "implementation": "engrava.extensions.dreaming.DreamingExtension",
    },
}

#: ``profile-local.yaml``: a local sentence-transformer, so automatic embedding is on.
PROFILE_LOCAL: dict[str, Any] = {
    **DEFAULTS,
    "embeddings": {
        "provider": "sentence-transformer",
        "model": "all-MiniLM-L6-v2",
        "auto_embed": True,
        "require_embedding": False,
        "device": "cpu",
        "batch_size": 32,
        "base_url": None,
        "api_key": None,
        "query_prefix": None,
        "document_prefix": None,
    },
}

#: ``profile-network-ollama.yaml``: an Ollama server, 768-dimensional vectors.
PROFILE_NETWORK_OLLAMA: dict[str, Any] = {
    **DEFAULTS,
    "embedding_dimension": 768,
    "embeddings": {
        "provider": "ollama",
        "model": "nomic-embed-text",
        "auto_embed": True,
        "require_embedding": False,
        "device": "cpu",
        "batch_size": 32,
        "base_url": "http://localhost:11434",
        "api_key": None,
        "query_prefix": None,
        "document_prefix": None,
    },
}

#: ``profile-lexical.yaml``: no embedding provider and no dreaming; everything else is a default.
PROFILE_LEXICAL: dict[str, Any] = dict(DEFAULTS)

#: The golden value of each example file, by file name.
GOLDENS: dict[str, dict[str, Any]] = {
    "config.yaml": CONFIG_YAML,
    "profile-lexical.yaml": PROFILE_LEXICAL,
    "profile-local.yaml": PROFILE_LOCAL,
    "profile-network-ollama.yaml": PROFILE_NETWORK_OLLAMA,
}
