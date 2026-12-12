"""The exact stderr lines ``engrava recall`` prints, written out once for the tests."""

from __future__ import annotations

N1_LINE = (
    "Note: recall did not use vector search because no embedding provider is configured. "
    "To search by meaning, set one up: https://docs.engrava.ai/guides/embeddings/ . To hide "
    "this note on a database at the current schema, put it under database.path and "
    "default_vector_weight: 0 under search in an engrava.yaml, and run engrava --config "
    "engrava.yaml recall ... without --db or ENGRAVA_DB."
)
N2_LINE = (
    "Note: vector search returned no matches and the store has no embedding rows. Embeddings "
    "are stored automatically with a provider and embeddings.auto_embed: true, by "
    "backfill_embeddings() with a provider, or by store_embedding() with your own vectors: "
    "https://docs.engrava.ai/guides/embeddings/"
)
