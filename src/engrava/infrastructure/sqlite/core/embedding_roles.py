"""Query-text embedding, dispatched by embedding-provider role.

Moved out of ``SqliteEngravaCore`` as the one member of its role-dispatch
family retrieval needs directly. The rest of that family --
``_role_prefixes``, ``_document_prefix_fingerprint``, ``_embed_document`` and
``_embed_documents_batch`` -- stays in ``engrava_core``, where facade
embedding code and ``cli/main.py`` use it, and joins this module with the
EmbeddingIndex step, a later change.
"""

from __future__ import annotations

from engrava.domain.protocols.embedding_provider import RoleAwareEmbeddingProvider


async def _embed_query(provider: object, text: str) -> list[float]:
    """Embed a query, using the role-aware path when the provider has it.

    Dispatches by the full :class:`RoleAwareEmbeddingProvider` capability: a
    provider that satisfies it encodes ``text`` with its query-role prefix;
    any other provider (including one that implements the capability only
    partially) falls back to plain ``embed`` — byte-identical to before this
    capability existed. Using the whole-capability check keeps dispatch
    consistent with :func:`_role_prefixes` and the recorded query-prefix
    pairing.

    Args:
        provider: The embedding provider.
        text: The query text to embed.

    Returns:
        The embedding vector.

    """
    if isinstance(provider, RoleAwareEmbeddingProvider):
        return await provider.embed_query(text)
    return await provider.embed(text)  # type: ignore[attr-defined,no-any-return]  # the non-role-aware branch: an untyped provider protocol
