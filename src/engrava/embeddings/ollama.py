"""OllamaProvider — local/remote embedding via Ollama API.

Requires the ``[embeddings-ollama]`` extra (``httpx``).

Optional asymmetric role prefixes (``query_prefix`` / ``document_prefix``)
support instruction-tuned models such as ``nomic-embed-text``. A configured
prefix is prepended to the text before it is sent to the embed endpoint; a
long document whose text plus prefix exceeds the model's context window
truncates exactly as an unprefixed over-length input would — no special
reservation is made for the prefix.

Related:
"""

from __future__ import annotations

import logging
from typing import Any

from engrava.domain.exceptions import EmbeddingDimensionUnknownError
from engrava.embeddings._retry import (
    DEFAULT_BASE_RETRY_DELAY_S,
    DEFAULT_MAX_ATTEMPTS,
    post_with_retry,
)

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://localhost:11434"

#: The httpx phase timeout (seconds) of the client the provider builds.
_DEFAULT_TIMEOUT_S = 120.0


class OllamaProvider:
    """Embedding provider using the Ollama ``/api/embed`` endpoint.

    Communicates via ``httpx``. Connection is lazy — no network I/O
    in ``__init__``.

    Args:
        model_name: Ollama model name (e.g. ``"nomic-embed-text"``).
        base_url: Ollama server URL. Defaults to ``http://localhost:11434``.
        dimension: Expected vector dimensionality. Auto-detected on first call.
        query_prefix: Optional instruction prefix prepended to a search
            query before encoding (e.g. ``"search_query: "``). Keyword-only.
            Empty by default — an empty prefix is a literal passthrough, so
            the role-aware path is byte-identical to the plain ``embed`` path.
            Only a non-empty prefix is prepended.
        document_prefix: Optional instruction prefix prepended to a stored
            document before encoding (e.g. ``"search_document: "``).
            Keyword-only. Empty by default, with the same passthrough
            guarantee.
        timeout: The ``httpx`` timeout, in seconds, of the client this provider
            builds. Keyword-only; defaults to ``120.0``. It is a *phase*
            timeout (connect, read, write and pool each; the read timeout
            restarts with every chunk received), not a deadline for a whole
            call. ``None`` waits without a bound.
        max_attempts: Maximum number of attempts (initial request plus
            retries) for a single embed call when the server returns a
            transient error. Keyword-only; defaults to ``3``. A value of ``1``
            disables retrying. Retried exactly as
            :class:`~engrava.embeddings.openai_compatible.OpenAICompatibleProvider`
            retries.
        base_retry_delay_s: Base delay in seconds for the linear backoff
            between retries (the n-th retry waits ``base_retry_delay_s * n``
            seconds). Keyword-only; defaults to ``1.0``.

    Examples:
        >>> provider = OllamaProvider(dimension=768)
        >>> provider.model_name
        'nomic-embed-text'

    """

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = _DEFAULT_BASE_URL,
        dimension: int | None = None,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        timeout: float | None = _DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_retry_delay_s: float = DEFAULT_BASE_RETRY_DELAY_S,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._dimension: int | None = dimension
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._timeout = timeout
        self._max_attempts = max(1, max_attempts)
        self._base_retry_delay_s = max(0.0, base_retry_delay_s)
        self._client: Any = None

    def _get_client(self) -> Any:  # noqa: ANN401
        """Lazy-create the httpx async client.

        Returns:
            An ``httpx.AsyncClient`` instance.

        Raises:
            ImportError: If ``httpx`` is not installed.

        """
        if self._client is not None:
            return self._client

        try:
            import httpx  # noqa: PLC0415
        except ImportError as exc:
            msg = (
                "httpx is required for OllamaProvider. "
                "Install with: pip install engrava[embeddings-ollama]"
            )
            raise ImportError(msg) from exc

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
        )
        return self._client

    async def aclose(self) -> None:
        """Close the HTTP client this provider built, if it built one.

        Idempotent, and a no-op for a provider that never made a request. The
        provider stays usable: it builds a new client when it next needs one.

        """
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimensionality.

        Returns:
            Vector dimension.

        Raises:
            EmbeddingDimensionUnknownError: If dimension was not set and no
                embeddings have been generated yet (a ``RuntimeError``).

        """
        if self._dimension is None:
            msg = (
                "Dimension not yet known. Either set dimension in the constructor "
                "or call embed() first."
            )
            raise EmbeddingDimensionUnknownError(msg)
        return self._dimension

    @property
    def model_name(self) -> str:
        """Return the model name.

        Returns:
            Model identifier string.

        """
        return self._model_name

    @property
    def query_prefix(self) -> str:
        """Return the query-role prefix (empty string when disabled)."""
        return self._query_prefix

    @property
    def document_prefix(self) -> str:
        """Return the document-role prefix (empty string when disabled)."""
        return self._document_prefix

    async def embed(self, text: str) -> list[float]:
        """Encode a single text via the Ollama embed API.

        Args:
            text: Input text to embed.

        Returns:
            Embedding vector as a list of floats.

        Raises:
            RuntimeError: On API error.

        """
        results = await self._request_embeddings([text])
        return results[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple texts via the Ollama embed API.

        Args:
            texts: List of input texts to embed.

        Returns:
            List of embedding vectors.

        Raises:
            RuntimeError: On API error.

        """
        return await self._request_embeddings(texts)

    async def embed_query(self, text: str) -> list[float]:
        """Encode a search query, applying the query-role prefix.

        With an empty ``query_prefix`` (the default) this delegates to the
        plain :meth:`embed` path, so the text is passed on unchanged, with no
        concatenation.

        Args:
            text: The query text to embed.

        Returns:
            Embedding vector as a list of floats.

        """
        if not self._query_prefix:
            return await self.embed(text)
        return await self.embed(self._query_prefix + text)

    async def embed_document(self, text: str) -> list[float]:
        """Encode a stored document, applying the document-role prefix.

        With an empty ``document_prefix`` (the default) this delegates to the
        plain :meth:`embed` path, so the text is passed on unchanged, with no
        concatenation.

        Args:
            text: The document text to embed.

        Returns:
            Embedding vector as a list of floats.

        """
        if not self._document_prefix:
            return await self.embed(text)
        return await self.embed(self._document_prefix + text)

    async def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple queries, applying the query-role prefix to each.

        Args:
            texts: The query texts to embed.

        Returns:
            List of embedding vectors.

        """
        if not self._query_prefix:
            return await self.embed_batch(texts)
        return await self.embed_batch([self._query_prefix + t for t in texts])

    async def embed_document_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple documents, applying the document-role prefix.

        Args:
            texts: The document texts to embed.

        Returns:
            List of embedding vectors.

        """
        if not self._document_prefix:
            return await self.embed_batch(texts)
        return await self.embed_batch([self._document_prefix + t for t in texts])

    async def _request_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Send an embedding request to the Ollama API.

        A transient failure is retried with linear backoff, exactly as the
        OpenAI-compatible provider retries (see
        :func:`~engrava.embeddings._retry.post_with_retry`); the number of
        attempts and the backoff base are configured on the provider
        (``max_attempts`` / ``base_retry_delay_s``).

        Args:
            texts: Input texts.

        Returns:
            List of embedding vectors.

        Raises:
            RuntimeError: On a response that is not retryable or that stays
                transient across every attempt, or on a transport failure that
                persists across every attempt.

        """
        client = self._get_client()
        payload: dict[str, Any] = {
            "model": self._model_name,
            "input": texts,
        }

        response = await post_with_retry(
            client,
            "/api/embed",
            payload,
            max_attempts=self._max_attempts,
            base_retry_delay_s=self._base_retry_delay_s,
            label="Ollama embed",
        )
        data = response.json()
        vectors: list[list[float]] = data.get("embeddings", [])

        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])

        return vectors
