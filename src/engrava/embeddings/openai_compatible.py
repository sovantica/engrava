"""OpenAICompatibleProvider — remote embedding via OpenAI-compatible API.

Requires the ``[embeddings-openai]`` extra (``httpx``).
Works with OpenAI, Azure OpenAI, and any compatible endpoint.

Related:
"""

from __future__ import annotations

import logging
import os
from typing import Any

from engrava.config_validation import require_positive_int
from engrava.domain.exceptions import EmbeddingDimensionUnknownError
from engrava.embeddings._retry import (
    DEFAULT_BASE_RETRY_DELAY_S,
    DEFAULT_MAX_ATTEMPTS,
    post_with_retry,
)

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.openai.com/v1"

#: The httpx phase timeout (seconds) of the client the provider builds.
_DEFAULT_TIMEOUT_S = 60.0

#: The most inputs OpenAI accepts in one embeddings request.
_DEFAULT_MAX_INPUTS_PER_REQUEST = 2048

#: The most tokens OpenAI accepts across the inputs of one embeddings request.
_DEFAULT_MAX_TOKENS_PER_REQUEST = 300_000


class OpenAICompatibleProvider:
    """Remote embedding provider using the OpenAI embeddings API.

    Communicates via ``httpx`` with any OpenAI-compatible endpoint.
    Connection is lazy — no network I/O in ``__init__``.

    Args:
        model_name: Embedding model to use.
        base_url: API base URL. Defaults to OpenAI's endpoint.
        api_key: Bearer token. Falls back to ``OPENAI_API_KEY`` env var.
        dimension: Expected vector dimensionality. Auto-detected on
            first call if not provided.
        max_attempts: Maximum number of attempts (initial request plus
            retries) for a single embeddings call when the endpoint
            returns a transient error. Keyword-only; defaults to ``3``.
            A value of ``1`` disables retrying.
        base_retry_delay_s: Base delay in seconds for the linear backoff
            between retries (the n-th retry waits ``base_retry_delay_s * n``
            seconds). Keyword-only; defaults to ``1.0``.
        max_inputs_per_request: The most texts ``embed_batch`` sends in one
            request; a longer batch is split into several requests and the
            vectors come back in input order. Keyword-only; at least ``1``;
            defaults to ``2048``, the limit OpenAI documents.
        max_tokens_per_request: The most tokens ``embed_batch`` sends in one
            request. A text counts as its UTF-8 byte length, which is never
            fewer than its tokens for a byte-level tokenizer (every token
            covers at least one byte), so a request built from texts that each
            fit stays under the endpoint's cap. The price is more requests
            than a tokenizer-exact count would make. A single text above the
            cap is sent alone, and the endpoint's own error surfaces.
            Keyword-only; at least ``1``; defaults to ``300000``, the limit
            OpenAI documents.
        timeout: The ``httpx`` timeout, in seconds, of the client this provider
            builds. Keyword-only; defaults to ``60.0``. It is a *phase*
            timeout (connect, read, write and pool each; the read timeout
            restarts with every chunk received), not a deadline for a whole
            call. ``None`` waits without a bound.

    Raises:
        ConfigError: If ``max_inputs_per_request`` or ``max_tokens_per_request``
            is not an integer of at least ``1``.

    Examples:
        >>> provider = OpenAICompatibleProvider(
        ...     model_name="text-embedding-3-small",
        ...     api_key="sk-test",
        ...     dimension=1536,
        ... )
        >>> provider.model_name
        'text-embedding-3-small'

    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        base_url: str = _DEFAULT_BASE_URL,
        api_key: str | None = None,
        dimension: int | None = None,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_retry_delay_s: float = DEFAULT_BASE_RETRY_DELAY_S,
        max_inputs_per_request: int = _DEFAULT_MAX_INPUTS_PER_REQUEST,
        max_tokens_per_request: int = _DEFAULT_MAX_TOKENS_PER_REQUEST,
        timeout: float | None = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._dimension: int | None = dimension
        self._client: Any = None
        self._timeout = timeout
        self._max_attempts = max(1, max_attempts)
        self._base_retry_delay_s = max(0.0, base_retry_delay_s)
        self._max_inputs_per_request = require_positive_int(
            max_inputs_per_request, "max_inputs_per_request"
        )
        self._max_tokens_per_request = require_positive_int(
            max_tokens_per_request, "max_tokens_per_request"
        )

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
                "httpx is required for OpenAICompatibleProvider. "
                "Install with: pip install engrava[embeddings-openai]"
            )
            raise ImportError(msg) from exc

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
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

    async def embed(self, text: str) -> list[float]:
        """Encode a single text via the OpenAI embeddings API.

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
        """Encode multiple texts via the OpenAI embeddings API.

        A batch that exceeds ``max_inputs_per_request`` texts or
        ``max_tokens_per_request`` tokens (see the class docstring for how a
        text is counted) is split into consecutive requests, each within both
        limits and each retried on its own; a single text over the token limit
        is the exception and is sent alone. The vectors come back in input
        order. An empty batch sends no request.

        Args:
            texts: List of input texts to embed.

        Returns:
            List of embedding vectors, in the order of ``texts``.

        Raises:
            RuntimeError: On API error, or when a response does not answer its own
                request (its indices are not ``0..n-1`` once each). The error of
                any one request fails the call; the vectors of the requests before
                it are dropped.

        """
        vectors: list[list[float]] = []
        for request_texts in self._split_into_requests(texts):
            vectors.extend(await self._request_embeddings(request_texts))
        return vectors

    def _split_into_requests(self, texts: list[str]) -> list[list[str]]:
        """Cut a batch into consecutive requests, each within both limits.

        A single text over the token limit is the exception: it is sent alone.
        Packs the texts in order, closing a request when the next text would
        take it over ``max_inputs_per_request`` texts or
        ``max_tokens_per_request`` tokens. A text above the token limit on its
        own gets a request of its own, between the requests for its neighbours.

        Args:
            texts: The batch, in order.

        Returns:
            The requests, in order; their concatenation is ``texts``.

        """
        requests: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0
        for text in texts:
            tokens = len(text.encode("utf-8"))
            if current and (
                len(current) >= self._max_inputs_per_request
                or current_tokens + tokens > self._max_tokens_per_request
            ):
                requests.append(current)
                current = []
                current_tokens = 0
            current.append(text)
            current_tokens += tokens
        if current:
            requests.append(current)
        return requests

    async def _request_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Send a batch embedding request to the API.

        The request is retried with linear backoff when the
        endpoint reports a transient failure -- a transport-level timeout
        or network error, or a transient HTTP status (see
        :data:`~engrava.embeddings._retry.RETRYABLE_STATUS_CODES`).
        Non-transient HTTP errors (for
        example ``400``/``401``/``404``) are surfaced immediately without
        a retry, and a transient failure that persists across every
        attempt is re-raised so the call still fails rather than looping
        forever. The number of attempts and the backoff base are
        configured on the provider (``max_attempts`` /
        ``base_retry_delay_s``). The loop is shared with
        :class:`~engrava.embeddings.ollama.OllamaProvider`
        (:func:`~engrava.embeddings._retry.post_with_retry`).

        Args:
            texts: Input texts.

        Returns:
            List of embedding vectors, ordered by input index.

        Raises:
            RuntimeError: On a non-retryable response, on a transient
                failure that persists across every attempt, or when the response
                does not answer this request (see :meth:`_parse_response`).

        """
        client = self._get_client()
        payload: dict[str, Any] = {
            "model": self._model_name,
            "input": texts,
        }

        response = await post_with_retry(
            client,
            "/embeddings",
            payload,
            max_attempts=self._max_attempts,
            base_retry_delay_s=self._base_retry_delay_s,
            label="OpenAI embeddings",
        )
        return self._parse_response(response, expected_count=len(texts))

    def _parse_response(
        self,
        response: Any,  # noqa: ANN401
        *,
        expected_count: int,
    ) -> list[list[float]]:
        """Parse a successful embeddings response into ordered vectors.

        The response must answer its own request: its items carry the indices
        ``0..expected_count-1``, each exactly once, in any order. A response that
        does not (short, long, or repeating an index) is refused here, before its
        vectors can be joined to those of another request and paired with the
        wrong inputs.

        Args:
            response: The ``httpx.Response`` from a ``200`` reply.
            expected_count: The number of inputs of the request it answers.

        Returns:
            List of embedding vectors, ordered by input index.

        Raises:
            RuntimeError: If the response's indices are not ``0..expected_count-1``
                exactly once each.

        """
        try:
            data = response.json()
        except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError alike
            msg = "OpenAI embeddings response does not answer its request: the body is not JSON."
            raise RuntimeError(msg) from exc
        embeddings_data = data.get("data", []) if isinstance(data, dict) else None
        if not isinstance(embeddings_data, list):
            msg = (
                "OpenAI embeddings response does not answer its request: the body is not "
                "an object whose 'data' is a list."
            )
            raise RuntimeError(msg)  # noqa: TRY004 -- the provider's one error for a response that is no answer
        # An index is an ``int`` and nothing else: ``False`` and ``0.0`` compare equal to 0,
        # and a missing or non-scalar index is no answer to any input.
        indices = [
            item.get("index") if isinstance(item, dict) else None for item in embeddings_data
        ]
        if (
            not all(type(index) is int for index in indices)
            or len(indices) != expected_count
            or set(indices) != set(range(expected_count))
        ):
            msg = (
                f"OpenAI embeddings response does not answer its request: expected "
                f"{expected_count} item(s) indexed 0..{expected_count - 1} once each, "
                f"got {len(indices)} item(s)."
            )
            raise RuntimeError(msg)
        # Sort by index to ensure correct ordering
        embeddings_data.sort(key=lambda x: x["index"])
        vectors: list[list[float]] = [item["embedding"] for item in embeddings_data]

        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])

        return vectors
