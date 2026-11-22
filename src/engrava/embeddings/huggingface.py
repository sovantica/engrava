"""HuggingFaceProvider — remote embedding via HuggingFace Inference API.

Requires the ``[embeddings-hf]`` extra (``huggingface_hub``).

Optional asymmetric role prefixes (``query_prefix`` / ``document_prefix``)
support instruction-tuned models (E5, BGE, GTE). A configured prefix is
prepended to the text before feature extraction; a long document whose text
plus prefix exceeds the model's ``max_seq_length`` truncates exactly as an
unprefixed over-length input would — no special reservation is made for the
prefix.

Related:
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from engrava.domain.exceptions import EmbeddingDimensionUnknownError

logger = logging.getLogger(__name__)

#: The ``InferenceClient`` phase timeout (seconds), the same as the Ollama provider's.
#: Hosted inference may load a cold model before it answers, which a shorter one would cut.
_DEFAULT_TIMEOUT_S = 120.0


class HuggingFaceProvider:
    """Embedding provider using the HuggingFace Inference API.

    Uses ``huggingface_hub.InferenceClient`` for feature-extraction.
    The client is synchronous, so calls are wrapped via
    ``asyncio.to_thread()``. A batch makes one such call per text, awaited in
    order, so cancelling the awaiting task stops the batch after the request
    already in flight. This provider does not retry.

    Args:
        model_name: HuggingFace model identifier.
        api_key: HuggingFace API token. Falls back to ``HF_TOKEN`` env var.
        dimension: Expected vector dimensionality. Auto-detected on first call.
        query_prefix: Optional instruction prefix prepended to a search
            query before encoding (e.g. ``"query: "``). Keyword-only. Empty
            by default — an empty prefix is a literal passthrough, so the
            role-aware path is byte-identical to the plain ``embed`` path.
            Only a non-empty prefix is prepended.
        document_prefix: Optional instruction prefix prepended to a stored
            document before encoding (e.g. ``"passage: "``). Keyword-only.
            Empty by default, with the same passthrough guarantee.
        timeout: The ``InferenceClient`` timeout, in seconds, of the inference
            request. Keyword-only; defaults to ``120.0``. It is an ``httpx``
            *phase* timeout (connect, read, write and pool each; the read timeout
            restarts with every chunk received), not a deadline for a whole call;
            a request that times out raises ``huggingface_hub``'s
            ``InferenceTimeoutError``. ``None`` waits without a bound. For a
            model named by id, huggingface_hub first looks the model up through
            its own process-wide HTTP session, which has no timeout and is shared
            with other code in the process; this argument does not reach that
            lookup. Pass an endpoint URL as ``model_name`` to skip it.

    Examples:
        >>> provider = HuggingFaceProvider(dimension=384)
        >>> provider.model_name
        'sentence-transformers/all-MiniLM-L12-v2'

    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L12-v2",
        api_key: str | None = None,
        dimension: int | None = None,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        timeout: float | None = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key or os.environ.get("HF_TOKEN", "")
        self._dimension: int | None = dimension
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._timeout = timeout
        self._client: Any = None

    def _get_client(self) -> Any:  # noqa: ANN401
        """Lazy-create the HuggingFace InferenceClient.

        Returns:
            A ``huggingface_hub.InferenceClient`` instance.

        Raises:
            ImportError: If ``huggingface_hub`` is not installed.

        """
        if self._client is not None:
            return self._client

        try:
            from huggingface_hub import InferenceClient  # noqa: PLC0415
        except ImportError as exc:
            msg = (
                "huggingface_hub is required for HuggingFaceProvider. "
                "Install with: pip install engrava[embeddings-hf]"
            )
            raise ImportError(msg) from exc

        self._client = InferenceClient(token=self._api_key, timeout=self._timeout)
        return self._client

    async def aclose(self) -> None:
        """Release the inference client this provider built, if it built one.

        Idempotent, and a no-op for a provider that never made a request. The
        client's own ``close()`` is called where the installed huggingface_hub
        has one; the hub shares one HTTP session per process, so there is no
        connection of this provider's own to close. The provider stays usable:
        it builds a new client when it next needs one.

        """
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if callable(close):
            close()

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

    def _embed_sync(self, text: str) -> list[float]:
        """Encode a single text synchronously.

        Args:
            text: Input text.

        Returns:
            Embedding vector.

        """
        client = self._get_client()
        result = client.feature_extraction(text, model=self._model_name)
        # feature_extraction returns numpy array or list
        vec: list[float] = result.tolist() if hasattr(result, "tolist") else list(result)
        # Handle nested arrays (some models return [[...]])
        if vec and isinstance(vec[0], list):
            vec = vec[0]
        if self._dimension is None:
            self._dimension = len(vec)
        return vec

    async def embed(self, text: str) -> list[float]:
        """Encode a single text via the HuggingFace Inference API.

        Args:
            text: Input text to embed.

        Returns:
            Embedding vector as a list of floats.

        """
        return await asyncio.to_thread(self._embed_sync, text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple texts via the HuggingFace Inference API.

        Makes one request per text, in order, each awaited on its own worker-thread
        hop. A cancellation of the awaiting task is therefore seen between two
        texts: the request already in flight finishes, and none is sent after it.
        The first failure raises its own exception, and no later text is sent.

        Args:
            texts: List of input texts to embed.

        Returns:
            List of embedding vectors, in the order of ``texts``.

        """
        return [await self.embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        """Encode a search query, applying the query-role prefix.

        With an empty ``query_prefix`` (the default) this delegates to the
        plain :meth:`embed` path — byte-identical output, no concatenation.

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
        plain :meth:`embed` path — byte-identical output, no concatenation.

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
