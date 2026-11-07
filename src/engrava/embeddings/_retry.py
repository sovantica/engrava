"""The retry loop the remote embedding providers share.

``OllamaProvider`` and ``OpenAICompatibleProvider`` post one JSON payload to an endpoint and read
the vectors from the reply. Both retry the same transient failures, the same way, through
:func:`post_with_retry`; each keeps its own request path, message label and response parsing.

Requires ``httpx``, imported when a request is made, as the providers themselves import it.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

#: Number of attempts (initial try + retries) for a transient failure.
#: The default of 3 leaves the success path at a single request while
#: absorbing a couple of consecutive transient blips.
DEFAULT_MAX_ATTEMPTS = 3

#: Base delay (seconds) for the linear backoff between retries.
DEFAULT_BASE_RETRY_DELAY_S = 1.0

#: HTTP status codes treated as transient and therefore retryable:
#: request timeout, conflict, too-early, rate limit, and the standard
#: 5xx server / gateway errors. Any other non-2xx status is surfaced
#: immediately without a retry.
RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

_HTTP_OK = 200


async def post_with_retry(
    client: Any,  # noqa: ANN401 -- an ``httpx.AsyncClient``, or a test double with ``post``
    path: str,
    payload: dict[str, Any],
    *,
    max_attempts: int,
    base_retry_delay_s: float,
    label: str,
) -> httpx.Response:
    """Post *payload* to *path*, retrying a transient failure with linear backoff.

    A transport-level timeout or network error (``httpx.TimeoutException``,
    ``httpx.NetworkError``) and a transient HTTP status (see
    :data:`RETRYABLE_STATUS_CODES`) are retried while attempts remain; the n-th retry waits
    ``base_retry_delay_s * n`` seconds, and a delay of zero does not sleep. Any other
    non-``200`` status is surfaced at once. Anything else the client raises, for example
    ``httpx.RemoteProtocolError``, propagates unchanged and is not retried.

    A transport failure that persists across every attempt becomes a ``RuntimeError`` chained
    to the ``httpx`` exception; its message carries the exception's class name only, never its
    text, and never a request header, so no credential is exposed.

    Args:
        client: The ``httpx.AsyncClient`` to post with.
        path: The request path, relative to the client's base URL.
        payload: The JSON body.
        max_attempts: The most attempts, the first included. ``1`` disables retrying.
        base_retry_delay_s: The base of the linear backoff, in seconds.
        label: What the failure messages name, for example ``"Ollama embed"``.

    Returns:
        The ``200`` response.

    Raises:
        RuntimeError: On a status that is not retryable, on a retryable status that persists
            across every attempt, or on a transport failure that does.

    """
    import httpx  # noqa: PLC0415

    for attempt in range(1, max_attempts + 1):
        try:
            response: httpx.Response = await client.post(path, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            # Transport-level transient error (read timeout, connection reset, ...). The
            # exception text carries the request target, never the request headers, but the
            # message uses the class name alone all the same.
            if attempt >= max_attempts:
                msg = f"{label} API request failed after {attempt} attempt(s): {type(exc).__name__}"
                raise RuntimeError(msg) from exc
            await _sleep_before_retry(base_retry_delay_s, attempt)
            continue

        if response.status_code == _HTTP_OK:
            return response

        if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
            await _sleep_before_retry(base_retry_delay_s, attempt)
            continue

        # Non-retryable status, or the final attempt of a retryable one: surface the error.
        # The message carries the status code and the response body only, never the
        # request's authorization header.
        msg = f"{label} API error {response.status_code}: {response.text}"
        raise RuntimeError(msg)

    # Unreachable: the loop either returns or raises on every path. Present
    # so the function provably never falls through without a value.
    msg = f"{label} API request exhausted all attempts"  # pragma: no cover
    raise RuntimeError(msg)  # pragma: no cover


async def _sleep_before_retry(base_retry_delay_s: float, attempt: int) -> None:
    """Sleep with linear backoff before the next retry attempt.

    Args:
        base_retry_delay_s: The base delay, in seconds.
        attempt: The 1-based number of the attempt that just failed. The delay scales
            linearly with it (``base_retry_delay_s * attempt``).

    """
    delay = base_retry_delay_s * attempt
    if delay > 0:
        await asyncio.sleep(delay)
