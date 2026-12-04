"""Ollama and the OpenAI-compatible provider retry the same transient failures the same way.

Both providers post through one shared helper over a scripted ``httpx.MockTransport`` with
``asyncio.sleep`` patched, so a run takes no time and the delays can be read off. The retried
statuses, the retried transport errors, the linear delay and the conversion of an exhausted
transport error to a ``RuntimeError`` chained to the ``httpx`` exception are the same for both;
each provider keeps its own message prefix and its own response parsing.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from engrava import OllamaProvider
from engrava.embeddings.openai_compatible import OpenAICompatibleProvider

VECTOR = [0.25, 0.5]
BODY = "upstream said no"
PREFIX = {"ollama": "Ollama embed", "openai": "OpenAI embeddings"}
PROVIDERS = tuple(PREFIX)
RETRYABLE = (408, 409, 425, 429, 500, 502, 503, 504)
NOT_RETRYABLE = (400, 401, 404, 422)
API_KEY = "sk-canary-token-value"


def _provider(kind: str, **kwargs: Any) -> OllamaProvider | OpenAICompatibleProvider:  # noqa: ANN401
    if kind == "ollama":
        return OllamaProvider(dimension=2, **kwargs)
    return OpenAICompatibleProvider(api_key=API_KEY, dimension=2, **kwargs)


class Script:
    """A scripted server: each request takes the next step; the last step repeats.

    A step is a status code, ``"ok"``, or an exception instance to raise from the transport.
    """

    def __init__(self, *steps: int | str | Exception) -> None:
        self._steps = list(steps)
        self.requests: list[httpx.Request] = []
        self.raised: list[Exception] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self._steps.pop(0) if len(self._steps) > 1 else self._steps[0]
        if isinstance(step, Exception):
            self.raised.append(step)
            raise step
        if step == "ok":
            return httpx.Response(
                200, json={"embeddings": [VECTOR], "data": [{"index": 0, "embedding": VECTOR}]}
            )
        return httpx.Response(int(step), text=BODY)


class Outcome:
    """What one ``embed`` call over a script did."""

    def __init__(self) -> None:
        self.vector: list[float] | None = None
        self.error: BaseException | None = None
        self.sleeps: list[float] = []


async def run(kind: str, script: Script, **kwargs: Any) -> Outcome:  # noqa: ANN401
    """Embed once through a provider of *kind* whose client talks to *script*."""
    provider = _provider(kind, **kwargs)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(script), base_url="http://embeddings.test"
    )
    outcome = Outcome()
    with patch("asyncio.sleep", new=AsyncMock()) as sleep:
        try:
            outcome.vector = await provider.embed("hello")
        except Exception as error:  # noqa: BLE001 -- the outcome is what the test reads
            outcome.error = error
    outcome.sleeps = [call.args[0] for call in sleep.await_args_list]
    await provider._client.aclose()
    return outcome


@pytest.mark.parametrize("kind", PROVIDERS)
class TestARetriedFailure:
    @pytest.mark.parametrize("status", RETRYABLE)
    async def test_a_transient_status_is_retried_once_then_succeeds(
        self, kind: str, status: int
    ) -> None:
        script = Script(status, "ok")

        outcome = await run(kind, script)

        assert len(script.requests) == 2
        assert outcome.error is None
        assert outcome.vector == VECTOR
        assert outcome.sleeps == [1.0]

    @pytest.mark.parametrize("status", NOT_RETRYABLE)
    async def test_any_other_status_fails_at_once(self, kind: str, status: int) -> None:
        script = Script(status, "ok")

        outcome = await run(kind, script)

        assert len(script.requests) == 1
        assert outcome.sleeps == []
        assert isinstance(outcome.error, RuntimeError)
        assert str(outcome.error) == f"{PREFIX[kind]} API error {status}: {BODY}"

    async def test_a_read_timeout_then_a_connect_error_then_success_takes_three_requests(
        self, kind: str
    ) -> None:
        script = Script(httpx.ReadTimeout("slow"), httpx.ConnectError("refused"), "ok")

        outcome = await run(kind, script)

        assert len(script.requests) == 3
        assert outcome.error is None
        assert outcome.vector == VECTOR
        assert outcome.sleeps == [1.0, 2.0]

    async def test_a_status_that_persists_fails_after_three_requests(self, kind: str) -> None:
        script = Script(503)

        outcome = await run(kind, script)

        assert len(script.requests) == 3
        assert outcome.sleeps == [1.0, 2.0]
        assert isinstance(outcome.error, RuntimeError)
        assert str(outcome.error) == f"{PREFIX[kind]} API error 503: {BODY}"

    async def test_a_read_timeout_that_persists_is_a_runtime_error_chained_to_it(
        self, kind: str
    ) -> None:
        script = Script(httpx.ReadTimeout("the secret host timed out"))

        outcome = await run(kind, script)

        assert len(script.requests) == 3
        assert outcome.sleeps == [1.0, 2.0]
        assert isinstance(outcome.error, RuntimeError)
        assert type(outcome.error) is RuntimeError
        assert outcome.error.__cause__ is script.raised[-1]
        assert isinstance(outcome.error.__cause__, httpx.ReadTimeout)
        failed = f"{PREFIX[kind]} API request failed after 3 attempt(s)"
        assert str(outcome.error) == f"{failed}: ReadTimeout"

    async def test_a_connect_error_that_persists_names_its_class(self, kind: str) -> None:
        script = Script(httpx.ConnectError("refused"))

        outcome = await run(kind, script)

        assert len(script.requests) == 3
        assert isinstance(outcome.error, RuntimeError)
        assert outcome.error.__cause__ is script.raised[-1]
        failed = f"{PREFIX[kind]} API request failed after 3 attempt(s)"
        assert str(outcome.error) == f"{failed}: ConnectError"

    async def test_a_dropped_connection_is_not_retried(self, kind: str) -> None:
        dropped = httpx.RemoteProtocolError("server disconnected")
        script = Script(dropped, "ok")

        outcome = await run(kind, script)

        assert len(script.requests) == 1
        assert outcome.sleeps == []
        assert outcome.error is dropped

    async def test_one_attempt_disables_retrying(self, kind: str) -> None:
        script = Script(503, "ok")

        outcome = await run(kind, script, max_attempts=1)

        assert len(script.requests) == 1
        assert outcome.sleeps == []
        assert isinstance(outcome.error, RuntimeError)

    async def test_a_zero_delay_does_not_sleep(self, kind: str) -> None:
        script = Script(503, 503, "ok")

        outcome = await run(kind, script, base_retry_delay_s=0)

        assert len(script.requests) == 3
        assert outcome.sleeps == []
        assert outcome.vector == VECTOR

    async def test_the_delay_is_linear_in_the_attempt(self, kind: str) -> None:
        script = Script(503)

        outcome = await run(kind, script, max_attempts=4, base_retry_delay_s=0.5)

        assert len(script.requests) == 4
        assert outcome.sleeps == [0.5, 1.0, 1.5]

    async def test_a_success_is_one_request(self, kind: str) -> None:
        script = Script("ok")

        outcome = await run(kind, script)

        assert len(script.requests) == 1
        assert outcome.sleeps == []
        assert outcome.vector == VECTOR

    async def test_the_error_never_carries_the_credential(self, kind: str) -> None:
        script = Script(httpx.ReadTimeout("slow"))

        outcome = await run(kind, script)

        message = str(outcome.error)
        assert API_KEY not in message
        assert "Authorization" not in message
        assert "Bearer" not in message


@pytest.mark.parametrize("kind", PROVIDERS)
async def test_a_batch_is_retried_as_one_request(kind: str) -> None:
    script = Script(503, "ok")
    provider = _provider(kind)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(script), base_url="http://embeddings.test"
    )

    with patch("asyncio.sleep", new=AsyncMock()):
        vectors = await provider.embed_batch(["a"])

    assert vectors == [VECTOR]
    assert len(script.requests) == 2
    await provider._client.aclose()


class TestOllamaRetryArguments:
    def test_the_defaults_are_the_openai_compatible_ones(self) -> None:
        ollama = OllamaProvider()
        openai = OpenAICompatibleProvider(api_key="sk-test")

        assert (ollama._max_attempts, ollama._base_retry_delay_s) == (3, 1.0)
        assert (openai._max_attempts, openai._base_retry_delay_s) == (3, 1.0)

    def test_the_arguments_are_floored_as_the_other_provider_floors_them(self) -> None:
        provider = OllamaProvider(max_attempts=0, base_retry_delay_s=-2.0)

        assert provider._max_attempts == 1
        assert provider._base_retry_delay_s == 0.0

    def test_they_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            OllamaProvider("nomic-embed-text", "http://localhost:11434", 3, "", "", 120.0)  # type: ignore[misc]


@pytest.mark.parametrize("kind", PROVIDERS)
async def test_each_provider_posts_through_the_shared_helper(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engrava.embeddings import _retry, ollama, openai_compatible

    calls: list[dict[str, Any]] = []

    async def spy(client: Any, path: str, payload: dict[str, Any], **kwargs: Any) -> httpx.Response:  # noqa: ANN401
        calls.append({"path": path, **kwargs})
        return await _retry.post_with_retry(client, path, payload, **kwargs)

    module = ollama if kind == "ollama" else openai_compatible
    monkeypatch.setattr(module, "post_with_retry", spy)
    script = Script("ok")
    provider = _provider(kind, max_attempts=2, base_retry_delay_s=0.5)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(script), base_url="http://embeddings.test"
    )

    await provider.embed("hello")

    assert calls == [
        {
            "path": "/api/embed" if kind == "ollama" else "/embeddings",
            "max_attempts": 2,
            "base_retry_delay_s": 0.5,
            "label": PREFIX[kind],
        }
    ]
    await provider._client.aclose()
