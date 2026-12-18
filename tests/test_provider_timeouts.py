"""The remote providers pass their configured timeout to their clients.

For the Ollama and OpenAI-compatible providers ``timeout`` is an ``httpx`` phase timeout (connect,
read, write and pool each; the read timeout restarts with every chunk), not a deadline for a whole
call. Ollama defaults to 120 s, OpenAI-compatible to 60 s and HuggingFace to 120 s (passed to
``InferenceClient``); ``None`` keeps an unbounded wait. Every client
here talks to a mock transport, and the hub's own session is replaced by one.
"""

from __future__ import annotations

import contextlib
import inspect
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from engrava import HuggingFaceProvider, OllamaProvider
from engrava.embeddings.openai_compatible import OpenAICompatibleProvider
from tests._provider_close_support import VECTOR, Http, route_to_mock_transport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Route every client a provider builds to a mock transport, and record each one."""
    return route_to_mock_transport(monkeypatch)


def _ollama(**kwargs: Any) -> OllamaProvider:  # noqa: ANN401
    return OllamaProvider(dimension=3, **kwargs)


def _openai(**kwargs: Any) -> OpenAICompatibleProvider:  # noqa: ANN401
    return OpenAICompatibleProvider(api_key="sk-test", dimension=3, **kwargs)


MAKERS = [
    pytest.param(_ollama, 120.0, id="ollama"),
    pytest.param(_openai, 60.0, id="openai-compatible"),
]


@pytest.mark.parametrize(("make", "default"), MAKERS)
class TestARemoteProviderBuildsItsClientWithATimeout:
    async def test_the_default_timeout_is_the_providers_default(
        self, make: Callable[..., Any], default: float, http: Http
    ) -> None:
        provider = make()

        assert await provider.embed("hello") == VECTOR

        assert http.kwargs[-1]["timeout"] == default
        assert http.clients[-1].timeout == httpx.Timeout(default)
        await http.clients[-1].aclose()

    @pytest.mark.parametrize("given", [None, 5, 0.25])
    async def test_a_given_timeout_reaches_the_client_as_given(
        self, make: Callable[..., Any], default: float, given: float | None, http: Http
    ) -> None:
        provider = make(timeout=given)

        await provider.embed("hello")

        assert http.kwargs[-1]["timeout"] == given
        assert http.clients[-1].timeout == httpx.Timeout(given)
        await http.clients[-1].aclose()

    def test_the_timeout_is_keyword_only(self, make: Callable[..., Any], default: float) -> None:
        provider_class = type(make())

        parameter = inspect.signature(provider_class.__init__).parameters["timeout"]

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


class _RecordingInferenceClient:
    """Stands in for ``huggingface_hub.InferenceClient`` and keeps its constructor arguments."""

    built: list[dict[str, Any]]

    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
        self.built.append(kwargs)


class TestHuggingFaceBuildsItsClientWithATimeout:
    @pytest.fixture
    def built(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        hub = pytest.importorskip("huggingface_hub")
        built: list[dict[str, Any]] = []
        client = type("Client", (_RecordingInferenceClient,), {"built": built})
        monkeypatch.setattr(hub, "InferenceClient", client)
        return built

    def test_the_default_provider_builds_the_client_with_120_seconds(
        self, built: list[dict[str, Any]]
    ) -> None:
        HuggingFaceProvider(api_key="hf-test", dimension=3)._get_client()

        assert built == [{"token": "hf-test", "timeout": 120.0}]

    @pytest.mark.parametrize("given", [None, 5, 0.25])
    def test_a_given_timeout_reaches_the_client_as_given(
        self, given: float | None, built: list[dict[str, Any]]
    ) -> None:
        HuggingFaceProvider(api_key="hf-test", dimension=3, timeout=given)._get_client()

        assert built == [{"token": "hf-test", "timeout": given}]

    def test_the_real_client_carries_the_timeout(self) -> None:
        pytest.importorskip("huggingface_hub")

        default = HuggingFaceProvider(api_key="hf-test", dimension=3)._get_client()
        unbounded = HuggingFaceProvider(api_key="hf-test", dimension=3, timeout=None)._get_client()

        assert default.timeout == 120.0
        assert unbounded.timeout is None


# -- What the hub's transport sees ---------------------------------------------------------

ENDPOINT = "http://hf.invalid/embed-endpoint"
NAMED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"


class _Hub:
    """The hub's HTTP session replaced by a mock transport, recording each request's timeouts."""

    def __init__(self, transport_library: Any) -> None:  # noqa: ANN401
        self.library = transport_library
        self.posts: list[dict[str, float | None]] = []
        self.lookups: list[dict[str, float | None]] = []
        self.lookup_paths: list[str] = []

    def answer(self, request: Any) -> Any:  # noqa: ANN401
        timeouts = dict(request.extensions.get("timeout", {}))
        if request.method == "POST":
            self.posts.append(timeouts)
            return self.library.Response(200, json=[0.25, 0.5])
        self.lookups.append(timeouts)
        self.lookup_paths.append(request.url.path)
        if "/api/models/" in request.url.path:
            mapping = {"providerId": NAMED_MODEL, "status": "live", "task": "feature-extraction"}
            return self.library.Response(
                200,
                json={
                    "id": NAMED_MODEL,
                    "pipeline_tag": "feature-extraction",
                    "inferenceProviderMapping": {"hf-inference": mapping},
                },
            )
        return self.library.Response(200, json={"standardEnvVars": [], "harnesses": {}})


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Hub]:
    module = pytest.importorskip("huggingface_hub")
    set_factory = getattr(module, "set_client_factory", None)
    if set_factory is None:
        pytest.skip("this huggingface_hub has no client factory to replace")
    try:
        import httpx2 as library
    except ImportError:
        library = httpx
    monkeypatch.setattr(
        "huggingface_hub.constants.AGENT_HARNESSES_PATH",
        str(tmp_path / ".agent_harnesses.json"),
        raising=False,
    )
    world = _Hub(library)
    # The hub caches a model's provider mapping per process; a cached one skips the lookup.
    with contextlib.suppress(ImportError, AttributeError):
        from huggingface_hub.inference._providers import _common

        _common._fetch_inference_provider_mapping.cache_clear()
    set_factory(
        lambda: library.Client(
            transport=library.MockTransport(world.answer), follow_redirects=True, timeout=None
        )
    )
    try:
        yield world
    finally:
        from huggingface_hub.utils import _http

        set_factory(_http.default_client_factory)
        _http.close_session()


class TestWhatTheHubTransportSees:
    async def test_the_inference_request_carries_the_120_second_phase_timeouts(
        self, hub: _Hub
    ) -> None:
        provider = HuggingFaceProvider(model_name=ENDPOINT, api_key="hf-test", dimension=2)

        assert await provider.embed("hello") == [0.25, 0.5]

        assert hub.posts == [{"connect": 120.0, "read": 120.0, "write": 120.0, "pool": 120.0}]

    async def test_a_given_timeout_is_what_the_transport_sees(self, hub: _Hub) -> None:
        provider = HuggingFaceProvider(
            model_name=ENDPOINT, api_key="hf-test", dimension=2, timeout=7.5
        )

        await provider.embed("hello")

        assert hub.posts == [{"connect": 7.5, "read": 7.5, "write": 7.5, "pool": 7.5}]

    async def test_a_timeout_of_none_keeps_the_unbounded_wait(self, hub: _Hub) -> None:
        provider = HuggingFaceProvider(
            model_name=ENDPOINT, api_key="hf-test", dimension=2, timeout=None
        )

        await provider.embed("hello")

        assert hub.posts == [{"connect": None, "read": None, "write": None, "pool": None}]

    async def test_the_model_lookup_for_a_named_model_carries_no_timeout(self, hub: _Hub) -> None:
        """With the configured mock session, the model lookup carries no timeout."""
        provider = HuggingFaceProvider(model_name=NAMED_MODEL, api_key="hf-test", dimension=2)

        await provider.embed("hello")

        unbounded = {"connect": None, "read": None, "write": None, "pool": None}
        assert any("/api/models/" in path for path in hub.lookup_paths)
        assert all(timeouts == unbounded for timeouts in hub.lookups)
        assert hub.posts == [{"connect": 120.0, "read": 120.0, "write": 120.0, "pool": 120.0}]


class TestATimedOutRequestPropagatesTheHubsException:
    async def test_the_exception_the_hub_raises_reaches_the_caller_unchanged(
        self, hub: _Hub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No exception type is named: whatever the installed hub raises is what the caller gets."""
        import huggingface_hub
        from huggingface_hub import set_client_factory

        library = hub.library

        inference_posts: list[str] = []

        def _times_out(request: Any) -> Any:  # noqa: ANN401
            if request.method != "POST":
                return hub.answer(request)
            inference_posts.append(str(request.url))
            message = "read timed out"
            raise library.ReadTimeout(message, request=request)

        set_client_factory(
            lambda: library.Client(
                transport=library.MockTransport(_times_out), follow_redirects=True, timeout=None
            )
        )
        raised: list[BaseException] = []
        original = huggingface_hub.InferenceClient.feature_extraction

        def _recording(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            try:
                return original(self, *args, **kwargs)
            except BaseException as exc:
                raised.append(exc)
                raise

        monkeypatch.setattr(huggingface_hub.InferenceClient, "feature_extraction", _recording)
        provider = HuggingFaceProvider(model_name=ENDPOINT, api_key="hf-test", dimension=2)

        with pytest.raises(BaseException) as excinfo:
            await provider.embed("hello")

        assert inference_posts == [ENDPOINT]
        assert len(raised) == 1
        assert excinfo.value is raised[0]
