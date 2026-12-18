"""Each response of ``OpenAICompatibleProvider`` is checked against the request it answers.

A batch above the per-request cap is sent as several requests and the vectors are joined.
Comparing only the total count lets a short response followed by a long one pair vectors
with the wrong inputs. Every response must therefore carry the indices ``0..n-1`` of its
own request, each once, in any order; anything else raises before the vectors are joined.
No network is used: the transport is an ``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from click.testing import CliRunner

from engrava import OpenAICompatibleProvider
from engrava.cli import main as cli_main
from engrava.cli.main import cli

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _item(index: int, value: float) -> dict[str, Any]:
    return {"index": index, "embedding": [value, 0.0, 0.0]}


def _provider(
    answers: list[list[dict[str, Any]]], requests: list[list[str]] | None = None
) -> OpenAICompatibleProvider:
    """Return a provider that sends two inputs per request and gets ``answers`` in turn."""
    pending = iter(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"data": next(pending)})

    provider = OpenAICompatibleProvider(
        model_name="fake-embedding",
        base_url="https://api.test.com/v1",
        api_key="sk-test",
        dimension=3,
        base_retry_delay_s=0,
        max_inputs_per_request=2,
    )
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://api.test.com/v1"
    )
    return provider


async def test_a_short_response_then_a_long_one_is_refused() -> None:
    provider = _provider([[_item(0, 1.0)], [_item(0, 2.0), _item(1, 3.0), _item(2, 4.0)]])

    with pytest.raises(RuntimeError, match="does not answer its request"):
        await provider.embed_batch(["a", "b", "c", "d"])


async def test_an_out_of_order_response_is_accepted_and_reordered() -> None:
    provider = _provider([[_item(1, 20.0), _item(0, 10.0)], [_item(0, 30.0), _item(1, 40.0)]])

    vectors = await provider.embed_batch(["a", "b", "c", "d"])

    assert [vector[0] for vector in vectors] == [10.0, 20.0, 30.0, 40.0]


async def test_a_duplicate_index_is_refused() -> None:
    provider = _provider([[_item(0, 1.0), _item(0, 2.0)]])

    with pytest.raises(RuntimeError, match="does not answer its request"):
        await provider.embed_batch(["a", "b"])


async def test_an_index_past_the_request_is_refused() -> None:
    provider = _provider([[_item(0, 1.0), _item(2, 2.0)]])

    with pytest.raises(RuntimeError, match="does not answer its request"):
        await provider.embed_batch(["a", "b"])


async def test_a_single_embed_with_no_answer_is_refused() -> None:
    provider = _provider([[]])

    with pytest.raises(RuntimeError, match="does not answer its request"):
        await provider.embed("a")


@pytest.mark.parametrize(
    "item",
    [
        pytest.param({"index": False, "embedding": [1.0, 0.0, 0.0]}, id="bool-index"),
        pytest.param({"index": 0.0, "embedding": [1.0, 0.0, 0.0]}, id="float-index"),
        pytest.param({"embedding": [1.0, 0.0, 0.0]}, id="missing-index"),
        pytest.param({"index": [0], "embedding": [1.0, 0.0, 0.0]}, id="list-index"),
        pytest.param({"index": None, "embedding": [1.0, 0.0, 0.0]}, id="null-index"),
    ],
)
async def test_an_index_that_is_not_an_int_is_refused(item: dict[str, Any]) -> None:
    provider = _provider([[item]])

    with pytest.raises(RuntimeError, match="does not answer its request"):
        await provider.embed_batch(["a"])


def _provider_with_raw(content: bytes) -> OpenAICompatibleProvider:
    provider = _provider_with_body(None)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, content=content)),
        base_url="https://api.test.com/v1",
    )
    return provider


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b'{"data":[', id="truncated"),
        pytest.param(b"\xff\xfe\x00", id="invalid-utf8"),
    ],
)
async def test_a_body_that_is_not_json_is_the_providers_runtime_error(content: bytes) -> None:
    provider = _provider_with_raw(content)

    with pytest.raises(RuntimeError, match="does not answer its request") as caught:
        await provider.embed_batch(["a"])
    assert isinstance(caught.value.__cause__, ValueError)


def _provider_with_body(body: Any) -> OpenAICompatibleProvider:  # noqa: ANN401
    provider = OpenAICompatibleProvider(
        model_name="fake-embedding",
        base_url="https://api.test.com/v1",
        api_key="sk-test",
        dimension=3,
        base_retry_delay_s=0,
    )
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=body)),
        base_url="https://api.test.com/v1",
    )
    return provider


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"data": None}, id="data-null"),
        pytest.param({"data": 1}, id="data-number"),
        pytest.param([], id="top-level-array"),
    ],
)
async def test_a_malformed_body_is_the_providers_runtime_error(body: Any) -> None:  # noqa: ANN401
    provider = _provider_with_body(body)

    with pytest.raises(RuntimeError, match="does not answer its request"):
        await provider.embed_batch(["a"])


def test_a_restore_pairing_the_wrong_vectors_is_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The short-then-long pair through ``restore --re-embed``: refused, and nothing restored."""
    provider = _provider([[_item(0, 1.0)], [_item(0, 2.0), _item(1, 3.0), _item(2, 4.0)]])
    resolve: Callable[[object], OpenAICompatibleProvider] = lambda _config: provider  # noqa: E731
    monkeypatch.setattr(cli_main, "resolve_embedding_provider", resolve)
    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text(
        "".join(
            json.dumps(
                {
                    "_type": "thought",
                    "data": {
                        "thought_id": name,
                        "thought_type": "OBSERVATION",
                        "essence": f"essence {name}",
                        "content": f"content {name}",
                        "priority": "P2",
                    },
                }
            )
            + "\n"
            for name in ("a", "b", "c", "d")
        ),
        encoding="utf-8",
    )
    config = tmp_path / "engrava.yaml"
    target = tmp_path / "target.db"
    config.write_text(
        f"database:\n  path: {target}\nembeddings:\n  provider: ollama\n", encoding="utf-8"
    )

    result = CliRunner().invoke(
        cli,
        [
            "--db",
            str(target),
            "--config",
            str(config),
            "restore",
            "-i",
            str(snapshot),
            "--re-embed",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "does not answer its request" in result.output
    conn = sqlite3.connect(str(target))
    try:
        assert conn.execute("SELECT COUNT(*) FROM thought").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM embedding").fetchone() == (0,)
    finally:
        conn.close()
    asyncio.run(provider.aclose())
