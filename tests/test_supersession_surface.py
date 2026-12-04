"""The public surface of supersession: exports, the error, the result, the view and lineage.

* ``SupersessionError`` and ``SupersessionResult`` are exported; the error is
  picklable and its reasons are the documented seven.
* ``EngravaCoreProtocol`` declares ``supersede_thought``; the store, the protocol
  and the read-only view accept the same parameters, and the view refuses the
  call, in every calling style, without reaching the store.
* The lineage edge is an ordinary edge: it is listed with its type and survives
  a snapshot and restore.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import pickle
import typing
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

import engrava
from engrava import (
    EdgeType,
    EngravaCoreProtocol,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    SupersessionError,
    SupersessionResult,
    open_store,
)
from engrava.cli.main import cli
from engrava.domain.exceptions import SupersessionReason
from tests._supersession_support import AT, START, tables, thought
from tests._supersession_support import open_store as open_test_store
from tests.docs._md_blocks import REPO_ROOT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

REASONS = (
    "predecessor_superseded",
    "predecessor_closed",
    "instant_before_start",
    "successor_valid_from_mismatch",
    "successor_interval_inverted",
    "successor_exists",
    "self_supersession",
)


def _parameters(function: object) -> list[tuple[str, str, bool]]:
    """``(name, kind, has a default)`` of each parameter, the receiver left out."""
    signature = inspect.signature(function)  # type: ignore[arg-type]
    return [
        (name, parameter.kind.name, parameter.default is not inspect.Parameter.empty)
        for name, parameter in signature.parameters.items()
        if name != "self"
    ]


class TestExports:
    """What ``import engrava`` gives."""

    def test_the_error_and_the_result_are_exported(self) -> None:
        assert engrava.SupersessionError is SupersessionError
        assert engrava.SupersessionResult is SupersessionResult
        assert {"SupersessionError", "SupersessionResult"} <= set(engrava.__all__)

    def test_the_result_is_a_frozen_record_of_three_parts(self) -> None:
        assert dataclasses.is_dataclass(SupersessionResult)
        assert [field.name for field in dataclasses.fields(SupersessionResult)] == [
            "predecessor",
            "successor",
            "lineage",
        ]
        record = SupersessionResult(
            predecessor=thought("a"),
            successor=thought("b"),
            lineage=engrava.EdgeRecord(
                edge_id="e",
                from_thought_id="b",
                to_thought_id="a",
                edge_type=EdgeType.SUPERSEDES,
                weight=1.0,
                created_cycle=0,
            ),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.lineage = record.lineage  # type: ignore[misc]


class TestTheError:
    """``SupersessionError`` carries its reason and survives a pickle."""

    def test_the_reasons_are_the_seven_documented_ones(self) -> None:
        assert typing.get_args(SupersessionReason) == REASONS

    @pytest.mark.parametrize("reason", REASONS)
    def test_it_round_trips_through_pickle_and_copy(self, reason: str) -> None:
        original = SupersessionError(reason, "a", "b", f"refused: {reason}")  # type: ignore[arg-type]

        for clone in (
            pickle.loads(pickle.dumps(original)),  # noqa: S301 -- our own exception
            copy.copy(original),
            copy.deepcopy(original),
        ):
            assert type(clone) is SupersessionError
            assert (clone.reason, clone.predecessor_id, clone.successor_id) == (reason, "a", "b")
            assert clone.message == original.message
            assert str(clone) == str(original)
            assert clone.args == original.args

    def test_it_is_an_engrava_error_and_a_value_error(self) -> None:
        error = SupersessionError("successor_exists", "a", "b", "exists")

        assert isinstance(error, engrava.EngravaError)
        assert isinstance(error, ValueError)

    @pytest.mark.parametrize("page", ["api-reference.md", "bitemporal.md", "error-handling.md"])
    def test_every_reason_is_documented(self, page: str) -> None:
        text = (REPO_ROOT / "docs" / page).read_text(encoding="utf-8")

        missing = [reason for reason in REASONS if reason not in text]

        assert not missing, f"docs/{page} does not name these reasons: {missing}"


class TestTheViewAndTheProtocol:
    """The same call on every surface, and a view that refuses it."""

    def test_the_protocol_declares_the_verb(self) -> None:
        assert "supersede_thought" in vars(EngravaCoreProtocol)

    def test_the_store_the_protocol_and_the_view_take_the_same_parameters(self) -> None:
        expected = [
            ("predecessor_id", "POSITIONAL_OR_KEYWORD", False),
            ("successor", "POSITIONAL_OR_KEYWORD", False),
            ("at", "KEYWORD_ONLY", True),
            ("expected_revision", "KEYWORD_ONLY", True),
        ]

        assert _parameters(SqliteEngravaCore.supersede_thought) == expected
        assert _parameters(EngravaCoreProtocol.supersede_thought) == expected
        assert _parameters(ReadOnlyEngrava.supersede_thought) == expected

    def test_a_store_satisfies_the_protocol(self) -> None:
        assert issubclass(SqliteEngravaCore, EngravaCoreProtocol)

    @pytest.fixture
    async def store(self) -> AsyncIterator[SqliteEngravaCore]:
        opened = await open_test_store()
        await opened.create_thought(thought("a", valid_from=START))
        yield opened
        await opened._db.close()

    @pytest.mark.parametrize(
        "style",
        ["positional", "keyword", "required-only"],
    )
    async def test_the_view_refuses_every_calling_style_and_writes_nothing(
        self, store: SqliteEngravaCore, style: str
    ) -> None:
        view = ReadOnlyEngrava(store)
        before = await tables(store)
        calls = {
            "positional": lambda: view.supersede_thought("a", thought("b"), at=AT),
            "keyword": lambda: view.supersede_thought(
                predecessor_id="a", successor=thought("b"), at=AT, expected_revision=None
            ),
            "required-only": lambda: view.supersede_thought("a", thought("b")),
        }

        with pytest.raises(ReadOnlyViolationError) as raised:
            await calls[style]()

        assert raised.value.operation == "supersede_thought"
        assert await tables(store) == before

    async def test_the_same_call_does_write_on_the_store_so_the_view_is_what_stops_it(
        self, store: SqliteEngravaCore
    ) -> None:
        before = await tables(store)

        await store.supersede_thought("a", thought("b"), at=AT)

        assert await tables(store) != before


class TestTheLineageEdge:
    """An ordinary edge: listed with its type, and carried by a snapshot."""

    async def test_it_is_listed_from_either_end_with_its_type(self) -> None:
        store = await open_test_store()
        try:
            await store.create_thought(thought("a"))
            result = await store.supersede_thought("a", thought("b"), at=AT)

            from_new = await store.get_edges("b", direction="OUT")
            from_old = await store.get_edges("a", direction="IN")
            everything = await store.list_edges()
        finally:
            await store._db.close()

        assert from_new == from_old == [result.lineage]
        assert from_new[0].edge_type is EdgeType.SUPERSEDES
        assert result.lineage in everything

    def test_it_survives_a_snapshot_and_a_restore(self, tmp_path: Path) -> None:
        source = tmp_path / "source.db"

        async def build() -> None:
            async with open_store(source) as store:
                await store.create_thought(thought("a", valid_from=START))
                await store.supersede_thought("a", thought("b"), at=AT)

        async def edges_of(path: Path) -> list[engrava.EdgeRecord]:
            async with open_store(path) as store:
                return await store.list_edges()

        asyncio.run(build())
        runner = CliRunner()
        snapshot = tmp_path / "snap.jsonl"
        taken = runner.invoke(cli, ["--db", str(source), "snapshot", "-o", str(snapshot)])
        assert taken.exit_code == 0, taken.output
        restored_db = tmp_path / "restored.db"
        restored = runner.invoke(cli, ["--db", str(restored_db), "restore", "-i", str(snapshot)])
        assert restored.exit_code == 0, restored.output

        original = asyncio.run(edges_of(source))
        carried = asyncio.run(edges_of(restored_db))

        assert len(original) == 1
        assert original[0].edge_type is EdgeType.SUPERSEDES
        assert carried == original
