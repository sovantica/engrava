"""``--top-k`` of the two benchmark command lines is a positive integer.

A zero or negative value used to pass argparse's plain ``int`` and travel into
the retrieval call, where it ended as a library traceback (or, before the store
refused such values, as a silently wrong result). It is now a usage error: a
one-line message on stderr and exit code 2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from engrava.benchmarks.longmemeval import cli as longmemeval_cli
from engrava.benchmarks.synthetic import runner as synthetic_runner

if TYPE_CHECKING:
    from collections.abc import Callable

_PARSERS: dict[str, Callable[[list[str]], Any]] = {
    "longmemeval": longmemeval_cli._parse_args,
    "synthetic": synthetic_runner._parse_args,
}
"""Each command line's argument parser, keyed by a readable id."""


@pytest.fixture(params=sorted(_PARSERS))
def parse(request: pytest.FixtureRequest) -> Callable[[list[str]], Any]:
    """Return the argument parser of one benchmark command line."""
    parser: Callable[[list[str]], Any] = _PARSERS[request.param]
    return parser


class TestTopKIsAPositiveInteger:
    """``--top-k`` accepts an integer of at least 1 and nothing else."""

    @pytest.mark.parametrize("value", ["-1", "0", "-100"])
    def test_zero_and_negative_are_a_usage_error(
        self,
        parse: Callable[[list[str]], Any],
        capsys: pytest.CaptureFixture[str],
        value: str,
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            parse(["--top-k", value])

        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "argument --top-k: must be a positive integer" in err
        assert f"got {value}" in err

    @pytest.mark.parametrize("value", ["abc", "1.5", ""])
    def test_a_non_integer_is_a_usage_error(
        self,
        parse: Callable[[list[str]], Any],
        capsys: pytest.CaptureFixture[str],
        value: str,
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            parse(["--top-k", value])

        assert excinfo.value.code == 2
        assert f"argument --top-k: invalid int value: {value!r}" in capsys.readouterr().err

    @pytest.mark.parametrize("value", [1, 5, 50])
    def test_a_positive_integer_is_parsed(
        self, parse: Callable[[list[str]], Any], value: int
    ) -> None:
        assert parse(["--top-k", str(value)]).top_k == value

    def test_the_default_is_unchanged(self, parse: Callable[[list[str]], Any]) -> None:
        assert parse([]).top_k == 5


class TestMainStopsBeforeDoingAnyWork:
    """A bad ``--top-k`` is refused before a dataset or a provider is touched."""

    def test_longmemeval_main_exits_with_usage_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _no_dataset(*_args: object, **_kwargs: object) -> object:
            msg = "the dataset was loaded for a refused command line"
            raise AssertionError(msg)

        monkeypatch.setattr(longmemeval_cli, "load_dataset", _no_dataset)

        with pytest.raises(SystemExit) as excinfo:
            longmemeval_cli.main(["--top-k", "-1"])

        assert excinfo.value.code == 2

    def test_synthetic_main_exits_with_usage_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _no_provider(*_args: object, **_kwargs: object) -> object:
            msg = "an embedding provider was resolved for a refused command line"
            raise AssertionError(msg)

        monkeypatch.setattr(synthetic_runner, "resolve_embedding_provider_or_exit", _no_provider)

        with pytest.raises(SystemExit) as excinfo:
            synthetic_runner.main(["--top-k", "0"])

        assert excinfo.value.code == 2
