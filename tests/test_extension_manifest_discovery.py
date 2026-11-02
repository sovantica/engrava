"""Manifest discovery, executed against a throwaway installed distribution.

``discover_manifests`` scans the ``engrava.extensions`` entry-point group.  A
test that only calls it where nothing is installed never reaches the loop, so
every branch of its body is exercised here against a real ``*.dist-info``
directory placed on a temporary ``sys.path`` entry.  Nothing is installed into
the interpreter's environment: the directory lives under ``tmp_path`` and the
entry is removed when the test ends.

The function is reached through the package facade, which is the one import
path that stays valid across the module's move.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import sys
from typing import TYPE_CHECKING

import pytest

from engrava import DefaultEngravaHooks, ExtensionManifest, discover_manifests
from engrava.config import ConfigError
from tests._throwaway_distribution import (
    DEFAULT_GROUP,
    OTHER_GROUP,
    PACKAGE,
    entry_target,
    installed_distribution,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path


@pytest.fixture
def install_distribution(tmp_path: Path) -> Iterator[Callable[..., None]]:
    """Return a function that makes a throwaway distribution importable.

    The distribution lives under ``tmp_path`` and is removed, with its modules,
    when the test ends.
    """
    with contextlib.ExitStack() as stack:

        def install(entries: Sequence[tuple[str, str]], *, group: str = DEFAULT_GROUP) -> None:
            stack.enter_context(installed_distribution(tmp_path, entries, group=group))

        yield install


def _names(manifests: Sequence[ExtensionManifest]) -> list[str]:
    return [manifest.name for manifest in manifests]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.levelno == logging.WARNING]


def test_nothing_installed_in_the_group_yields_an_empty_list(
    install_distribution: Callable[..., None], caplog: pytest.LogCaptureFixture
) -> None:
    install_distribution([("first", entry_target("FIRST"))], group=OTHER_GROUP)

    with caplog.at_level(logging.WARNING):
        assert discover_manifests() == []

    assert _warnings(caplog) == []


def test_a_manifest_instance_is_returned_as_the_same_object(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution([("first", entry_target("FIRST"))])

    found = [m for m in discover_manifests() if m.name == "fixture-first"]

    assert len(found) == 1
    assert isinstance(found[0], ExtensionManifest)
    assert found[0].version == "1.0.0"
    assert found[0].hooks_class is DefaultEngravaHooks
    module = sys.modules[f"{PACKAGE}.manifests"]
    assert found[0] is module.FIRST


def test_a_manifest_factory_is_called_once_for_its_manifest(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution([("made", entry_target("make_manifest"))])

    found = [m for m in discover_manifests() if m.name == "fixture-made"]

    assert len(found) == 1
    assert found[0].version == "3.0.0"


def test_the_default_group_is_the_engrava_extensions_group(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution([("first", entry_target("FIRST"))], group=OTHER_GROUP)
    assert "fixture-first" not in _names(discover_manifests())

    assert _names(discover_manifests(OTHER_GROUP)) == ["fixture-first"]


def test_a_named_group_is_scanned_instead_of_the_default(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution([("first", entry_target("FIRST"))])

    assert _names(discover_manifests("engrava.no_such_group")) == []
    assert "fixture-first" in _names(discover_manifests(DEFAULT_GROUP))


def test_manifests_come_back_in_the_order_the_distribution_declares_them(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution(
        [
            ("second", entry_target("SECOND")),
            ("made", entry_target("make_manifest")),
            ("first", entry_target("FIRST")),
        ],
        group=OTHER_GROUP,
    )

    assert _names(discover_manifests(OTHER_GROUP)) == [
        "fixture-second",
        "fixture-made",
        "fixture-first",
    ]


@pytest.mark.parametrize(
    ("target", "cause"),
    [
        pytest.param(entry_target("X", module="broken"), "module exploded on import", id="import"),
        pytest.param(entry_target("MISSING"), "MISSING", id="missing-attribute"),
        pytest.param(entry_target("make_failure"), "factory exploded", id="factory-raises"),
    ],
)
def test_an_entry_point_that_fails_to_load_is_skipped_with_a_warning(
    install_distribution: Callable[..., None],
    caplog: pytest.LogCaptureFixture,
    target: str,
    cause: str,
) -> None:
    install_distribution(
        [("first", entry_target("FIRST")), ("broken", target), ("second", entry_target("SECOND"))],
        group=OTHER_GROUP,
    )

    with caplog.at_level(logging.WARNING):
        found = discover_manifests(OTHER_GROUP)

    assert _names(found) == ["fixture-first", "fixture-second"]
    records = _warnings(caplog)
    assert len(records) == 1
    message = records[0].getMessage()
    assert message.startswith(
        f"Failed to load extension manifest 'broken' from group {OTHER_GROUP!r}: "
    )
    assert records[0].exc_info is None
    assert cause in message


@pytest.mark.parametrize(
    ("attribute", "type_name"),
    [
        pytest.param("NUMBER", "int", id="not-callable"),
        pytest.param("make_text", "str", id="factory-returns-text"),
    ],
)
def test_an_entry_point_that_yields_a_non_manifest_is_skipped_with_a_warning(
    install_distribution: Callable[..., None],
    caplog: pytest.LogCaptureFixture,
    attribute: str,
    type_name: str,
) -> None:
    install_distribution(
        [
            ("first", entry_target("FIRST")),
            ("wrong", entry_target(attribute)),
            ("second", entry_target("SECOND")),
        ],
        group=OTHER_GROUP,
    )

    with caplog.at_level(logging.WARNING):
        found = discover_manifests(OTHER_GROUP)

    assert _names(found) == ["fixture-first", "fixture-second"]
    records = _warnings(caplog)
    assert len(records) == 1
    assert records[0].getMessage() == (
        f"Entry point 'wrong' in group {OTHER_GROUP!r} yielded {type_name!r} "
        "instead of an ExtensionManifest; skipping."
    )
    assert records[0].exc_info is None


def test_a_group_of_only_broken_entry_points_yields_an_empty_list(
    install_distribution: Callable[..., None], caplog: pytest.LogCaptureFixture
) -> None:
    install_distribution(
        [("broken", entry_target("X", module="broken")), ("wrong", entry_target("NUMBER"))],
        group=OTHER_GROUP,
    )

    with caplog.at_level(logging.WARNING):
        assert discover_manifests(OTHER_GROUP) == []

    assert len(_warnings(caplog)) == 2


# ------------------------------------------------------------------
# strict mode: a broken installed extension is an error, not a skip
# ------------------------------------------------------------------


def test_strict_is_a_keyword_only_flag_that_defaults_to_lenient() -> None:
    parameters = inspect.signature(discover_manifests).parameters

    assert list(parameters) == ["group", "strict"]
    assert parameters["group"].default == DEFAULT_GROUP
    assert parameters["strict"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["strict"].default is False


def test_strict_returns_what_the_lenient_call_returns_when_nothing_is_broken(
    install_distribution: Callable[..., None], caplog: pytest.LogCaptureFixture
) -> None:
    install_distribution(
        [("second", entry_target("SECOND")), ("made", entry_target("make_manifest"))],
        group=OTHER_GROUP,
    )

    with caplog.at_level(logging.WARNING):
        strict = discover_manifests(OTHER_GROUP, strict=True)

    assert _names(strict) == ["fixture-second", "fixture-made"]
    assert strict == discover_manifests(OTHER_GROUP)
    assert _warnings(caplog) == []


def test_strict_on_an_empty_group_returns_an_empty_list() -> None:
    assert discover_manifests("engrava.no_such_group", strict=True) == []


@pytest.mark.parametrize(
    ("target", "cause"),
    [
        pytest.param(entry_target("X", module="broken"), "module exploded on import", id="import"),
        pytest.param(entry_target("MISSING"), "MISSING", id="missing-attribute"),
        pytest.param(entry_target("make_failure"), "factory exploded", id="factory-raises"),
    ],
)
def test_strict_raises_for_an_entry_point_that_fails_to_load(
    install_distribution: Callable[..., None],
    caplog: pytest.LogCaptureFixture,
    target: str,
    cause: str,
) -> None:
    install_distribution(
        [("first", entry_target("FIRST")), ("broken", target), ("second", entry_target("SECOND"))],
        group=OTHER_GROUP,
    )

    with caplog.at_level(logging.WARNING), pytest.raises(ConfigError) as raised:
        discover_manifests(OTHER_GROUP, strict=True)

    message = str(raised.value)
    assert "'broken'" in message
    assert repr(OTHER_GROUP) in message
    assert cause in message
    assert isinstance(raised.value.__cause__, Exception)
    assert cause in str(raised.value.__cause__)
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    ("attribute", "type_name"),
    [
        pytest.param("NUMBER", "int", id="not-callable"),
        pytest.param("make_text", "str", id="factory-returns-text"),
    ],
)
def test_strict_raises_for_an_entry_point_that_yields_a_non_manifest(
    install_distribution: Callable[..., None], attribute: str, type_name: str
) -> None:
    install_distribution(
        [("first", entry_target("FIRST")), ("wrong", entry_target(attribute))],
        group=OTHER_GROUP,
    )

    with pytest.raises(ConfigError) as raised:
        discover_manifests(OTHER_GROUP, strict=True)

    message = str(raised.value)
    assert "'wrong'" in message
    assert repr(OTHER_GROUP) in message
    assert repr(type_name) in message
    assert "ExtensionManifest" in message
    assert raised.value.__cause__ is None


def test_the_lenient_default_still_skips_what_strict_refuses(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution(
        [("first", entry_target("FIRST")), ("broken", entry_target("X", module="broken"))],
        group=OTHER_GROUP,
    )

    assert _names(discover_manifests(OTHER_GROUP)) == ["fixture-first"]
    assert _names(discover_manifests(OTHER_GROUP, strict=False)) == ["fixture-first"]
    with pytest.raises(ConfigError):
        discover_manifests(OTHER_GROUP, strict=True)
