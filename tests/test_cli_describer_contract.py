"""``_describe_exception`` documents the interrupts it re-raises, and only those.

A directly raised ``KeyboardInterrupt`` or ``SystemExit`` escapes, as a real Ctrl-C does.
One wrapped in an exception group, raised by a hostile ``__str__`` or type name, is
converted like any other failure. The ``Raises`` text says exactly that.
"""

from __future__ import annotations

import inspect
import re

import pytest

from engrava.cli.exception_reporting import _describe_exception


def _grouped(inner: BaseException) -> BaseExceptionGroup[BaseException]:
    msg = "group"
    return BaseExceptionGroup(msg, [inner])


class _GroupedInterruptText(Exception):  # noqa: N818 -- a stand-in for a hostile exception
    def __str__(self) -> str:
        raise _grouped(KeyboardInterrupt())


class _GroupedExitText(Exception):  # noqa: N818
    def __str__(self) -> str:
        raise _grouped(SystemExit(3))


class _DirectInterruptText(Exception):  # noqa: N818
    def __str__(self) -> str:
        raise KeyboardInterrupt


class _DirectExitText(Exception):  # noqa: N818
    def __str__(self) -> str:
        raise SystemExit(3)


class _GroupedInterruptName(type):
    @property
    def __name__(cls) -> str:  # type: ignore[override]
        raise _grouped(KeyboardInterrupt())


class _GroupedInterruptNameError(Exception, metaclass=_GroupedInterruptName):
    pass


class TestWhatTheDescriberConvertsAndWhatItLetsEscape:
    def test_a_grouped_interrupt_from_the_text_is_converted(self) -> None:
        assert _describe_exception(_GroupedInterruptText()) == (
            "_GroupedInterruptText: <str() raised>"
        )

    def test_a_grouped_system_exit_from_the_text_is_converted(self) -> None:
        assert _describe_exception(_GroupedExitText()) == "_GroupedExitText: <str() raised>"

    def test_a_grouped_interrupt_from_the_type_name_is_converted(self) -> None:
        assert _describe_exception(_GroupedInterruptNameError("x")) == (
            "<type name unavailable>: x"
        )

    def test_a_direct_keyboard_interrupt_propagates(self) -> None:
        with pytest.raises(KeyboardInterrupt):
            _describe_exception(_DirectInterruptText())

    def test_a_direct_system_exit_propagates(self) -> None:
        with pytest.raises(SystemExit) as caught:
            _describe_exception(_DirectExitText())

        assert caught.value.code == 3


def _raises_entry(name: str) -> str:
    """Return the ``Raises`` entry of the describer's docstring for ``name``."""
    doc = inspect.getdoc(_describe_exception)  # indentation-normalized on every Python version
    assert doc is not None
    section = doc.split("Raises:", 1)[1]
    match = re.search(rf"\n    {name}: (.*?)(?=\n    \w+: |\Z)", section, re.DOTALL)
    assert match is not None, f"no {name} entry in the Raises section"
    return " ".join(match.group(1).split())


class TestTheRaisesTextMatchesTheBehaviour:
    @pytest.mark.parametrize("name", ["KeyboardInterrupt", "SystemExit"])
    def test_it_says_a_direct_one_escapes_and_a_grouped_one_is_converted(self, name: str) -> None:
        entry = _raises_entry(name)

        assert " directly " in f" {entry} "
        assert "exception group is converted like any other failure" in entry
