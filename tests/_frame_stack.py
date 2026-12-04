"""Check a logged stack in the form ``_frame_only_stack`` renders it.

A close or creation failure is logged as ``<lead><description>; stack (file:line in function, not a
full exception-chain rendering):`` and then one line per frame, ``  <file>:<line> in <function>``,
joined with newlines and with nothing before, between or after them. The file name and the function
name are whatever the code object holds, so either may hold spaces (a file name that starts with a
space, or CPython's ``<generic parameters of C>``).
"""

from __future__ import annotations

import re

_STACK_HEADER = "; stack (file:line in function, not a full exception-chain rendering):\n"
_FRAME_LINE = re.compile(r"  .+:\d+ in .+")


def frame_lines(stack: str) -> list[str]:
    """Return the lines of *stack*, each checked to be one complete frame line.

    A ``Traceback`` header, free text, a blank line or a trailing newline fails the check.
    """
    lines = stack.split("\n")
    bad = [line for line in lines if not _FRAME_LINE.fullmatch(line)]
    assert not bad, f"not a frame-only stack, bad lines {bad!r} in {stack!r}"
    return lines


def split_logged_stack(message: str, lead: str) -> tuple[str, list[str]]:
    """Split a logged *message* into its description and its checked frame lines.

    Args:
        message: The record's formatted message.
        lead: The text the message must start with, up to the description.

    Returns:
        The description, and the frame lines of the stack.
    """
    assert message.startswith(lead), message
    description, separator, stack = message[len(lead) :].partition(_STACK_HEADER)
    assert separator, f"no stack header in {message!r}"
    return description, frame_lines(stack)
