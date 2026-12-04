"""Shared ``argparse`` value types for the benchmark command-line entry points."""

from __future__ import annotations

import argparse


def positive_int(text: str) -> int:
    """Parse ``text`` as an integer ``>= 1``, for use as an ``argparse`` ``type=``.

    A value that is not an integer, or is below 1, is a usage error (exit code
    2 with a one-line message) rather than a traceback from the library call it
    would later reach.

    Args:
        text: The raw command-line string.

    Returns:
        The parsed integer.

    Raises:
        argparse.ArgumentTypeError: If ``text`` is not an integer or is below 1.

    """
    try:
        value = int(text)
    except ValueError:
        msg = f"invalid int value: {text!r}"
        raise argparse.ArgumentTypeError(msg) from None
    if value < 1:
        msg = f"must be a positive integer, got {value}"
        raise argparse.ArgumentTypeError(msg)
    return value
