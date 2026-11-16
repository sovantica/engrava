"""Hostile-exception-safe describers for CLI failure and cleanup logging.

The implementations live in :mod:`engrava.infrastructure.exception_text`, below
the CLI, so the library's own log calls use the same guarded code. This module
re-exports every name from there, under the same names: the CLI modules and
their tests import them from here, and the objects are the same ones.

``memory_commands`` imports from ``main`` (for ``_opened_db``, ``_run`` and
``cli`` itself) and ``main`` imports ``memory_commands`` at the bottom of the
module, to register the memory verbs as commands. Both import the describers
from here.
"""

from __future__ import annotations

from engrava.infrastructure.exception_text import (
    _STR_RAISED as _STR_RAISED,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _TYPE_NAME_UNAVAILABLE as _TYPE_NAME_UNAVAILABLE,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _UNAVAILABLE as _UNAVAILABLE,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _describe_exception as _describe_exception,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _describe_for_log as _describe_for_log,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _exception_text as _exception_text,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _exception_type_name as _exception_type_name,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _frame_line as _frame_line,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _frame_only_stack as _frame_only_stack,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _terminal_exception_text as _terminal_exception_text,  # noqa: PLC0414
)
from engrava.infrastructure.exception_text import (
    _type_name as _type_name,  # noqa: PLC0414
)
