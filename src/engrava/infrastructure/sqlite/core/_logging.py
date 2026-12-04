"""Shared logger name for every core collaborator.

Every collaborator logs under the same name the facade itself uses
(``engrava_core.py``'s own ``logging.getLogger(__name__)``), so a log line
from a collaborator is indistinguishable in its logger identity from one the
facade emits directly — there is one SQLite-core logger, not one per
internal module. ``test_collaborator_architecture.py`` fails a collaborator
that calls ``logging.getLogger`` with anything other than this constant.
"""

from __future__ import annotations

#: The logger name every collaborator must use, matching
#: ``engrava.infrastructure.sqlite.engrava_core``'s own ``__name__``.
CORE_LOGGER_NAME = "engrava.infrastructure.sqlite.engrava_core"
