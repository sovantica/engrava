"""Collaborator package behind ``SqliteEngravaCore``.

Each module here is a cohesive collaborator the facade (``engrava_core.py``)
delegates to, constructed as ``Collaborator(core)`` and holding only that
facade reference plus any explicitly declared owned state. Collaborators
never begin, commit or roll back a transaction themselves — only the facade
does — and never import each other or the facade at runtime (see
``_logging.py`` and ``_clock.py`` for the two shared helpers every
collaborator may import). ``tests/core_split/test_collaborator_architecture.py``
enforces these rules mechanically.

This package has no public surface of its own: nothing outside
``engrava_core.py`` is expected to import from it directly.
"""

from __future__ import annotations
