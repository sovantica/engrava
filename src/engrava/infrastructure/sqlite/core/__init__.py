"""Collaborator package behind ``SqliteEngravaCore``.

Each module here is a cohesive collaborator the facade (``engrava_core.py``)
delegates to, constructed as ``Collaborator(core)`` and holding only that
facade reference plus any explicitly declared owned state. A collaborator
never begins, commits or rolls back a transaction itself — the facade does,
except ``CoreSchemaMigrator``, which owns its own DDL transactions outright
(see its module docstring for why schema creation and migration are the one
allow-listed exception) — and never imports another collaborator or the
facade at runtime. Every collaborator may import any of the shared, stateless
helper modules this package also holds -- the modules
``tests/core_split/test_collaborator_architecture.py``'s own ``_HELPER_STEMS``
lists; that test enforces every rule in this paragraph mechanically, so it,
not a second copy of the list here, is its source of truth as the package
grows, since a hand-maintained duplicate would only ever be as current as
its last edit.

This package has no public surface of its own: no code outside it, other
than ``engrava_core.py``, imports from it -- tests aside, which import a
module here directly where a patch or an assertion needs the real object,
not the facade's re-exported binding of it.
"""

from __future__ import annotations
