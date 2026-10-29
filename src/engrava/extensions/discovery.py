"""Deprecated alias for the relocated manifest-discovery module.

``engrava.extensions.discovery`` was never an extension in the architectural
sense used by this package: it is the loader that finds extensions, which
infrastructure needs in order to function, and it now lives at
:mod:`engrava.infrastructure.extension_discovery`.  Import
``discover_manifests`` from there, or from the ``engrava`` package.

This module is an **alias**, not a re-export.  It installs the *same* module
object under this name in :data:`sys.modules`, so a consumer who patches an
attribute through the old path is observed through the new one, exactly as
for :mod:`engrava.extensions.vector_sqlite_vec`.  Importing it emits a
:class:`DeprecationWarning`; the alias is removed in a later minor release.
"""

from __future__ import annotations

import sys
import warnings

from engrava.infrastructure import extension_discovery as _extension_discovery

warnings.warn(
    "engrava.extensions.discovery is deprecated and will be removed in a later minor "
    "release; import discover_manifests from engrava.infrastructure.extension_discovery "
    "(or from engrava) instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _extension_discovery
