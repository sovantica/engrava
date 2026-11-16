"""Extension manifest discovery.

Discovers installed extension packages by scanning the ``engrava.extensions``
entry-point group.  Discovery is opt-in, and it runs in two places only:

* when a store is built from a configuration with ``extension_discover`` set,
  the store builder calls :func:`discover_manifests` itself, once, with
  ``strict=True``;
* when a caller invokes :func:`discover_manifests` directly and passes the
  result to the store constructor::

    from engrava import SqliteEngravaCore, discover_manifests

    store = SqliteEngravaCore(db, manifests=discover_manifests())
    await store.ensure_schema()

Building an :class:`~engrava.config.EngravaConfig` never scans anything:
schema migrations have side-effects (ALTER TABLE, CREATE TABLE) and should
only run when the caller opts in.

The path ``engrava.extensions.discovery`` is a deprecated alias that resolves to
this module.
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

from engrava.config_validation import ConfigError, own_str
from engrava.domain.exceptions import CorruptRecordError
from engrava.infrastructure.exception_text import (
    _describe_for_log,
    _exception_text,
    _frame_only_stack,
)

if TYPE_CHECKING:
    from engrava.domain.manifest import ExtensionManifest

logger = logging.getLogger(__name__)

_DEFAULT_GROUP = "engrava.extensions"


def discover_manifests(
    group: str = _DEFAULT_GROUP,
    *,
    strict: bool = False,
) -> list[ExtensionManifest]:
    """Return ``ExtensionManifest`` objects from installed packages.

    Scans *group* for entry points whose loaded value is either an
    ``ExtensionManifest`` instance or a no-argument callable that returns one.
    By default an entry point that fails to load, or that yields something
    other than a manifest, is skipped with a ``WARNING`` log.  With
    ``strict=True`` it raises instead, so a broken installed extension is not
    silently dropped.

    This function is **opt-in**: the caller decides whether to enable
    discovery and passes the result explicitly to the store constructor.

    Args:
        group: Entry-point group name to scan.
            Defaults to ``"engrava.extensions"``.
        strict: When ``True``, an entry point that fails to load or yields a
            non-manifest raises :class:`~engrava.config.ConfigError` naming
            the entry point and the cause, instead of being skipped.

    Returns:
        Ordered list of discovered ``ExtensionManifest`` instances.

    Raises:
        ConfigError: With ``strict=True``, when an entry point fails to load
            or yields something other than an ``ExtensionManifest``.

    Examples:
        >>> from engrava import discover_manifests
        >>> manifests = discover_manifests()  # doctest: +SKIP
        >>> store = SqliteEngravaCore(db, manifests=manifests)  # doctest: +SKIP

    """
    from engrava.domain.manifest import ExtensionManifest  # noqa: PLC0415

    result: list[ExtensionManifest] = []
    for ep in entry_points(group=group):
        try:
            obj = ep.load()
            if callable(obj) and not isinstance(obj, ExtensionManifest):
                obj = obj()
            if isinstance(obj, ExtensionManifest):
                result.append(obj)
                continue
            yielded = own_str(type(obj).__name__)
        except CorruptRecordError:
            # Loading and calling an entry point runs extension code. A damaged stored
            # record it meets is not a failure to load, strictly or leniently.
            raise
        except Exception as exc:
            if strict:
                msg = (
                    f"Failed to load extension manifest {ep.name!r} from group {group!r}: "
                    f"{_exception_text(exc)}"
                )
                raise ConfigError(msg) from exc
            logger.warning(
                "Failed to load extension manifest %r from group %r: %s; stack (file:line "
                "in function, not a full exception-chain rendering):\n%s",
                ep.name,
                group,
                _describe_for_log(exc),
                _frame_only_stack(exc),
            )
            continue
        if strict:
            msg = (
                f"Entry point {ep.name!r} in group {group!r} yielded {yielded!r} "
                "instead of an ExtensionManifest"
            )
            raise ConfigError(msg)
        logger.warning(
            "Entry point %r in group %r yielded %r instead of an ExtensionManifest; skipping.",
            ep.name,
            group,
            yielded,
        )
    return result
