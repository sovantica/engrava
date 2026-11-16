"""Internal composition root for optional Engrava components."""

from __future__ import annotations

import importlib

from engrava.config import DreamingConfig
from engrava.config_validation import ConfigError
from engrava.domain.exceptions import CorruptRecordError
from engrava.domain.protocols.dreaming import DreamingConsolidatorProtocol
from engrava.infrastructure.exception_text import _exception_text, _type_name


def compose_dreaming_consolidator(config: DreamingConfig) -> DreamingConsolidatorProtocol:
    """Build the configured Dreaming implementation at the application boundary.

    The implementation is the class or factory named by
    ``config.implementation``, a dotted path resolved here the way
    :func:`~engrava.config.resolve_hooks` resolves a hooks class: imported by
    name, called with the ``DreamingConfig``, and required to satisfy
    :class:`~engrava.domain.protocols.dreaming.DreamingConsolidatorProtocol`.
    Nothing in infrastructure or configuration imports the implementation.

    Args:
        config: Parsed, enabled Dreaming configuration.

    Returns:
        A backend-independent consolidator built by the configured
        implementation.

    Raises:
        ConfigError: If the path is not a dotted path, its module cannot be
            imported, the module has no such attribute or reading it raises
            (a lazy export whose dependency is missing), the attribute cannot
            be called with the config, or what it returns is not a
            consolidator. The message names the path and the cause is kept.

    """
    path = config.implementation
    module_path, _, attribute = path.rpartition(".")
    if not module_path or not attribute:
        msg = f"extensions.dreaming.implementation must be a dotted path (got {path!r})"
        raise ConfigError(msg)

    try:
        module = importlib.import_module(module_path)
    except CorruptRecordError:
        # Importing runs extension code; a damaged stored record it meets is a
        # store-integrity error, not a configuration error.
        raise
    except Exception as exc:
        msg = f"Cannot import dreaming implementation {path!r}: {_exception_text(exc)}"
        raise ConfigError(msg) from exc

    try:
        factory = getattr(module, attribute)
    except AttributeError as exc:
        msg = f"Dreaming implementation {path!r} not found: {module_path!r} has no {attribute!r}"
        raise ConfigError(msg) from exc
    except CorruptRecordError:
        # A lazy module attribute runs extension code too.
        raise
    except Exception as exc:
        msg = f"Cannot read dreaming implementation {path!r}: {_exception_text(exc)}"
        raise ConfigError(msg) from exc

    try:
        consolidator = factory(config)
    except CorruptRecordError:
        raise
    except Exception as exc:
        msg = f"Cannot build dreaming implementation {path!r}: {_exception_text(exc)}"
        raise ConfigError(msg) from exc

    if not isinstance(consolidator, DreamingConsolidatorProtocol):
        msg = (
            f"Dreaming implementation {path!r} built {_type_name(consolidator)!r}, which is "
            "not a consolidator (it needs an async run_consolidation(store, current_cycle) method)"
        )
        raise ConfigError(msg)
    return consolidator
