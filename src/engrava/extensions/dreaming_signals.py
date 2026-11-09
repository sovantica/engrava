"""Re-exports of the Dreaming signal implementations.

The backend-independent implementations live in :mod:`engrava.domain.dreaming`;
this module re-exports them under ``engrava.extensions.dreaming_signals``.
"""

from engrava.domain.dreaming import (
    DEFAULT_SIGNALS,
    ActionOutcomeSignal,
    ConfidenceSignal,
    ConfirmationSignal,
    DreamingContext,
    DreamingSignalProtocol,
    FrequencySignal,
    RecencySignal,
    StalenessSignal,
    default_signal_active,
)

__all__ = [
    "DEFAULT_SIGNALS",
    "ActionOutcomeSignal",
    "ConfidenceSignal",
    "ConfirmationSignal",
    "DreamingContext",
    "DreamingSignalProtocol",
    "FrequencySignal",
    "RecencySignal",
    "StalenessSignal",
    "default_signal_active",
]
