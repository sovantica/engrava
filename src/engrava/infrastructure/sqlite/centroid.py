"""Re-exports of the centroid computation.

The deterministic implementation lives in :mod:`engrava.domain.dreaming`; this module
re-exports it under ``engrava.infrastructure.sqlite.centroid``.
"""

from engrava.domain.dreaming import CENTROID_MODEL_NAME, compute_centroid

__all__ = ["CENTROID_MODEL_NAME", "compute_centroid"]
