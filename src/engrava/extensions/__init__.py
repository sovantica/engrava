"""engrava extensions package.

Extensions provide optional capabilities to engrava:
- ``dreaming``: Periodic memory consolidation

KNN vector search via sqlite-vec lives in
:mod:`engrava.infrastructure.sqlite.vector_sqlite_vec` — it is a SQLite
adapter, not an extension. ``engrava.extensions.vector_sqlite_vec`` remains
importable as a deprecated alias to that module, and so does
``engrava.extensions.discovery``, which now lives at
:mod:`engrava.infrastructure.extension_discovery`.
"""
