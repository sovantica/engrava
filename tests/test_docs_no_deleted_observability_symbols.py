"""Free public docs must not mention the observability hook API.

They must not name the hook protocol, dispatcher, gates or event types listed in
``FORBIDDEN_SYMBOLS``. They may use snapshot metrics terminology ("metrics snapshot", etc.).
"""

from __future__ import annotations

from pathlib import Path

DOCS_ROOT = Path(__file__).resolve().parent.parent / "docs"

# Symbols that must never appear in Free docs.
FORBIDDEN_SYMBOLS = (
    "EngravaObservabilityHooksProtocol",
    "ObservabilityDispatcher",
    "ObservabilityGates",
    "DefaultObservabilityHooks",
    "register_observability_hook",
    "domain.protocols.observability_hooks",
    "domain.models.observability",
)


def test_docs_do_not_reference_deleted_observability_symbols() -> None:
    """Walk all .md files under engrava/docs/ and assert no forbidden symbol."""
    for md_path in DOCS_ROOT.rglob("*.md"):
        text = md_path.read_text(encoding="utf-8")
        for symbol in FORBIDDEN_SYMBOLS:
            assert symbol not in text, (
                f"{md_path.relative_to(DOCS_ROOT.parent)} references "
                f"forbidden symbol {symbol!r}. "
                f"Update docs to remove the reference."
            )


def test_benchmarks_directory_not_present() -> None:
    """The repository has no top-level benchmarks/ directory."""
    benchmarks_dir = DOCS_ROOT.parent / "benchmarks"
    assert not benchmarks_dir.exists(), (
        f"a top-level benchmarks/ directory should not exist. Found: {benchmarks_dir}. "
        f"Run: rm -rf engrava/benchmarks/"
    )
