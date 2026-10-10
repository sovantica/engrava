"""The five facade stubs delegate completely and correctly to ``RetrievalEngine``.

Three checks. The first two read signatures and parse source with ``ast``
without running any of the moved bodies themselves (the AST tool and the
search-contract suite already prove those unchanged); the third does run
one of them, ``recall``, through a real subclass, to prove reachability
rather than shape:

1. **Signature parity.** Each engine method's ``inspect.signature``, with
   ``self`` dropped, equals the facade stub's: same parameter names, kinds,
   defaults and annotations, in the same order. A drifted default or a
   dropped parameter on either side shows up here before it reaches a caller.
2. **Full keyword forwarding.** Each stub's body, read with ``ast`` rather
   than run, is its original docstring followed by exactly one statement:
   ``return await self._retrieval.<name>(p1=p1, ..., pn=pn)``, every
   parameter forwarded by keyword, in signature order, with no stray
   ``*args``/``**kwargs`` and no parameter silently dropped.
3. **Override reachability (A3).** A subclass of ``SqliteEngravaCore`` that
   overrides ``search_hybrid`` must still see a call ``recall`` makes --
   ``recall``'s own body lives on ``RetrievalEngine`` now, and it must reach
   the override through ``self._core.search_hybrid(...)``, never through a
   direct sibling call that would bypass it -- the shape a downstream
   subclass that wraps ``search_hybrid`` (for observability, say) relies on.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava.domain.models.search import HybridSearchResult
from engrava.infrastructure.sqlite.core.retrieval import RetrievalEngine
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

#: The five public methods whose body moved to ``RetrievalEngine`` behind a
#: delegating stub.
_STUB_NAMES: tuple[str, ...] = (
    "recall",
    "search_similar",
    "search_fts",
    "search_hybrid",
    "search_reflections_only",
)


def _params_without_self(signature: inspect.Signature) -> dict[str, inspect.Parameter]:
    """Return *signature*'s parameters, with a leading ``self`` dropped."""
    params = dict(signature.parameters)
    params.pop("self", None)
    return params


@pytest.mark.parametrize("name", _STUB_NAMES)
def test_engine_signature_matches_the_facade_stub(name: str) -> None:
    """``RetrievalEngine.<name>``'s signature equals the facade stub's, modulo ``self``.

    A planted mutation this test must catch: change the default of
    ``threshold`` on ``RetrievalEngine.search_similar`` -- the two signatures
    then disagree on that one parameter's default.
    """
    facade_sig = inspect.signature(getattr(SqliteEngravaCore, name))
    engine_sig = inspect.signature(getattr(RetrievalEngine, name))

    facade_params = _params_without_self(facade_sig)
    engine_params = _params_without_self(engine_sig)

    assert list(engine_params) == list(facade_params), (
        f"{name}: parameter names/order differ: "
        f"facade={list(facade_params)} engine={list(engine_params)}"
    )
    for param_name, facade_param in facade_params.items():
        engine_param = engine_params[param_name]
        assert engine_param.kind == facade_param.kind, (
            f"{name}.{param_name}: kind differs: "
            f"facade={facade_param.kind} engine={engine_param.kind}"
        )
        assert engine_param.default == facade_param.default, (
            f"{name}.{param_name}: default differs: "
            f"facade={facade_param.default!r} engine={engine_param.default!r}"
        )
        assert engine_param.annotation == facade_param.annotation, (
            f"{name}.{param_name}: annotation differs: "
            f"facade={facade_param.annotation!r} engine={engine_param.annotation!r}"
        )
    assert engine_sig.return_annotation == facade_sig.return_annotation, (
        f"{name}: return annotation differs: "
        f"facade={facade_sig.return_annotation!r} engine={engine_sig.return_annotation!r}"
    )


def _facade_method_node(name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Parse ``engrava_core.py`` from its live source and return ``SqliteEngravaCore.<name>``."""
    source_path = inspect.getsourcefile(SqliteEngravaCore)
    assert source_path is not None, "SqliteEngravaCore has no resolvable source file"
    tree = ast.parse(Path(source_path).read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SqliteEngravaCore"
    )
    return next(
        n
        for n in cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def _expected_forwarded_keywords(name: str) -> list[str]:
    """Return the parameter names the stub must forward, in signature order."""
    return list(_params_without_self(inspect.signature(getattr(SqliteEngravaCore, name))))


@pytest.mark.parametrize("name", _STUB_NAMES)
def test_stub_body_is_docstring_then_one_full_keyword_forwarding_call(name: str) -> None:
    """The stub's body is its docstring, then exactly one forwarding ``return``.

    Two planted mutations this test must catch: delete
    ``include_archived=include_archived`` from the ``search_fts`` stub (a
    dropped parameter -- the keyword list then misses one name); and have the
    stub call ``self.search_hybrid(...)`` instead of
    ``self._retrieval.search_hybrid(...)`` (the body is no longer the one
    expected shape at all).
    """
    node = _facade_method_node(name)

    assert len(node.body) == 2, (
        f"{name}: expected exactly [docstring, return-call], got {len(node.body)} statements"
    )
    docstring_stmt, return_stmt = node.body
    assert isinstance(docstring_stmt, ast.Expr), f"{name}: first statement is not an expression"
    assert isinstance(docstring_stmt.value, ast.Constant), (
        f"{name}: first statement is not a string constant"
    )
    assert isinstance(docstring_stmt.value.value, str), (
        f"{name}: first statement's constant is not a string"
    )

    assert isinstance(return_stmt, ast.Return), f"{name}: second statement is not a return"
    call_expr = return_stmt.value
    assert call_expr is not None, f"{name}: bare 'return' with no value"
    if isinstance(node, ast.AsyncFunctionDef):
        assert isinstance(call_expr, ast.Await), f"{name}: expected 'await' in an async stub"
        call: ast.expr = call_expr.value
    else:
        call = call_expr
    assert isinstance(call, ast.Call), f"{name}: return value is not a call"

    # The call target is self._retrieval.<name>.
    assert isinstance(call.func, ast.Attribute), f"{name}: call target is not an attribute access"
    assert call.func.attr == name, f"{name}: call target method is {call.func.attr!r}"
    retrieval_ref = call.func.value
    assert isinstance(retrieval_ref, ast.Attribute), f"{name}: no .self._retrieval attribute chain"
    assert retrieval_ref.attr == "_retrieval", f"{name}: delegates through {retrieval_ref.attr!r}"
    self_ref = retrieval_ref.value
    assert isinstance(self_ref, ast.Name), f"{name}: innermost call receiver is not a bare name"
    assert self_ref.id == "self", f"{name}: innermost call receiver is {self_ref.id!r}"

    # Every parameter is forwarded by keyword, in signature order, nothing positional.
    assert call.args == [], f"{name}: stub forwards a positional argument"
    forwarded = [kw.arg for kw in call.keywords]
    expected = _expected_forwarded_keywords(name)
    assert forwarded == expected, f"{name}: forwarded={forwarded} expected={expected}"
    for keyword in call.keywords:
        assert isinstance(keyword.value, ast.Name), (
            f"{name}: keyword {keyword.arg!r}'s value is not a bare name"
        )
        assert keyword.value.id == keyword.arg, (
            f"{name}: keyword {keyword.arg!r} is forwarded as {keyword.value.id!r}"
        )


class _ObservingStore(SqliteEngravaCore):
    """A subclass overriding ``search_hybrid``, the shape a wrapping subclass relies on."""

    override_ran = False
    override_result = HybridSearchResult(
        results=[("override-marker", 1.0)], backends_used=frozenset()
    )

    async def search_hybrid(self, *args: object, **kwargs: object) -> HybridSearchResult:
        type(self).override_ran = True
        return self.override_result


@pytest.fixture
async def observing_store() -> AsyncIterator[_ObservingStore]:
    """A fresh ``_ObservingStore``, schema-bootstrapped, closed at teardown."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    store = _ObservingStore(conn)
    await store.ensure_schema()
    _ObservingStore.override_ran = False
    try:
        yield store
    finally:
        await conn.close()


async def test_recall_reaches_a_search_hybrid_override(observing_store: _ObservingStore) -> None:
    """``recall``, whose body now lives on ``RetrievalEngine``, still reaches the override.

    A planted mutation this test (and architecture rule 7) must catch:
    ``recall`` calling ``self.search_hybrid(...)`` instead of
    ``self._core.search_hybrid(...)`` inside ``RetrievalEngine`` -- the
    override would then never run, and this assertion would go red first.
    """
    assert _ObservingStore.override_ran is False

    result = await observing_store.recall("anything", top_k=5)

    assert _ObservingStore.override_ran is True, "recall did not reach the search_hybrid override"
    assert result is _ObservingStore.override_result, (
        "recall's result is not what the search_hybrid override returned"
    )
