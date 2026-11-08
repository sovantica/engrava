"""Layer 3b of the documentation-example tests: documented signatures equal shipped ones.

Three documentation blocks do nothing but state an interface: the
``EmbeddingProviderProtocol`` and ``DerivedRecordProducerProtocol`` class bodies and the
``search_hybrid`` signature in ``docs/api-reference.md``. Running them proves nothing (their
bodies are ``...``), so each is compared with what the package ships:

* **member names**: a protocol documents exactly the public members the shipped protocol
  has, no more and no fewer;
* **member kind**: each member is a property, a method or an async method on both sides;
* **signature**: each member's parameters agree in name, order, kind (positional-only,
  keyword-only, ``*args``, ...) and default.

Annotations are not compared: they name types the block does not import. A documented
provider built to the page then satisfies ``isinstance`` against the shipped protocol and
works wherever the package calls it, which is what the page promises a reader.

Each row carries the digest of its block's text, so an edit under an unchanged anchor fails
until the row is reviewed. The three blocks are listed in ``BEHAVIOUR_BLOCKS`` in
``test_docs_examples_coverage.py``; a test below holds the two lists together.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, Protocol

import pytest

from tests.docs import _md_blocks
from tests.docs._md_blocks import REPO_ROOT, block_digest, extract_python_blocks
from tests.docs.test_docs_examples_coverage import BEHAVIOUR_BLOCKS, COMPILE_ONLY

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@dataclass(frozen=True)
class ConformanceBlock:
    """One documented interface compared with the shipped one.

    Attributes:
        path: Markdown path relative to the repository root.
        anchor: A substring unique to the block within its file.
        digest: ``block_digest`` of the block's text when the row was reviewed.
        documented: The name the block defines (a class or a function).
        shipped: ``module:Qualified.name`` of the shipped object to compare with.
        drops_self: The block documents a bound method, so its signature leaves out the
            ``self`` the shipped function carries.
        prelude: Code run before the block that binds the names it needs while it is
            being defined (a base class, for example), as a reader's imports would.
    """

    path: str
    anchor: str
    digest: str
    documented: str
    shipped: str
    drops_self: bool = False
    prelude: str = "from __future__ import annotations\nfrom typing import Protocol\n\n"


CONFORMANCE_BLOCKS: tuple[ConformanceBlock, ...] = (
    ConformanceBlock(
        path="docs/api-reference.md",
        anchor="class EmbeddingProviderProtocol(Protocol)",
        digest="681bca6f0386d296",
        documented="EmbeddingProviderProtocol",
        shipped="engrava:EmbeddingProviderProtocol",
    ),
    ConformanceBlock(
        path="docs/api-reference.md",
        anchor="class DerivedRecordProducerProtocol(Protocol)",
        digest="8373db39f327b61c",
        documented="DerivedRecordProducerProtocol",
        shipped="engrava:DerivedRecordProducerProtocol",
    ),
    ConformanceBlock(
        path="docs/api-reference.md",
        anchor="async def search_hybrid(",
        digest="aff9116fbb9407f3",
        documented="search_hybrid",
        shipped="engrava:SqliteEngravaCore.search_hybrid",
        drops_self=True,
    ),
)


def _load_shipped(spec: str) -> object:
    """Resolve ``module:Qualified.name`` to the shipped object."""
    module_name, _, qualified = spec.partition(":")
    shipped: object = importlib.import_module(module_name)
    for part in qualified.split("."):
        shipped = getattr(shipped, part)
    return shipped


def _public_members(cls: type) -> dict[str, object]:
    """Return a class's public members, inherited ones included, bases first.

    ``Protocol``, ``Generic`` and ``object`` carry machinery, not interface, so they are
    skipped.
    """
    members: dict[str, object] = {}
    for klass in reversed(cls.__mro__):
        if klass in (object, Protocol, Generic):
            continue
        members.update({n: v for n, v in vars(klass).items() if not n.startswith("_")})
    return members


def _kind(member: object) -> str:
    """Name what a member is: a property, a method, an async method, or something else."""
    if isinstance(member, property):
        return "property"
    if inspect.iscoroutinefunction(member):
        return "async method"
    if inspect.isfunction(member):
        return "method"
    return "attribute"


def _parameters(member: object, *, drop_self: bool) -> list[inspect.Parameter]:
    """Return a member's parameters (a property's getter is read), minus ``self`` if asked."""
    function = member.fget if isinstance(member, property) else member
    parameters = list(inspect.signature(function).parameters.values())  # type: ignore[arg-type]
    if drop_self and parameters and parameters[0].name == "self":
        parameters = parameters[1:]
    return parameters


def _member_problems(
    name: str, documented: object, shipped: object, *, drop_self: bool = False
) -> list[str]:
    """Compare one documented member with the shipped one by kind and by signature."""
    documented_kind, shipped_kind = _kind(documented), _kind(shipped)
    if documented_kind != shipped_kind:
        return [f"{name}: documented as kind {documented_kind!r}, shipped as kind {shipped_kind!r}"]
    if documented_kind == "attribute":
        return []
    documented_parameters = _parameters(documented, drop_self=False)
    shipped_parameters = _parameters(shipped, drop_self=drop_self)
    documented_names = [p.name for p in documented_parameters]
    shipped_names = [p.name for p in shipped_parameters]
    if documented_names != shipped_names:
        message = (
            f"{name}: documented parameters {documented_names} differ from the shipped "
            f"parameters {shipped_names}"
        )
        return [message]
    problems: list[str] = []
    for documented_parameter, shipped_parameter in zip(
        documented_parameters, shipped_parameters, strict=True
    ):
        parameter = documented_parameter.name
        if documented_parameter.kind != shipped_parameter.kind:
            problems.append(
                f"{name}: parameter {parameter!r} is {documented_parameter.kind.description} "
                f"in the documentation but {shipped_parameter.kind.description} when shipped"
            )
        if documented_parameter.default != shipped_parameter.default:
            problems.append(
                f"{name}: parameter {parameter!r} defaults to "
                f"{documented_parameter.default!r} in the documentation but "
                f"{shipped_parameter.default!r} when shipped"
            )
    return problems


def _define_documented(row: ConformanceBlock, body: str) -> object:
    """Execute the block after its prelude, with annotations left unevaluated.

    The prelude opens with ``from __future__ import annotations`` and is compiled together
    with the block, so the names the block uses only in annotations need no binding.

    Returns:
        The object the block defines under the row's ``documented`` name.
    """
    namespace: dict[str, object] = {}
    exec(compile(row.prelude + body, "<doc-block>", "exec"), namespace)  # noqa: S102
    return namespace[row.documented]


def conformance_problems(row: ConformanceBlock, *, shipped: object | None = None) -> list[str]:
    """Compare a row's documented interface with the shipped one; return what differs.

    Args:
        row: The row to check.
        shipped: The object to compare with, when a test substitutes a patched copy of
            the shipped one; the row's own ``shipped`` object otherwise.

    Returns:
        One message per difference, each led by the block's location; empty when the
        documented interface equals the shipped one.
    """
    path = _md_blocks.REPO_ROOT / row.path
    blocks = [b for b in extract_python_blocks(path) if row.anchor in b.body]
    if len(blocks) != 1:
        return [f"{row.path}: expected one block containing {row.anchor!r}, found {len(blocks)}"]
    block = blocks[0]
    current = block_digest(block.body)
    if current != row.digest:
        message = (
            f"{block.location}: the block anchored on {row.anchor!r} changed after its row "
            f"was reviewed (row digest {row.digest!r}, current {current!r}). Compare the "
            f"new text with the shipped interface, then set the digest to {current!r}."
        )
        return [message]
    try:
        documented = _define_documented(row, block.body)
    except Exception as exc:  # noqa: BLE001 - any failure to define is the finding
        return [f"{block.location}: the block does not define {row.documented!r}: {exc!r}"]
    target = shipped if shipped is not None else _load_shipped(row.shipped)
    if isinstance(documented, type) and isinstance(target, type):
        documented_members = _public_members(documented)
        shipped_members = _public_members(target)
        messages = [
            f"{row.documented}: shipped member {name!r} is not documented"
            for name in sorted(shipped_members.keys() - documented_members.keys())
        ]
        messages += [
            f"{row.documented}: documented member {name!r} is not shipped"
            for name in sorted(documented_members.keys() - shipped_members.keys())
        ]
        for name in sorted(documented_members.keys() & shipped_members.keys()):
            messages += _member_problems(
                f"{row.documented}.{name}", documented_members[name], shipped_members[name]
            )
    else:
        messages = _member_problems(row.documented, documented, target, drop_self=row.drops_self)
    return [f"{block.location}: {message}" for message in messages]


@pytest.mark.parametrize("row", CONFORMANCE_BLOCKS, ids=[r.documented for r in CONFORMANCE_BLOCKS])
def test_documented_interface_equals_the_shipped_one(row: ConformanceBlock) -> None:
    """Each documented protocol or signature has the shipped members, kinds and signatures."""
    assert conformance_problems(row) == []


def test_conformance_rows_are_the_behaviour_asserted_blocks() -> None:
    """The three conformance blocks are in ``BEHAVIOUR_BLOCKS`` and not in ``COMPILE_ONLY``."""
    behaviour = {(rel, anchor) for rel, anchor, _digest in BEHAVIOUR_BLOCKS}
    compile_only = {(rel, anchor) for rel, anchor, _reason, _note, _digest in COMPILE_ONLY}
    for row in CONFORMANCE_BLOCKS:
        assert (row.path, row.anchor) in behaviour
        assert (row.path, row.anchor) not in compile_only


# ---------------------------------------------------------------------------
# The check fails when the documentation or the shipped interface drifts.
# ---------------------------------------------------------------------------


def _row(documented: str) -> ConformanceBlock:
    return next(r for r in CONFORMANCE_BLOCKS if r.documented == documented)


def _edited_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    row: ConformanceBlock,
    edit: Callable[[str], str],
) -> ConformanceBlock:
    """Copy the row's page with the block edited, point the tests at it, and re-pin the row.

    The row's digest is updated to the edited block, so the digest check passes and only
    the comparison with the shipped interface can fail.
    """
    page = tmp_path / row.path
    page.parent.mkdir(parents=True, exist_ok=True)
    original = (REPO_ROOT / row.path).read_text(encoding="utf-8")
    edited = edit(original)
    assert edited != original, "the edit changed nothing"
    page.write_text(edited, encoding="utf-8")
    monkeypatch.setattr(_md_blocks, "REPO_ROOT", tmp_path)
    block = next(b for b in extract_python_blocks(page) if row.anchor in b.body)
    return replace(row, digest=block_digest(block.body))


_EMBED_BATCH_LINE = "    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...\n"


def test_a_protocol_block_that_omits_a_shipped_member_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page as it stood before ``embed_batch`` was documented fails the check."""
    row = _edited_copy(
        tmp_path,
        monkeypatch,
        _row("EmbeddingProviderProtocol"),
        lambda text: text.replace(_EMBED_BATCH_LINE, "", 1),
    )
    problems = conformance_problems(row)
    assert len(problems) == 1
    assert "embed_batch" in problems[0]
    assert "is not documented" in problems[0]


def test_a_shipped_member_that_gains_a_required_keyword_fails_the_block() -> None:
    """A patched copy of the shipped protocol whose ``embed_batch`` needs a keyword fails.

    A comparison of member names alone would pass here; the signature is what differs.
    """
    from engrava.domain.protocols import embedding_provider

    source = inspect.getsource(embedding_provider)
    original = "async def embed_batch(self, texts: list[str]) -> list[list[float]]:"
    patched_source = source.replace(
        original,
        "async def embed_batch(\n"
        "        self, texts: list[str], *, normalize: bool\n"
        "    ) -> list[list[float]]:",
    )
    assert patched_source != source
    namespace: dict[str, object] = {}
    exec(compile(patched_source, "<patched-protocol>", "exec"), namespace)  # noqa: S102
    patched = namespace["EmbeddingProviderProtocol"]
    assert isinstance(patched, type)

    row = _row("EmbeddingProviderProtocol")
    documented = _define_documented(row, _only_block(row).body)
    assert isinstance(documented, type)
    assert _public_members(documented).keys() == _public_members(patched).keys()
    problems = conformance_problems(row, shipped=patched)
    assert len(problems) == 1
    assert "embed_batch" in problems[0]
    assert "normalize" in problems[0]


def _only_block(row: ConformanceBlock) -> _md_blocks.CodeBlock:
    (block,) = (
        b for b in extract_python_blocks(_md_blocks.REPO_ROOT / row.path) if row.anchor in b.body
    )
    return block


@pytest.mark.parametrize(
    ("documented", "old", "new", "expected"),
    [
        pytest.param(
            "DerivedRecordProducerProtocol",
            "self, thought: ThoughtRecord, ctx: DeriveContext",
            "self, record: ThoughtRecord, ctx: DeriveContext",
            "derive_records: documented parameters",
            id="protocol-parameter-renamed",
        ),
        pytest.param(
            "search_hybrid",
            "    top_k: int = 10,\n",
            "    limit: int = 10,\n",
            "documented parameters",
            id="signature-parameter-renamed",
        ),
        pytest.param(
            "search_hybrid",
            "    include_archived: bool = False,\n",
            "    include_archived: bool = True,\n",
            "defaults to True in the documentation",
            id="signature-default-changed",
        ),
        pytest.param(
            "search_hybrid",
            "    query_vector: list[float] | None = None,\n    *,\n",
            "    query_vector: list[float] | None = None,\n",
            "'top_k' is positional or keyword in the documentation but keyword-only",
            id="signature-keyword-marker-dropped",
        ),
        pytest.param(
            "EmbeddingProviderProtocol",
            "    @property\n    def dimension(self) -> int: ...\n",
            "    def dimension(self) -> int: ...\n",
            "documented as kind 'method', shipped as kind 'property'",
            id="member-kind-property-to-method",
        ),
        pytest.param(
            "EmbeddingProviderProtocol",
            "    async def embed(self, text: str) -> list[float]: ...\n",
            "    def embed(self, text: str) -> list[float]: ...\n",
            "documented as kind 'method', shipped as kind 'async method'",
            id="member-kind-async-to-sync",
        ),
        pytest.param(
            "EmbeddingProviderProtocol",
            _EMBED_BATCH_LINE,
            _EMBED_BATCH_LINE + "    async def warm_up(self) -> None: ...\n",
            "documented member 'warm_up' is not shipped",
            id="documented-member-not-shipped",
        ),
    ],
)
def test_a_drifted_block_fails_the_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    documented: str,
    old: str,
    new: str,
    expected: str,
) -> None:
    """Each kind of drift in a test copy of the block is named by the check."""
    row = _edited_copy(
        tmp_path, monkeypatch, _row(documented), lambda text: text.replace(old, new, 1)
    )
    problems = conformance_problems(row)
    assert problems, "the drift went unnoticed"
    assert any(expected in problem for problem in problems), problems


def test_an_edited_block_fails_until_its_row_is_reviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change under an unchanged anchor is reported by digest before any comparison."""
    row = _row("DerivedRecordProducerProtocol")
    edited = _edited_copy(
        tmp_path,
        monkeypatch,
        row,
        lambda text: text.replace(
            "    ) -> Sequence[DerivedRecord]: ...", "    ) -> Sequence[DerivedRecord]:  ...", 1
        ),
    )
    stale = replace(edited, digest=row.digest)
    problems = conformance_problems(stale)
    assert len(problems) == 1
    assert problems[0].startswith("docs/api-reference.md:")
    assert "changed after its row was reviewed" in problems[0]
    assert conformance_problems(edited) == []
