"""No CLI module renders a whole exception into a message except through the helper.

The helper (``_exception_text``) is the only place the CLI reads an exception's text for a
message. This test keeps it so by walking the ``cli`` package's syntax trees.

**What the guard checks, exactly.** ``NAME`` is the target of an ``except ... as NAME`` clause
that encloses the node, or a parameter of the enclosing function annotated with an exception
class (``BaseException``, ``Exception`` or a name ending in ``Error`` or ``Exception``). The
guard fails on any of:

* an f-string replacement field ``{NAME}``, with any conversion or format spec, anywhere;
* a call ``str(NAME)`` anywhere inside the expression of an f-string replacement field, such
  as ``{str(NAME)}``, ``{str(NAME).strip()}`` or ``{(lambda: str(NAME))()}``;
* a call ``str(NAME)`` passed directly as an argument (positional or keyword) to
  ``click.echo``, ``click.ClickException`` or ``SystemExit``.

**Scopes.** A nested ``def``, ``async def`` or ``lambda`` is checked in two parts. Its
decorators, parameter defaults and annotations, and its return annotation, run where it is
defined, so they are checked against the enclosing scope's names, whatever its own parameters
are called. Its body is checked against the enclosing names minus every name one of its own
parameters binds (a nested function's own parameter of the same name is not the outer
handler's variable), plus its own parameters annotated with an exception class. A class body
starts with no names. The same shadowing holds inside a replacement field: a lambda's own
parameters hide ``NAME`` in its body, and so do the targets of a comprehension in its element,
conditions and later iterables (its first iterable runs in the enclosing scope), and a
target's own expressions (a subscript such as ``box[str(exc)]``) are checked as well. A target
binds only its bare names and the names in its tuple, list or starred unpacking; a subscript or
attribute target binds nothing.

The bodies of ``_describe_exception`` and ``_exception_text`` are exempt: they are where the
guarded extraction (``own_str(str(exc))``) happens. Their decorators, defaults and annotations
are not.

**What it does not check.** An alias (``error = exc``), ``%`` formatting, concatenation, a
``repr`` or any other way of reaching an exception's text; ``str(NAME)`` as an argument of any
other call; a class body, its bases and its decorators; a name rebound inside the handler by
an assignment or a walrus.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import engrava.cli

_EXEMPT_FUNCTIONS = frozenset({"_describe_exception", "_exception_text"})
_EXCEPTION_BASES = frozenset({"BaseException", "Exception"})
_EXCEPTION_SUFFIXES = ("Error", "Exception")


def _names_an_exception_class(annotation: ast.expr | None) -> bool:
    if isinstance(annotation, ast.Name):
        name = annotation.id
    elif isinstance(annotation, ast.Attribute):
        name = annotation.attr
    elif isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _names_an_exception_class(annotation.left) or _names_an_exception_class(
            annotation.right
        )
    else:
        return False
    return name in _EXCEPTION_BASES or name.endswith(_EXCEPTION_SUFFIXES)


def _parameters(args: ast.arguments) -> list[ast.arg]:
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        every.append(args.vararg)
    if args.kwarg is not None:
        every.append(args.kwarg)
    return every


def _exception_parameters(args: ast.arguments) -> frozenset[str]:
    return frozenset(a.arg for a in _parameters(args) if _names_an_exception_class(a.annotation))


def _definition_time_expressions(node: ast.AST) -> list[ast.expr]:
    """Return what a ``def``, ``async def`` or ``lambda`` evaluates where it is defined."""
    if isinstance(node, ast.Lambda):
        args = node.args
        expressions: list[ast.expr] = []
    else:
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        args = node.args
        expressions = [*node.decorator_list]
        if node.returns is not None:
            expressions.append(node.returns)
    expressions += args.defaults
    expressions += [d for d in args.kw_defaults if d is not None]
    expressions += [a.annotation for a in _parameters(args) if a.annotation is not None]
    return expressions


def _is_sink(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id == "SystemExit"
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "click"
        and func.attr in {"echo", "ClickException"}
    )


def _is_str_of(expr: ast.expr, names: frozenset[str]) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "str"
        and len(expr.args) == 1
        and not expr.keywords
        and isinstance(expr.args[0], ast.Name)
        and expr.args[0].id in names
    )


def _check(
    node: ast.AST, names: frozenset[str], where: str, found: list[str], *, in_field: bool
) -> None:
    if isinstance(node, ast.FormattedValue):
        value = node.value
        if isinstance(value, ast.Name) and value.id in names:
            found.append(f"{where}:{node.lineno}: f-string field {{{value.id}}}")
    elif isinstance(node, ast.Call):
        if in_field and _is_str_of(node, names):
            found.append(
                f"{where}:{node.lineno}:{node.col_offset}: str() of an exception in an f-string"
            )
        if _is_sink(node.func):
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            found.extend(
                f"{where}:{node.lineno}: str() of an exception passed to a message"
                for argument in arguments
                if _is_str_of(argument, names)
            )


def _walk_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    names: frozenset[str],
    where: str,
    found: list[str],
    in_field: bool,
) -> None:
    for expression in _definition_time_expressions(node):
        _walk(expression, names, where, found, in_field)
    if not isinstance(node, ast.Lambda) and node.name in _EXEMPT_FUNCTIONS:
        return
    bound = frozenset(a.arg for a in _parameters(node.args))
    inner = (names - bound) | _exception_parameters(node.args)
    body: list[ast.AST] = [node.body] if isinstance(node, ast.Lambda) else [*node.body]
    for part in body:
        _walk(part, inner, where, found, in_field)


def _target_names(target: ast.AST) -> frozenset[str]:
    # Only the names the target itself binds: a bare name, or names inside tuple, list and
    # starred unpacking. A subscript or attribute target binds nothing, and a nested scope
    # inside its expression (``box[tuple(exc for exc in xs)]``) binds only for itself.
    if isinstance(target, ast.Name):
        return frozenset({target.id})
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return frozenset().union(*(_target_names(element) for element in target.elts))
    return frozenset()


def _walk_comprehension(
    node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    names: frozenset[str],
    where: str,
    found: list[str],
    in_field: bool,
) -> None:
    # The first iterable runs in the enclosing scope; everything else sees the targets.
    _walk(node.generators[0].iter, names, where, found, in_field)
    bound = frozenset().union(*(_target_names(g.target) for g in node.generators))
    inner = names - bound
    for position, generator in enumerate(node.generators):
        if position:
            _walk(generator.iter, inner, where, found, in_field)
        # A target is an expression too: ``box[str(exc)]`` runs on every item.
        _walk(generator.target, inner, where, found, in_field)
        for condition in generator.ifs:
            _walk(condition, inner, where, found, in_field)
    elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
    for element in elements:
        _walk(element, inner, where, found, in_field)


def _walk(
    node: ast.AST,
    names: frozenset[str],
    where: str,
    found: list[str],
    in_field: bool = False,
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        _walk_function(node, names, where, found, in_field)
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        _walk_comprehension(node, names, where, found, in_field)
        return
    if isinstance(node, ast.ClassDef):
        for statement in node.body:
            _walk(statement, frozenset(), where, found)
        return
    if isinstance(node, ast.ExceptHandler):
        inner = names | {node.name} if node.name else names
        if node.type is not None:
            _walk(node.type, names, where, found)
        for statement in node.body:
            _walk(statement, inner, where, found)
        return
    _check(node, names, where, found, in_field=in_field)
    inside = in_field or isinstance(node, ast.FormattedValue)
    for child in ast.iter_child_nodes(node):
        _walk(child, names, where, found, inside)


def find_violations(source: str, where: str = "<source>") -> list[str]:
    """Return one line per place ``source`` renders an exception outside the helper."""
    found: list[str] = []
    _walk(ast.parse(source), frozenset(), where, found)
    return found


class TestThePackageHasNoUnguardedRender:
    def test_no_cli_module_renders_an_exception_directly(self) -> None:
        package = Path(engrava.cli.__file__).parent
        found: list[str] = []
        modules = sorted(package.glob("*.py"))
        assert modules, "the cli package was not found"
        for module in modules:
            source = module.read_text(encoding="utf-8")
            found.extend(find_violations(source, module.name))

        assert found == []


# Positive fixtures: each source must be reported.
_FLAGGED = {
    "handler-variable-in-an-f-string": """
def report():
    try:
        work()
    except ValueError as exc:
        click.echo(f"failed: {exc}")
""",
    "handler-variable-with-a-conversion": """
def report():
    try:
        work()
    except ValueError as exc:
        message = f"failed: {exc!r}"
""",
    "handler-variable-with-a-format-spec": """
def report():
    try:
        work()
    except ValueError as exc:
        message = f"failed: {exc:>20}"
""",
    "handler-variable-outside-a-message": """
def report():
    try:
        work()
    except (ValueError, KeyError) as exc:
        text = f"{exc}"
""",
    "handler-variable-in-an-async-function": """
async def report():
    try:
        await work()
    except OSError as exc:
        raise click.ClickException(f"failed: {exc}") from exc
""",
    "handler-variable-in-a-nested-block": """
def report(items):
    try:
        work()
    except ValueError as exc:
        for item in items:
            if item:
                message = f"{item}: {exc}"
""",
    "parameter-annotated-with-an-error-class": """
def report(exc: CorruptRecordError):
    return f"failed: {exc}"
""",
    "parameter-annotated-with-exception": """
def report(error: Exception):
    return f"failed: {error}"
""",
    "parameter-annotated-with-base-exception": """
def report(error: BaseException):
    return f"failed: {error}"
""",
    "parameter-annotated-with-a-dotted-class": """
def report(error: click.ClickException):
    return f"failed: {error}"
""",
    "keyword-only-parameter": """
def report(*, error: ValueError):
    return f"failed: {error}"
""",
    "str-passed-to-echo": """
def report():
    try:
        work()
    except ValueError as exc:
        click.echo(str(exc), err=True)
""",
    "str-passed-to-click-exception": """
def report():
    try:
        work()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
""",
    "str-passed-to-system-exit": """
def report():
    try:
        work()
    except ValueError as exc:
        raise SystemExit(str(exc))
""",
    "str-used-in-an-f-string": """
def report():
    try:
        work()
    except ValueError as exc:
        message = f"failed: {str(exc)}"
""",
    "str-of-a-parameter-passed-to-echo": """
def report(exc: ConfigError):
    click.echo(str(exc))
""",
    "a-nested-function-with-its-own-exception-parameter": """
def outer():
    def inner(exc: ValueError):
        return f"{exc}"
    return inner
""",
    "str-nested-in-a-replacement-field": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"failed: {str(exc).strip()}"
""",
    "str-nested-in-a-replacement-field-of-a-parameter": """
def report(exc: Exception):
    return f"{str(exc).strip()}"
""",
    "str-deep-in-a-replacement-expression": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"failed: {', '.join([str(exc), 'x'])}"
""",
    "str-in-a-nested-f-string-is-reported-once": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{f'{str(exc)}'}"
""",
    "default-of-a-nested-function": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner(text=f"{exc}"):
            return text
        return inner
""",
    "keyword-default-of-a-nested-function": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner(*, text=f"{exc}"):
            return text
        return inner
""",
    "default-of-an-async-nested-function": """
async def report():
    try:
        await work()
    except ValueError as exc:
        async def inner(text=f"{exc}"):
            return text
        return inner
""",
    "default-is-evaluated-before-the-parameter-shadows": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner(exc: str, text=f"{exc}"):
            return text
        return inner
""",
    "decorator-argument-of-a-nested-function": """
def report():
    try:
        work()
    except ValueError as exc:
        @decorate(f"{exc}")
        def inner():
            return None
        return inner
""",
    "parameter-annotation-of-a-nested-function": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner(value: f"{exc}"):
            return value
        return inner
""",
    "return-annotation-of-a-nested-function": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner() -> f"{exc}":
            return None
        return inner
""",
    "default-of-a-lambda": """
def report():
    try:
        work()
    except ValueError as exc:
        return lambda text=f"{exc}": text
""",
    "body-of-a-nested-function-sees-the-handler-variable": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner():
            return f"{exc}"
        return inner
""",
    "body-of-a-lambda-sees-the-handler-variable": """
def report():
    try:
        work()
    except ValueError as exc:
        return lambda: f"{exc}"
""",
    "lambda-in-a-field-renders-the-outer-exception": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{(lambda: str(exc))()}"
""",
    "lambda-default-in-a-field-renders-the-outer-exception": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{(lambda text=str(exc): text)()}"
""",
    "lambda-default-in-a-field-is-evaluated-before-the-parameter-shadows": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{(lambda exc, text=str(exc): text)(1)}"
""",
    "comprehension-element-in-a-field-renders-the-outer-exception": """
def report(items):
    try:
        work()
    except ValueError as exc:
        return f"{[str(exc) for _ in items]}"
""",
    "comprehension-first-iterable-sees-the-outer-exception": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{[1 for exc in [str(exc)]]}"
""",
    "comprehension-later-iterable-sees-the-outer-exception": """
def report(items):
    try:
        work()
    except ValueError as exc:
        return f"{[1 for item in items for other in [str(exc)]]}"
""",
    "comprehension-target-expression-in-a-field-renders-the-outer-exception": """
def report(exc: Exception):
    box = {}
    return f"{[1 for box[str(exc)] in [0]]}"
""",
    "comprehension-target-expression-renders-a-replacement-field": """
def report(exc: Exception):
    box = {}
    return [1 for box[f"{exc}"] in [0]]
""",
    "a-nested-scope-in-a-target-does-not-shadow-the-element": """
def report(exc: Exception):
    box = {}
    return [f"{exc}" for box[tuple(exc for exc in [1])] in [0]]
""",
    "a-nested-scope-in-a-target-does-not-shadow-a-field-element": """
def report(exc: Exception):
    box = {}
    return f"{[str(exc) for box[tuple(exc for exc in [1])] in [0]]}"
""",
    "an-exempt-function-keeps-its-definition-time-checks": """
def report():
    try:
        work()
    except ValueError as exc:
        def _describe_exception(error, text=f"{exc}"):
            return text
        return _describe_exception
""",
}


@pytest.mark.parametrize("source", list(_FLAGGED.values()), ids=list(_FLAGGED))
def test_the_guard_reports_it(source: str) -> None:
    assert len(find_violations(source)) == 1


# Negative fixtures: each source must pass.
_ALLOWED = {
    "the-guarded-extraction": """
def read(exc):
    try:
        return own_str(str(exc))
    except Exception as error:
        return "placeholder"
""",
    "the-describer-body-is-exempt": """
def _describe_exception(exc: BaseException) -> str:
    text = own_str(str(exc))
    return f"{type(exc).__name__}: {text} {exc}"
""",
    "the-text-helper-body-is-exempt": """
def _exception_text(exc: BaseException) -> str:
    try:
        return own_str(str(exc))
    except Exception as error:
        return f"{error}"
""",
    "the-helper-used-at-a-site": """
def report():
    try:
        work()
    except ValueError as exc:
        click.echo(f"failed: {_exception_text(exc)}", err=True)
""",
    "an-attribute-of-the-exception": """
def report():
    try:
        work()
    except CorruptRecordError as exc:
        click.echo(f"failed: {exc.record_id} {type(exc).__name__}")
""",
    "a-str-that-is-not-a-message": """
def report():
    try:
        work()
    except ValueError as exc:
        logger.warning("failed: %s", str(exc))
        text = str(exc)
""",
    "the-handler-variable-after-the-handler": """
def report():
    try:
        work()
    except ValueError as exc:
        pass
    exc = 3
    return f"{exc}"
""",
    "a-parameter-that-is-not-an-exception": """
def report(exc: str, path: Path):
    return f"{exc} {path}"
""",
    "an-unannotated-parameter": """
def report(exc):
    return f"{exc}"
""",
    "a-different-name-in-a-handler": """
def report(path):
    try:
        work()
    except ValueError as exc:
        click.echo(f"failed: {path}")
""",
    "a-nested-function-whose-own-parameter-shadows-the-handler-variable": """
def outer():
    try:
        work()
    except ValueError as exc:
        def inner(exc: str):
            return f"{exc}"
        return inner
""",
    "the-alias-is-outside-the-guard": """
def report():
    try:
        work()
    except ValueError as exc:
        error = exc
        click.echo(f"failed: {error}")
""",
    "percent-formatting-is-outside-the-guard": """
def report():
    try:
        work()
    except ValueError as exc:
        click.echo("failed: %s" % exc)
""",
    "concatenation-is-outside-the-guard": """
def report():
    try:
        work()
    except ValueError as exc:
        click.echo("failed: " + str(exc))
""",
    "str-of-another-name-passed-to-echo": """
def report(count):
    click.echo(str(count))
""",
    "str-of-another-name-in-a-replacement-field": """
def report(count):
    try:
        work()
    except ValueError as exc:
        return f"{str(count).strip()}"
""",
    "str-of-an-attribute-in-a-replacement-field": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{str(exc.args).strip()}"
""",
    "defaults-and-decorators-that-do-not-render-the-exception": """
def report(items):
    try:
        work()
    except ValueError as exc:
        @decorate("x", count=len(items))
        def inner(text="x", *, count=len(items)) -> int:
            return count
        return inner
""",
    "a-lambda-whose-own-parameter-shadows-the-handler-variable": """
def report():
    try:
        work()
    except ValueError as exc:
        return lambda exc: f"{exc}"
""",
    "a-variadic-parameter-shadows-the-handler-variable": """
def report():
    try:
        work()
    except ValueError as exc:
        def inner(*exc):
            return f"{exc}"
        return inner
""",
    "a-lambda-parameter-shadows-the-handler-variable-in-a-field": """
def report():
    try:
        work()
    except ValueError as exc:
        return f"{(lambda exc: str(exc))(42)}"
""",
    "a-comprehension-target-shadows-the-handler-variable-in-a-field": """
def report(items):
    try:
        work()
    except ValueError as exc:
        return f"{[str(exc) for exc in items]}"
""",
    "a-comprehension-target-shadows-a-replacement-field-outside-a-field": """
def report(items):
    try:
        work()
    except ValueError as exc:
        return [f"{exc}" for exc in items]
""",
    "a-comprehension-later-iterable-sees-an-earlier-target": """
def report(items):
    try:
        work()
    except ValueError as exc:
        return f"{[1 for exc in items for other in [str(exc)]]}"
""",
    "a-comprehension-condition-sees-its-own-target": """
def report(items):
    try:
        work()
    except ValueError as exc:
        return f"{[1 for exc in items if str(exc)]}"
""",
    "a-nested-function-outside-any-handler": """
def report():
    def inner(text=f"{3}"):
        return f"{text}"
    return inner
""",
}


@pytest.mark.parametrize("source", list(_ALLOWED.values()), ids=list(_ALLOWED))
def test_the_guard_passes_it(source: str) -> None:
    assert find_violations(source) == []
