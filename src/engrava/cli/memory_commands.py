"""One-shot memory verbs: ``remember``, ``recall``, ``link``.

Every other built-in (``info``, ``verify``, ``query``, ``snapshot``,
``restore``, ``gc``, ``migrate``, ``export``) inspects or maintains a
database that something else already wrote to. Nothing lets a shell store or
search a thought in one call — every non-Python integration has had to shell
into ``python -c ...`` to reach ``create_thought`` / ``recall`` /
``create_edge`` directly. These three commands close that gap.

They are deliberately thin wrappers over the public library surface:

* ``remember`` builds a :class:`~engrava.domain.models.thought.ThoughtRecord`
  explicitly and calls ``create_thought()``, with its own source label and
  the library ``remember()`` helper's defaults for ``--type`` and
  ``--priority`` (``OBSERVATION`` / ``P2``).
* ``recall`` calls the library ``recall()`` directly and prints its ranked
  results.
* ``link`` builds an :class:`~engrava.domain.models.edge.EdgeRecord` and
  calls ``create_edge()`` — there is no public ``link()`` to call instead.

All three resolve their database through
:func:`engrava.cli.store_resolution.resolve_store_target`, the shared
precedence used across the memory verbs (see that module's docstring), so a
``--config`` file's embedding/search/journal configuration is honoured the
same way a direct library ``recall()`` call would honour it — unlike a bare
``aiosqlite`` connection, which has no embedding provider at all.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, NoReturn

import click

from engrava import (
    CorruptRecordError,
    EdgeRecord,
    EdgeType,
    FieldOp,
    FieldPredicate,
    InvalidFilterPathError,
    KnowledgeSource,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    ReferentialIntegrityError,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.exception_reporting import (
    _describe_exception,
    _describe_for_log,
    _exception_text,
    _frame_only_stack,
    _terminal_exception_text,
)
from engrava.cli.main import (
    _apply_destructive_schema_gate_for_version,
    _apply_read_schema_gate_for_version,
    _close_quietly,
    _opened_db,
    _read_schema_version,
    _run,
    cli,
)
from engrava.cli.store_resolution import ResolvedStore, resolve_store_target
from engrava.config_validation import ConfigError
from engrava.infrastructure.sqlite.aiosqlite_connect import connect, read_only_uri
from engrava.infrastructure.sqlite.core._search_notices import NoticeId, collecting_notices
from engrava.infrastructure.sqlite.engrava_core import (
    _CLOSE_TIMEOUT_SECONDS,
    _WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
    CORE_SCHEMA_HEAD_VERSION,
    _validate_metadata,
    _validate_thought_scope,
)
from engrava.infrastructure.sqlite.extension_migrations import (
    ExtensionMigrationRunner,
    read_transaction,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence
    from pathlib import Path

    import aiosqlite

    from engrava.cli.config import EngravaCLIConfig
    from engrava.domain.manifest import ExtensionManifest
    from engrava.domain.models.thought import MetadataValue

logger = logging.getLogger(__name__)

# Plain version strings, not URLs — the CLI has no schema registry to
# publish a URL against, and a bare identifier is enough for a caller to
# branch on across a release.
_REMEMBER_SCHEMA = "engrava.cli.remember.v1"
_RECALL_SCHEMA = "engrava.cli.recall.v1"
_LINK_SCHEMA = "engrava.cli.link.v1"
_ERROR_SCHEMA = "engrava.cli.error.v1"

# The one kind (and exit code) an unclassified exception maps to.
# See ``_error_boundary`` for why this is deliberately not one of the
# specific kinds (``invalid_config``, ``database_not_found``, ...) or their
# exit codes (2/3/4).
_UNEXPECTED_ERROR_KIND = "unexpected_error"
_UNEXPECTED_ERROR_EXIT_CODE = 1

# The kind of a failure to read a stored record whose payload cannot be decoded.
_CORRUPT_RECORD_KIND = "corrupt_record"

# Shared, single-source fallback text for the two known-error adapters below
# (an exact `ConfigError` / `ReferentialIntegrityError` whose fields fail
# validation, and every subclass of either). One named constant per message,
# used by both the "malformed field" and the "subclass" branch, so the two
# call sites cannot drift apart.
# Says the detail is *omitted*, not that a read was attempted and failed --
# the subclass branch makes no read attempt at all, so "omitted" is the
# claim that stays true in both cases.
_CONFIG_ERROR_DETAILS_OMITTED_MESSAGE = (
    "The configuration file is invalid. Its details are omitted rather than shown here."
)
_MISSING_THOUGHT_ENDPOINT_OMITTED_MESSAGE = (
    "link: FROM or TO does not reference an existing thought. Which one is "
    "omitted rather than shown here."
)

#: What ``recall`` prints on stderr for each notice its search raised (ASCII, one line each).
_RECALL_NOTES: dict[NoticeId, str] = {
    NoticeId.PROVIDER_MISSING: (
        "Note: recall did not use vector search because no embedding provider is configured. "
        "To search by meaning, see https://docs.engrava.ai/guides/embeddings/"
    ),
    NoticeId.NO_EMBEDDINGS: (
        "Note: vector search returned no matches and the store has no embedding rows. "
        "Embeddings are stored automatically with a provider and embeddings.auto_embed: true, "
        "by backfill_embeddings() with a provider, or by store_embedding() with your own "
        "vectors: https://docs.engrava.ai/guides/embeddings/"
    ),
}

_VALID_THOUGHT_TYPES = tuple(t.value for t in ThoughtType)
_VALID_PRIORITIES = tuple(p.value for p in Priority)
_VALID_EDGE_TYPES = tuple(t.value for t in EdgeType)


class _CliError(Exception):
    """A memory-verb failure already classified by kind, message and exit code.

    Raised by :func:`_fail` instead of writing output and exiting on the
    spot. The actual write is deferred to :func:`_error_boundary`, which
    performs it -- see that function's docstring for why the
    write has to happen there, after every ``async with`` block still open
    at the point of failure has finished unwinding, rather than here,
    before it.
    """

    def __init__(self, *, as_json: bool, kind: str, message: str, code: int) -> None:
        super().__init__(message)
        self.as_json = as_json
        self.kind = kind
        self.message = message
        self.code = code


def _emit_and_exit(*, as_json: bool, kind: str, message: str, code: int) -> NoReturn:
    r"""Write the one, terminal line of output for a command's failure, and exit.

    This writes the failure output of a memory verb that reaches
    :func:`_error_boundary`; :func:`_fail` does not write, so that nothing
    else in the command can write after it (see :func:`_error_boundary`, the
    only caller). A schema refusal is written earlier, by the schema gate,
    and never reaches here. ``message`` is always
    an *exact* ``str`` instance by the time it reaches here: ``_fail``'s
    callers pass literal text or the shared fixed-fallback constants, the
    boundary's own generic branch builds its fallback through
    :func:`_describe_exception` (which normalizes both halves with
    :func:`~engrava.config_validation.own_str` before returning), and the two
    known-error adapters in
    :func:`_resolve_for_command` / ``link`` check ``type(...) is str``
    on a field before ever using it, falling back to a fixed literal
    otherwise -- so nothing here can be a ``str`` *subclass* whose own
    ``__format__`` might misbehave downstream, even though ``json.dumps``
    would have accepted one either way.

    ``ensure_ascii=True``: a message can embed an arbitrary caller-supplied
    value (a ``--db`` path, a ``--meta`` token, ...), and with
    ``ensure_ascii=False`` a value containing U+0085/U+2028/U+2029 --
    Unicode line separators that are not JSON control characters and so
    survive literally -- would come through as a literal line break inside
    the JSON object. That breaks the documented reading recipe as soon as a
    consumer's split treats those the same as ``\\n`` (``str.splitlines()``
    does; splitting strictly on ``\\n`` does not -- see ``docs/cli.md``).
    Escaping non-ASCII here removes the hazard from the one line this CLI
    controls end to end, at the cost of a stored thought's own non-ASCII
    *content* never appearing in an error message in the first place (it
    doesn't -- these messages only ever carry option values and exception
    text, never thought content).

    Args:
        as_json: Whether the invoking command was given ``--json``.
        kind: Short machine-readable error identifier, carried in the JSON
            object's ``error`` field.
        message: Human-readable message. Contains the offending value when
            available, and for an enum-validation failure, every valid member.
        code: Process exit code (``2`` usage/validation, ``3`` absent
            database on a read, ``4`` a missing referenced thought, ``1`` an
            unanticipated failure).

    """
    if as_json:
        payload = {"schema": _ERROR_SCHEMA, "error": kind, "message": message}
        click.echo(json.dumps(payload, ensure_ascii=True), err=True)
    else:
        click.echo(message, err=True)
    sys.exit(code)


def _fail(*, as_json: bool, kind: str, message: str, code: int) -> NoReturn:
    """Classify a command failure. The actual exit happens later, at :func:`_error_boundary`.

    Args:
        as_json: Whether the invoking command was given ``--json``.
        kind: Short machine-readable error identifier (e.g.
            ``"malformed_meta"``), carried in the JSON object's ``error`` field.
        message: Human-readable message. Contains the offending value when
            available, and for an enum-validation failure, every valid member.
        code: Process exit code (``2`` usage/validation, ``3`` absent database
            on a read, ``4`` a missing referenced thought, ``1`` an
            unanticipated failure :func:`_error_boundary` converted).

    Raises:
        _CliError: Always -- carrying ``as_json``/``kind``/``message``/``code``
            for :func:`_error_boundary` to act on once this propagates there.

    """
    raise _CliError(as_json=as_json, kind=kind, message=message, code=code)


def _refuse_equal_link_endpoints(from_id: str, to_id: str, *, as_json: bool) -> None:
    """Classify a ``link`` whose two ids are the same thought as a usage error.

    Args:
        from_id: The ``FROM`` argument.
        to_id: The ``TO`` argument.
        as_json: Whether the invoking command was given ``--json``.

    Raises:
        _CliError: Kind ``invalid_endpoints``, exit code ``2``, when the ids are
            equal -- via :func:`_fail`, for :func:`_error_boundary` to act on.

    """
    if from_id == to_id:
        _fail(
            as_json=as_json,
            kind="invalid_endpoints",
            message=(
                f"link: FROM ({from_id!r}) and TO ({to_id!r}) must be different "
                "thoughts; an edge cannot connect a thought to itself."
            ),
            code=2,
        )


def _refuse_invalid_metadata(metadata: dict[str, str], *, command: str, as_json: bool) -> None:
    """Classify ``--meta`` metadata the store would refuse as a usage error.

    Runs the store's own metadata checks (the shape and size rules, then the
    scope grammar of ``scope``) on the parsed ``--meta`` pairs *before* the
    database is resolved or opened, so a refusal writes nothing and creates no
    database file. Without it the store's ``ValueError`` reaches
    :func:`_error_boundary` and is reported as ``unexpected_error``.

    Args:
        metadata: The parsed ``--meta`` pairs.
        command: The command name, named in the message.
        as_json: Whether the invoking command was given ``--json``.

    Raises:
        _CliError: Kind ``invalid_metadata``, exit code ``2``, when the store
            would refuse the metadata -- via :func:`_fail`, for
            :func:`_error_boundary` to act on. The message names the offending
            part (``scope``).

    """
    candidate: dict[str, MetadataValue] = {**metadata}
    try:
        _validate_metadata(candidate)
    except ValueError as exc:
        _fail(
            as_json=as_json,
            kind="invalid_metadata",
            message=f"{command}: --meta is invalid: {_exception_text(exc)}",
            code=2,
        )
    try:
        _validate_thought_scope(candidate)
    except ValueError as exc:
        _fail(
            as_json=as_json,
            kind="invalid_metadata",
            message=f"{command}: --meta scope is invalid: {_exception_text(exc)}",
            code=2,
        )


class _ResolvedDatabasePath:
    """Single-slot mutable box for the database path a command body resolves.

    :func:`_error_boundary`'s generic branch needs to name the resolved
    store's path when an unclassified exception (a corrupt ``--db`` file, an
    uninitialised database, ...) reaches it, but that path is only known once
    :func:`_resolve_for_command` returns -- itself running *inside* the
    ``with`` block, since a malformed ``--config`` is one of the failures the
    boundary exists to convert with its own specific kind, never the generic
    one. A command body sets ``.path`` immediately after resolution succeeds;
    a failure raised before that point leaves it at the default ``None``, and
    the generic branch falls back to a path-free message rather than naming a
    database nothing has resolved yet. This happens, not just
    hypothetically: :func:`_resolve_for_command` only gives ``--config``
    itself the specific ``invalid_config`` treatment for an exact
    :class:`~engrava.config_validation.ConfigError`; a directory or
    non-UTF-8 ``--config`` path raises ``IsADirectoryError`` /
    ``UnicodeDecodeError`` instead, before resolution ever returns, and
    ``remember`` reports it exactly this way -- ``"remember: unexpected
    IsADirectoryError: [Errno 21] Is a directory: '...'"``, with no database
    path in the message.

    Deliberately not a ``dataclass``: ``tests/test_config_validation_parity.py``
    discovers every dataclass under ``engrava`` by walking the package and
    requires each one to be classified as configuration or not. This is
    neither -- it is per-invocation mutable state with a single field that
    changes after construction, not a settings object -- so a plain class
    with ``__slots__`` avoids tripping a gate built for an entirely different
    question.
    """

    __slots__ = ("path",)

    def __init__(self) -> None:
        self.path: Path | None = None


def _exit_on_corrupt_record(
    exc: CorruptRecordError, *, command: str, database: _ResolvedDatabasePath, as_json: bool
) -> NoReturn:
    """Report a stored record a command could not read under its own error kind, and exit.

    The message is the error's fixed text (kind, id, columns): never a description
    built from the exception, never the stored text. An error whose own text raises is
    reported with a fixed placeholder
    (:func:`~engrava.cli.exception_reporting._terminal_exception_text`): nothing is left
    above this function to catch it.

    Args:
        exc: The error.
        command: The command's name.
        database: The box that holds the database path once the command resolved it.
        as_json: Whether the command was asked for a JSON error envelope.

    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("%r hit a corrupt record; stack:\n%s", command, _frame_only_stack(exc))
    text = _terminal_exception_text(exc)
    _emit_and_exit(
        as_json=as_json,
        kind=_CORRUPT_RECORD_KIND,
        message=(
            f"{command}: {database.path}: {text}"
            if database.path is not None
            else f"{command}: {text}"
        ),
        code=_UNEXPECTED_ERROR_EXIT_CODE,
    )


@contextmanager
def _error_boundary(*, as_json: bool, command: str) -> Iterator[_ResolvedDatabasePath]:
    """Guard a memory-verb body -- the one seam it passes through on the way out.

    Wraps a command's *entire* body — synchronous validation, store
    resolution, and the ``_run(coro)`` call together — so that any
    ``Exception`` escaping any of it becomes the documented
    ``engrava.cli.error.v1`` object (or its plain-text equivalent under
    non-``--json``), never an interpreter traceback, regardless of which
    library underneath raised it or what it raised.

    This replaces enumerating exception types one ``except`` clause at a
    time: that enumeration keeps missing types — a malformed ``--filter``
    path, a directory or corrupt file given as ``--db``, an unreadable or
    non-UTF-8 ``--config``, an uninitialised database — because "everything
    a library this CLI touches might raise" is not a set these functions can
    enumerate correctly, and ``mypy`` gives no help either: nothing in
    ``resolve_hooks()`` or ``aiosqlite.connect()``'s signature says what they
    raise.

    **This is also the only place that writes the output of a failure that
    reaches it, and it does so only after everything it wraps has finished
    unwinding.** :func:`_fail` (and a directly raised
    :class:`ReferentialIntegrityError` conversion) does not write or exit
    itself: it only raises :class:`_CliError` -- an ordinary ``Exception``
    -- which propagates through every enclosing ``async with``/``finally``
    exactly like any other exception would, so those blocks' own cleanup (and
    cleanup's own failure, logged rather than raised -- see
    ``_opened_full_store``) always completes *before* either ``except``
    clause below runs. The write-and-exit in :func:`_emit_and_exit` therefore
    runs after that cleanup, by construction rather than by checking the
    order. A schema refusal does not reach it: the
    schema gate prints that refusal and exits before the store is opened, so
    nothing is left to unwind.

    **A kind this module already classifies specifically never reaches the
    generic branch below -- not even for a subclass.** An *exact*
    ``ConfigError`` instance in :func:`_resolve_for_command`, an *exact*
    ``ReferentialIntegrityError`` instance in ``link``'s body, and every
    validation check that calls :func:`_fail` directly (``empty_text``,
    ``malformed_meta``, ``invalid_metadata``, ``invalid_top_k``, ...) all raise ``_CliError``
    with their own specific kind and exit code already decided; the
    ``except _CliError`` clause below emits exactly that, unchanged. Both
    ``ConfigError`` and ``ReferentialIntegrityError`` are public library
    classes, so a third-party *subclass* is realistic, and reading a
    subclass-overridable attribute or calling an overridden ``__str__``
    unprotected -- which the specific formatting for each would otherwise
    do -- is not safe. Each call site checks ``type(exc) is ...``: a
    *subclass* keeps the same documented kind and exit code -- the class
    hierarchy is trustworthy even when its attributes are not -- but its
    message is a fixed literal instead, with nothing read off it at all:
    even the hardened, generic :func:`_describe_exception` is not safe
    enough for this case, since it still includes ``str(exc)``, which the
    subclass fully controls, and a subclass built to return a
    believable-looking fabricated diagnosis would have that fabrication
    reported as if this CLI had produced it. An *exact* instance is not
    thereby safe to format directly either -- its own fields can still hold
    a hostile or unexpected value, for both classes -- so each field is
    read once and validated (an exact ``str`` type, and, for
    ``ReferentialIntegrityError``, a real column name whose value matches
    this invocation's own endpoint) before it is used anywhere; a field
    that fails validation falls back to the same fixed literal the subclass
    branch uses, with the documented kind and exit code unchanged either
    way. Only an exception that neither of those two classes (exact or
    subclass), nor any other narrower catch, recognised ever reaches the
    generic branch below, and only that one gets the generic kind.
    ``SystemExit`` itself passes through this boundary untouched: it does
    not subclass ``Exception``, so a ``sys.exit()`` a click internal or a
    genuinely intentional early exit raises is never caught here.

    **Why a generic kind and exit code, not one of the specific ones.**
    Reusing ``database_not_found`` (exit ``3``) or ``invalid_config`` (exit
    ``2``) for something this boundary did not specifically recognise would
    tell a scripted consumer something false — those exit codes already carry
    a narrower, documented meaning ("the resolved database does not exist",
    "the config file does not parse"), and code that branches on them (say,
    retrying ``3`` after creating the missing database) would retry into a
    failure retrying cannot fix. ``exit 1`` and ``kind: "unexpected_error"``
    make "this was not one of the documented failure shapes" observable
    rather than silently indistinguishable from one that was. ``1`` also
    matches this CLI's own existing convention for an undifferentiated
    failure (``info`` / ``verify`` / ``query`` already exit ``1`` on their own
    unclassified refusals), rather than colliding with ``2`` / ``3`` / ``4``,
    which these three verbs already define narrowly.

    **What the message contains.** ``f"{command}: unexpected
    {_describe_exception(exc)}"`` — the exception's own type name and text,
    never a traceback. :func:`_describe_exception` guards both halves of
    that description independently: an exception whose own ``__str__``
    raises, and one whose *type's metaclass* raises on a plain ``__name__``
    read. That guarding converts an ordinary exception only, though: a
    ``KeyboardInterrupt`` or ``SystemExit`` raised while obtaining either
    half propagates instead, so building this very message can itself end
    in an abort rather than the error object described here. For exactly
    the cases this boundary exists to catch,
    that text is already the actionable part:
    ``sqlite3.DatabaseError: file is not a database``, ``IsADirectoryError:
    [Errno 21] Is a directory: '...'``, and
    ``UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0:
    invalid start byte`` each already name the offending path or byte,
    courtesy of the standard library's own exception messages — this
    boundary does not need to know the specific shape to say something
    useful about it.

    **The underlying exception is not discarded, just not shown by
    default, and not fully.** :func:`_describe_exception`'s type-name-and-text
    summary plus the caught exception's own stack -- filename, line number
    and function name per frame, built by :func:`_frame_only_stack` (see its
    docstring for why that reads the traceback through the built-in
    descriptor rather than the plain, interceptable ``exc.__traceback__``
    attribute) -- are logged at ``DEBUG`` through this module's
    logger, which is invisible unless the invocation carried ``--verbose``
    — ``_configure_verbose_logging`` in ``main.py`` attaches a ``DEBUG``
    handler to the ``engrava`` logger hierarchy for exactly the lifetime of
    one invocation. A developer chasing a real defect reruns with
    ``--verbose`` and gets that stack; a script parsing ``--json`` output
    never sees one by default. This deliberately trades diagnostic detail
    for safety: it is not a full exception-chain rendering. It never calls
    the exception's own formatter a second time, and it never visits a
    ``__cause__``, ``__context__``, attached notes, or exception-group
    children. Reading frame metadata touches no exception-controlled code at
    all: nothing here calls ``__str__``, ``__format__``, or any other
    overridable method, and no local variable or source line is inspected.
    This debug call is wrapped in its own
    ``logger.isEnabledFor(logging.DEBUG)`` check; the stack and the
    formatted message are built inside that check.

    **This does not make a programming error in this CLI's own code harder
    to find.** Catching ``Exception`` this broadly risks turning a genuine
    bug here into "just another unexpected_error" that stops getting looked
    at. Two things keep that from happening: the exit code is always
    non-zero and distinct from every success path, so a test or a script
    still fails loudly even without reading the message; and the traceback
    is one flag away rather than requiring a code change to surface — a
    developer is never worse off than "reproduce with the same input, add
    ``--verbose``". What this boundary deliberately does *not* do is
    re-raise or print a traceback by default.

    **What is not, and cannot be, guaranteed.** A ``MemoryError`` raised
    while memory is genuinely exhausted is still caught and still routed
    through this same path, but converting it reliably is not promised:
    the debug-log gate above avoids the *avoidable* allocation, yet
    ``_emit_and_exit`` still has to build and print a message, and under
    real exhaustion even that can fail. This boundary narrows the failure
    surface as far as ordinary code can; it does not repeal the fact that
    nothing in a CPython process is exception-safe against running out of
    memory at an arbitrary point.

    Args:
        as_json: Whether the invoking command was given ``--json``.
        command: The command name (``"remember"`` / ``"recall"`` /
            ``"link"``), named in the fallback message.

    Yields:
        A :class:`_ResolvedDatabasePath` box, empty until the command body
        sets its ``.path`` right after :func:`_resolve_for_command` returns.
        The generic branch below reads it back to name the database an
        unclassified failure (a corrupt ``--db`` file, an uninitialised
        database, ...) happened against, the same way the command's own
        "Database not found" / "Created database" messages already do.

    """
    database = _ResolvedDatabasePath()
    try:
        yield database
    except _CliError as exc:
        _emit_and_exit(as_json=exc.as_json, kind=exc.kind, message=exc.message, code=exc.code)
    except CorruptRecordError as exc:
        _exit_on_corrupt_record(exc, command=command, database=database, as_json=as_json)
    except Exception as exc:  # noqa: BLE001 -- deliberate: the CLI's one catch-all boundary
        # A plain `type(exc).__name__` argument here (as opposed to `exc`
        # itself, passed positionally so its formatting is deferred to
        # `getMessage()` and so only happens under `--verbose`) would be
        # evaluated eagerly at this call site regardless of whether DEBUG
        # logging is enabled -- `Logger.debug`'s own `isEnabledFor` check
        # runs *after* Python has already evaluated every argument passed to
        # it. Computing the description once, through `_describe_exception`,
        # keeps that read behind the same guard the message below uses,
        # rather than reading `exc` a second time, unprotected, through the
        # logging arguments themselves.
        try:
            description = _describe_exception(exc)
        except CorruptRecordError as corrupt:
            # The exception's own text read a damaged record: that record is what failed.
            _exit_on_corrupt_record(corrupt, command=command, database=database, as_json=as_json)
        if logger.isEnabledFor(logging.DEBUG):
            # Deliberately not `logger.debug(..., exc_info=True)`: that makes
            # Python's own traceback formatter render `exc` a second time to
            # build the traceback text, outside `_describe_exception`'s
            # guards entirely -- and that formatter wraps its own rendering
            # in a bare `except`, which swallows a `KeyboardInterrupt` raised
            # during that second render. `_frame_only_stack` instead
            # reads only frame metadata -- filename, line number, function
            # name -- for each frame, through the built-in traceback
            # descriptor rather than a plain, interceptable attribute read
            # (see that function's docstring): it never calls `exc`'s own
            # `__str__` or any other overridable method, and it never visits
            # a `__cause__`, `__context__`, attached notes, or
            # exception-group children, so nothing here can re-invoke
            # attacker-controlled formatting. That is a deliberate trade:
            # this stack carries less detail than a full exception-chain
            # traceback would -- no chained-exception text, no source lines,
            # no locals -- in exchange for never executing exception
            # formatting a second time. `_opened_full_store`'s own
            # cleanup-failure warning shares this helper rather than a
            # second copy.
            logger.debug(
                "Unexpected %s in %r; caught exception's stack (file:line in "
                "function, not a full exception-chain rendering):\n%s",
                description,
                command,
                _frame_only_stack(exc),
            )
        message = (
            f"{command}: {database.path}: unexpected {description}"
            if database.path is not None
            else f"{command}: unexpected {description}"
        )
        _emit_and_exit(
            as_json=as_json,
            kind=_UNEXPECTED_ERROR_KIND,
            message=message,
            code=_UNEXPECTED_ERROR_EXIT_CODE,
        )


def _parse_kv_pairs(pairs: tuple[str, ...], *, option_name: str, as_json: bool) -> dict[str, str]:
    """Parse repeated ``key=value`` options into a flat string-valued dict.

    Args:
        pairs: Raw ``key=value`` strings as given on the command line.
        option_name: The option's own name (e.g. ``"--meta"``), named in a
            failure message so the user knows which flag was malformed.
        as_json: Forwarded to :func:`_fail` for the error-object shape.

    Returns:
        The parsed mapping, later keys overriding earlier ones on a repeated
        key exactly like a shell environment assignment would.

    """
    result: dict[str, str] = {}
    for raw in pairs:
        if "=" not in raw:
            _fail(
                as_json=as_json,
                kind=f"malformed_{option_name.lstrip('-')}",
                message=f"Malformed {option_name} {raw!r}: expected key=value.",
                code=2,
            )
        key, _, value = raw.partition("=")
        key = key.strip()
        if not key:
            _fail(
                as_json=as_json,
                kind=f"malformed_{option_name.lstrip('-')}",
                message=f"Malformed {option_name} {raw!r}: key must not be empty.",
                code=2,
            )
        result[key] = value
    return result


@asynccontextmanager
async def _read_only_connection(db_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    """Open *db_path* read-only on its own short-lived connection.

    ``mode=ro`` does not create the database file or change it, so this can
    look at a database the caller has not yet decided to touch. On a
    WAL-mode database SQLite may create ``-wal`` and ``-shm`` files beside
    it. It also leaves the journal mode alone: the bare tier's
    ``_opened_db`` switches
    every file it opens to WAL, which rewrites the file header, and that is
    not a change to make to a database a command is about to refuse.

    Closes on every exit. A close failure is only reported when the block
    succeeded; if the block already raised, that error is the one to see.
    """
    conn = await connect(read_only_uri(db_path), uri=True)
    try:
        yield conn
    except BaseException:
        await _close_quietly(conn)
        raise
    else:
        await conn.close()


async def _gate_stored_schema(
    resolved: ResolvedStore,
    *,
    command: str,
    refuse_behind: bool,
    tolerate_uninitialised: bool,
) -> None:
    """Apply the CLI schema-version gate to an existing database, before it is opened.

    The stamped ``user_version`` is read on a separate read-only connection
    (:func:`_read_only_connection`), so a refused database file is left
    exactly as it was found: it is not migrated and its journal mode is not
    switched.

    Args:
        resolved: The target chosen by :func:`resolve_store_target`. The
            file at ``resolved.db_path`` must exist.
        command: The command name, named in the message.
        refuse_behind: ``True`` refuses a schema below head, naming
            ``engrava migrate``; ``False`` warns on stderr and lets the
            command run against the schema as stored. A schema above head is
            refused either way.
        tolerate_uninitialised: ``True`` lets a file through that is stamped
            ``0`` and holds no schema object at all -- a zero-byte or freshly
            touched file has nothing to migrate, and the command that is
            allowed to create a database initialises it as it would a new one.

    """
    async with _read_only_connection(resolved.db_path) as conn:
        version = await _read_schema_version(conn)
        cursor = await conn.execute("SELECT COUNT(*) FROM sqlite_master")
        row = await cursor.fetchone()
        holds_schema_objects = bool(row and row[0])
    if tolerate_uninitialised and version == 0 and not holds_schema_objects:
        return
    if refuse_behind:
        _apply_destructive_schema_gate_for_version(version, command=command)
    else:
        _apply_read_schema_gate_for_version(version, command=command)


def _ascii_line_text(text: str) -> str:
    r"""Return *text* with every character outside printable ASCII escaped, as ``ascii()`` does.

    Characters from space to ``~`` are kept as they are; every other one (a
    newline as ``\n``, ``\xe9``, ``\u2028`` and so on) is written the way
    :func:`ascii` writes it, without the quotes, so the result is one ASCII line.
    """
    return "".join(c if " " <= c <= "~" else ascii(c)[1:-1] for c in text)


def _pending_extension_migrations_refusal(
    db_path: Path, config_path: Path | None, names: Sequence[str], *, command: str
) -> str:
    """Build the one-line refusal for a configured read of a database with pending migrations.

    Args:
        db_path: The database file.
        config_path: The configuration file the store was resolved from.
        names: The pending migration file names, in any order; printed sorted.
        command: The command name, named in the message.

    Returns:
        One ASCII line; the paths and names are escaped by :func:`_ascii_line_text`.

    """
    listed = ", ".join(_ascii_line_text(name) for name in sorted(names))
    return (
        f"Database {_ascii_line_text(str(db_path))} has pending extension migrations "
        f"({listed}); '{command}' does not apply them. Apply them with ensure_schema() on a "
        "store opened with these manifests (from_config() does it), or run a write command "
        f"such as 'engrava --config {_ascii_line_text(str(config_path))} remember TEXT' first, "
        f"then run '{command}' again."
    )


async def _refuse_stale_configured_database(
    db: aiosqlite.Connection,
    *,
    manifests: Sequence[ExtensionManifest],
    resolved: ResolvedStore,
    command: str,
) -> None:
    """Decide, on the connection a configured read will use, whether it may go on.

    Runs inside one deferred read transaction that starts before the stamped
    ``user_version`` is read and ends only after the extension status check, so
    both checks read one database state. Writes nothing. The transaction is
    held by :func:`read_transaction`, which ends it before this call returns or
    raises, cancellation included, and before a refusal is issued.

    Refuses a schema above or below head exactly as :func:`_gate_stored_schema`
    does, then a database on which any manifest has migrations still to apply.

    Args:
        db: The open connection the store is built on.
        manifests: The manifests the store is wired with, resolved once.
        resolved: The ``--config`` target.
        command: The command name, named in the refusals.

    Raises:
        SystemExit: Exit code ``1``, after one line on stderr, for a refusal.
        ExtensionMigrationError: Whatever the migration runner raises for the same
            bookkeeping; the caller reports it as an unexpected error.

    """
    pending: tuple[str, ...] = ()
    async with read_transaction(db):
        version = await _read_schema_version(db)
        if version == CORE_SCHEMA_HEAD_VERSION:
            status = await ExtensionMigrationRunner().status(db, manifests)
            pending = status.pending
    _apply_destructive_schema_gate_for_version(version, command=command)
    if pending:
        click.echo(
            _pending_extension_migrations_refusal(
                resolved.db_path, resolved.config_path, pending, command=command
            ),
            err=True,
        )
        sys.exit(1)


async def _open_configured_store_for_read(
    resolved: ResolvedStore, *, command: str
) -> SqliteEngravaCore:
    """Build the store a configured read uses, without migrating anything.

    The configuration is the one already parsed into *resolved* and the database
    is its path, never the file again; the manifests are resolved once, here, and
    the store is wired with those same objects. The database is opened read-write
    but never created, and the schema and extension checks run on that very
    connection before anything that can write (see
    :func:`_refuse_stale_configured_database`).

    Args:
        resolved: The ``--config`` target, with an absolute database path.
        command: The command name, named in a refusal.

    Returns:
        The open store.

    """
    config = resolved.config
    assert config is not None  # noqa: S101 -- tier invariant, not user input
    manifests = SqliteEngravaCore._resolve_manifests(config)  # noqa: SLF001 -- one resolution

    async def _preflight(db: aiosqlite.Connection) -> None:
        await _refuse_stale_configured_database(
            db, manifests=manifests, resolved=resolved, command=command
        )

    return await SqliteEngravaCore._build_configured_store(  # noqa: SLF001 -- shared builder
        config,
        resolved.db_path,
        migrate=False,
        embeddings=config.embeddings,
        embedding_provider=None,
        cycle_provider=None,
        write_lock_acquire_timeout_seconds=_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
        close_timeout_seconds=_CLOSE_TIMEOUT_SECONDS,
        manifests=manifests,
        must_exist=True,
        preflight=_preflight,
    )


@asynccontextmanager
async def _opened_full_store(
    resolved: ResolvedStore,
    cfg: EngravaCLIConfig,
    *,
    create: bool,
    command: str,
) -> AsyncIterator[SqliteEngravaCore]:
    """Open the resolved target as a fully configured store.

    Dispatches on ``resolved.source``: a ``config`` target is built via
    :meth:`SqliteEngravaCore.from_config` when the caller may write
    (embeddings, search weights, and journal settings all apply) and from the
    already-parsed configuration, without migrating, when it may not
    (:func:`_open_configured_store_for_read`); ``db_flag`` and ``default`` both open bare,
    through the same ``_opened_db`` helper ``info`` / ``verify`` / ``query`` /
    ``gc`` already use, since ``resolved.db_path`` is ``cfg.db_path`` by
    construction on those two tiers.

    Directories are created here, not by the caller, and only when
    ``create=True`` — a read command (``recall``) must not leave a new empty
    directory behind on a path it is about to refuse.

    A database that already exists is checked against this build's schema
    version before the file is opened, and a schema above head is refused
    outright. A schema below head is refused too, naming ``engrava migrate``,
    when the caller may write (``create=True``: ``remember`` / ``link`` do not
    migrate a core schema they were not asked to) or when the target is a
    ``--config`` store (a configured read never migrates, so it cannot run
    against a schema that is not at head). A configured read also refuses a
    database on which an extension manifest has migrations still to apply,
    naming them; ``remember`` and ``link`` apply those as they open. Both
    checks run on the connection the store is built on, in one read
    transaction, before anything can write. A read on the bare tiers warns and runs
    against the schema as stored. A path that does not exist yet is not
    checked; with ``create=True`` it is created and brought to head. So is an
    existing file that holds no schema at all (zero bytes, or freshly
    touched).

    Args:
        resolved: The target chosen by :func:`resolve_store_target`.
        cfg: The CLI config, forwarded to ``_opened_db`` for the bare tiers.
        create: Whether this call may create the database (and its parent
            directory) if absent. The caller is responsible for the
            absent-database *read* refusal — this context manager never
            refuses an absent path, it only avoids creating on the caller's
            behalf.
        command: The command name, named in a schema-version refusal.

    Yields:
        An open, fully configured store. Closed on exit regardless of how the
        block completes.

    """
    # Decided before anything opens the file: the bare tier's ``_opened_db``
    # creates it, so a later ``exists()`` would always be true.
    configured_read = resolved.source == "config" and not create
    if configured_read:
        # Before any manifest factory runs: a factory may change the working
        # directory, and a relative database path would then name another file.
        resolved = replace(resolved, db_path=resolved.db_path.absolute())
    pre_existing = resolved.db_path.exists()
    if pre_existing:
        await _gate_stored_schema(
            resolved,
            command=command,
            refuse_behind=create or resolved.source == "config",
            tolerate_uninitialised=create,
        )

    if create:
        resolved.db_path.parent.mkdir(parents=True, exist_ok=True)

    if resolved.source == "config":
        assert resolved.config_path is not None  # noqa: S101 -- tier invariant, not user input
        if configured_read:
            store = await _open_configured_store_for_read(resolved, command=command)
        else:
            store = await SqliteEngravaCore.from_config(resolved.config_path)
        try:
            yield store
        except BaseException:
            # The body already raised (or was cancelled) -- including a
            # _CliError already carrying a decided kind/message/exit code
            # (see memory_commands._fail). That is what the caller needs to
            # see, so a close failure here is secondary: log and swallow it
            # rather than letting it replace the real error. An unconditional
            # `finally: await store.close()` cannot make that distinction --
            # a close exception raised inside a `finally` silently replaces
            # whatever was already propagating, which is exactly how a
            # deliberate exit 4 (`missing_thought`) would turn into an
            # undocumented second error object at exit 1. Same split
            # _opened_db makes for the bare tier above, and the same
            # convention `engrava.infrastructure.sqlite.engrava_core`'s own
            # `_close_quietly` uses for a bare connection -- not reused
            # directly here since that helper is typed for an
            # ``aiosqlite.Connection``, not a ``SqliteEngravaCore``, and
            # ``SqliteEngravaCore.close()`` already documents handling its
            # own cancellation-safety internally, so this does not need the
            # same explicit shield-and-redrain ceremony.
            #
            # Deliberately not `logger.warning(..., exc_info=True)`: that
            # renders more than this close exception. This
            # `except BaseException` block is already handling the original,
            # still-propagating exception, so Python sets it as this close
            # exception's own `__context__` -- and `exc_info=True` asks the
            # standard library's traceback formatter to walk that whole
            # chain: the close exception's own text, the original
            # exception's text a *second* time (`_error_boundary`'s
            # `_describe_exception` already reads it once, downstream, to
            # build the final message), and any `__cause__`/`__context__`
            # or exception-group children attached to *either* -- all
            # through their own overridable formatters. The warning below
            # logs a frame-only stack instead, which lists file names, line
            # numbers and function names but not the exception's message
            # text, so it also calls `_describe_exception` once, on the close
            # exception: a single, non-absorbing attempt, like the one it
            # makes for the original exception downstream, where a
            # `KeyboardInterrupt`/`SystemExit` raised while describing the
            # close exception escapes instead of being caught by a bare
            # `except` the way the standard library's own formatter catches
            # it. `_frame_only_stack` gives the "where" detail
            # `_error_boundary`'s own debug log uses, through that helper,
            # without touching the original exception, the group, or the
            # child.
            try:
                await store.close()
            except Exception as close_exc:  # noqa: BLE001 -- deliberately logged, not raised
                logger.warning(
                    "Error closing store during cleanup: %s; stack (file:line "
                    "in function, not a full exception-chain rendering):\n%s",
                    _describe_for_log(close_exc),
                    _frame_only_stack(close_exc),
                )
                # A real OS SIGINT delivered here -- after the warning above
                # was already logged -- would otherwise be absorbed instead
                # of aborting. `asyncio.run()`'s own SIGINT handler (see
                # `asyncio.runners.Runner`) does not raise anything into this
                # coroutine: on the first Ctrl-C it only calls the main
                # task's `cancel()`, which *requests* a `CancelledError` but
                # only actually throws one in at this coroutine's *next*
                # suspension point. Nothing above this line suspends --
                # `_describe_exception`, `_frame_only_stack`, and
                # `logger.warning` are all synchronous -- so a synchronous
                # function simply cannot observe a pending cancellation at
                # all; without an `await` here, the `raise` below would
                # re-raise the original error object and the request to
                # cancel would be silently dropped once this coroutine
                # finishes. This `await asyncio.sleep(0)` is a real
                # suspension point purely to give that pending cancellation
                # somewhere to be delivered -- it does not sleep in the timer
                # sense, it just returns control to the event loop for one
                # iteration, which is exactly when `Task.__step` checks for
                # and throws in a cancellation that was requested while this
                # coroutine was running synchronously.
                await asyncio.sleep(0)
            raise
        else:
            # The body succeeded. A close failure here is not secondary to
            # anything -- it is the only error there is, so it must
            # propagate normally rather than being logged and swallowed.
            await store.close()
    else:
        async with _opened_db(cfg) as conn:
            store = SqliteEngravaCore(conn)
            if create:
                # A bare connection never migrates on its own. remember /
                # link may create the database, and a freshly created file
                # has no `thought` table at all until this runs. An existing
                # file only gets here at head, or holding no schema at all
                # (see the gate above), so this initialises a new database
                # or does nothing.
                await store.ensure_schema()
            yield store


def _resolve_for_command(
    ctx: click.Context, *, as_json: bool
) -> tuple[EngravaCLIConfig, ResolvedStore]:
    """Resolve the database target for one memory-verb invocation.

    Reads ``db_explicit`` off ``ctx.obj``, set by the root ``cli()`` group,
    and delegates the precedence decision to :func:`resolve_store_target`.

    A ``--config`` file only ever reaches ``resolve_store_target`` when
    ``db_explicit`` is ``False`` (an explicit ``--db`` wins outright and never
    causes the file to be read at all — see that function's own docstring).
    When it is in play, though, a file the caller named explicitly is worth
    surfacing if it is missing or malformed, rather than silently falling
    through to the CLI's own default database: :func:`resolve_store_target`
    raises :class:`~engrava.config_validation.ConfigError` for exactly that
    case, and this is the one place that turns it into a clean, ``--json``-aware
    CLI failure instead of a traceback.

    **Only an exact ``ConfigError`` instance gets its ``message`` field read
    at all -- a subclass keeps the same kind and exit code regardless.**
    ``ConfigError`` is a public library class (see its own docstring), so a
    third-party subclass is realistic, not theoretical -- and a subclass can
    override anything this function would otherwise read off it before
    ``str(exc)`` is even called. Reading from a subclass whose accessor
    raises would silently downgrade it to ``unexpected_error`` (losing the
    specific diagnosis this branch exists to give and the exit code
    ``docs/cli.md`` promises categorically for it); reading from one whose
    accessor raises ``SystemExit`` would escape with no error object at
    all. The class hierarchy is trustworthy even when a subclass's own
    attributes are not: a ``ConfigError`` subclass genuinely *is* a
    configuration failure, so it keeps ``invalid_config`` / exit ``2``
    either way. Only *how the message is built* differs -- a subclass gets a
    fixed literal message instead, with nothing read off it at all. Even the
    hardened, generic :func:`_describe_exception` is not enough here: it still
    includes ``str(exc)``, which the subclass fully controls, and a subclass
    built to return a believable-looking fabricated diagnosis would have that
    fabrication reported as if this CLI had produced it. Trading the
    subclass's detail for a fixed, honest message closes that the way
    normalizing the read never could.

    **An exact instance is not automatically safe either -- its own fields
    can still be hostile.** ``type(exc) is ConfigError`` rules out an
    overridden ``__str__`` on the exception itself, but ``.message`` is
    still whatever value was assigned to it, and nothing stops that value
    from being something other than a plain ``str`` (an exact ``ConfigError``
    carrying a ``str`` subclass whose own formatting misbehaved is exactly
    this case). So this function reads ``.message`` once
    and checks ``type(message) is str`` *before* using it anywhere -- a
    type check never calls the value's own methods, unlike ``str(...)`` or
    an f-string interpolation. A message that passes is used directly and
    unchanged; one that does not falls back to the same fixed message the
    subclass branch uses, with nothing further read off it. Either way the
    kind stays ``invalid_config`` and the exit code stays ``2``.

    Args:
        ctx: The current Click context (a subcommand's, so ``ctx.obj`` is the
            group's shared object).
        as_json: Forwarded to :func:`_fail` for the error-object shape.

    Returns:
        The CLI config and the resolved store target.

    """
    cfg: EngravaCLIConfig = ctx.obj["config"]
    db_explicit: bool = ctx.obj.get("db_explicit", False)
    try:
        resolved = resolve_store_target(cfg, db_explicit=db_explicit)
    except ConfigError as exc:
        if type(exc) is ConfigError:
            # Read once, check the type before using it anywhere -- see the
            # docstring's "not automatically safe either" paragraph. A plain
            # type check never calls the value's own formatting methods.
            message = exc.message
            if type(message) is str:
                _fail(as_json=as_json, kind="invalid_config", message=message, code=2)
            _fail(
                as_json=as_json,
                kind="invalid_config",
                message=_CONFIG_ERROR_DETAILS_OMITTED_MESSAGE,
                code=2,
            )
        # A subclass may override __str__ (or anything else) to raise or
        # return something misleading, but the class hierarchy is still
        # trustworthy -- it genuinely is a configuration failure, so it
        # keeps the same kind and exit code. The message is a fixed literal
        # instead, with nothing read off the subclass at all -- not even
        # through the hardened describer -- because a believable-looking
        # fabricated detail would be worse than no detail.
        _fail(
            as_json=as_json,
            kind="invalid_config",
            message=_CONFIG_ERROR_DETAILS_OMITTED_MESSAGE,
            code=2,
        )
    return cfg, resolved


def _report_resolution(cfg: EngravaCLIConfig, resolved: ResolvedStore) -> None:
    """Echo the resolution decision to stderr when ``--verbose`` is set."""
    if cfg.verbose:
        click.echo(resolved.describe(), err=True)


# ------------------------------------------------------------------
# remember
# ------------------------------------------------------------------


@cli.command()
@click.argument("text")
@click.option(
    "--type",
    "thought_type",
    type=click.Choice(_VALID_THOUGHT_TYPES, case_sensitive=False),
    default=ThoughtType.OBSERVATION.value,
    help="Thought type.",
)
@click.option(
    "--priority",
    type=click.Choice(_VALID_PRIORITIES, case_sensitive=False),
    default=Priority.P2.value,
    help="Thought priority.",
)
@click.option(
    "--meta",
    "meta_pairs",
    multiple=True,
    metavar="KEY=VALUE",
    help="Metadata key=value pair (repeatable).",
)
@click.option(
    "--dedup",
    is_flag=True,
    help="Increment confirmation_count and return the existing thought on identical content.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit a JSON object instead of a bare id.")
@click.pass_context
def remember(
    ctx: click.Context,
    text: str,
    thought_type: str,
    priority: str,
    meta_pairs: tuple[str, ...],
    *,
    dedup: bool,
    as_json: bool,
) -> None:
    """Store TEXT as a thought and print its id.

    TEXT may be - to read the content from stdin instead of the command line.
    Without --type and --priority the thought is an OBSERVATION at priority
    P2, as the library's remember() stores it. --type and --priority accept
    any letter case.

    Creates the database if it does not exist yet, printing its path to
    stderr when it does. The core schema of an existing database is not
    migrated: one with an older schema is refused with a message naming
    "engrava migrate", and one with a schema newer than this build understands
    is refused as too new. Both exit 1 with a plain message on stderr, under
    --json too, and leave the file untouched. With --config, opening the
    configured store applies the pending migrations of the extensions that
    file lists.

    --meta values are stored as strings. A --meta that the store would refuse
    (a scope outside ^[a-z0-9][a-z0-9_.:-]{0,63}$, or metadata over the size
    cap) is a usage error: exit 2 with the error kind invalid_metadata,
    nothing written and no database created.

    \f
    Built over ``create_thought()`` with an explicitly constructed
    ``ThoughtRecord``.

    The whole body below runs under :func:`_error_boundary`: a validation
    failure this function checks for itself keeps its own specific ``error``
    kind and exit code, but any *other* exception — a corrupt database, an
    unreadable ``--config`` — becomes the documented error object with a
    generic kind instead of a traceback.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    with _error_boundary(as_json=as_json, command="remember") as boundary_database:
        if text == "-":
            text = sys.stdin.read()
        if not text.strip():
            _fail(
                as_json=as_json,
                kind="empty_text",
                message=f"remember: TEXT must not be empty, got {text!r}.",
                code=2,
            )

        metadata = _parse_kv_pairs(meta_pairs, option_name="--meta", as_json=as_json)
        _refuse_invalid_metadata(metadata, command="remember", as_json=as_json)
        cfg, resolved = _resolve_for_command(ctx, as_json=as_json)
        boundary_database.path = resolved.db_path

        async def _remember() -> None:
            pre_existing = resolved.db_path.exists()
            async with _opened_full_store(resolved, cfg, create=True, command="remember") as store:
                if not pre_existing:
                    click.echo(f"Created database: {resolved.db_path}", err=True)
                _report_resolution(cfg, resolved)

                thought = ThoughtRecord(
                    thought_id=str(uuid.uuid4()),
                    thought_type=ThoughtType(thought_type),
                    essence=text[:200],
                    content=text,
                    priority=Priority(priority),
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    source="engrava-cli-remember",
                    source_type=KnowledgeSource.EXPERIENCE,
                    metadata={**metadata},
                )
                created = await store.create_thought(thought, deduplicate=dedup)
                deduplicated = dedup and created.thought_id != thought.thought_id

                if as_json:
                    payload = {
                        "schema": _REMEMBER_SCHEMA,
                        "thought_id": created.thought_id,
                        "deduplicated": deduplicated,
                    }
                    click.echo(json.dumps(payload, ensure_ascii=False))
                else:
                    click.echo(created.thought_id)

        _run(_remember())


# ------------------------------------------------------------------
# recall
# ------------------------------------------------------------------


@cli.command()
@click.argument("query")
@click.option("--top-k", type=int, default=10, show_default=True, help="Maximum results to return.")
@click.option(
    "--filter",
    "filter_pairs",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Metadata equality filter, KEY=VALUE. Repeatable: different keys are "
        "AND-combined; a repeated key keeps its last value."
    ),
)
@click.option(
    "--json", "as_json", is_flag=True, help="Emit a JSON object instead of formatted rows."
)
@click.pass_context
def recall(
    ctx: click.Context,
    query: str,
    top_k: int,
    filter_pairs: tuple[str, ...],
    *,
    as_json: bool,
) -> None:
    """Search for thoughts relevant to QUERY and print ranked results.

    The search is the library's recall(), so a configured embedding
    provider, hybrid-search weights and journal settings apply exactly as
    they would to a direct library call. Without an embedding provider,
    recall skips vector search. When no provider is configured, a
    nonblank query with a positive vector weight (the default) prints a
    note on stderr that says so; printing the note leaves stdout
    unchanged. To hide the note on a database at the current schema, put
    the database under database.path and default_vector_weight: 0 under
    search in an engrava.yaml, and run engrava --config engrava.yaml
    recall ... without --db or ENGRAVA_DB. The query command is structural
    MindQL and does no ranking.

    Exits with code 3 naming the resolved path when the database does not
    exist, rather than silently reporting zero hits.

    The database's schema version is checked before it is opened. A schema
    newer than this build understands exits 1 with a plain message on stderr
    (and nothing on stdout, under --json too). A schema older than the
    current one is warned about on stderr and read as stored with --db and
    the default path; with --config it is refused, because recall never
    applies migrations. With --config, a database on which a configured
    extension has migrations still to apply is refused too: exit 1 with one
    line on stderr naming them and nothing on stdout (under --json too).
    Apply them with ensure_schema() on a store opened with those manifests,
    or run a write command such as remember first.

    \f
    ``query`` has no embedding provider of its own: unlike a bare connection,
    ``recall`` opens the store the configuration describes.

    The whole body below runs under :func:`_error_boundary`: a validation
    failure this function checks for itself — including a malformed
    ``--filter`` key rejected by :class:`~engrava.domain.models.filters.FieldPredicate`
    itself — keeps its own specific ``error`` kind and exit code, but any
    *other* exception — a corrupt database, an unreadable ``--config`` —
    becomes the documented error object with a generic kind instead of a
    traceback.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    with _error_boundary(as_json=as_json, command="recall") as boundary_database:
        if top_k < 1:
            _fail(
                as_json=as_json,
                kind="invalid_top_k",
                message=f"recall: --top-k must be a positive integer, got {top_k}.",
                code=2,
            )

        filters = _parse_kv_pairs(filter_pairs, option_name="--filter", as_json=as_json)
        cfg, resolved = _resolve_for_command(ctx, as_json=as_json)
        boundary_database.path = resolved.db_path

        if not resolved.db_path.exists():
            _fail(
                as_json=as_json,
                kind="database_not_found",
                message=f"Database not found: {resolved.db_path}",
                code=3,
            )

        # _parse_kv_pairs has already confirmed every raw token here contains
        # "=" and a non-empty key, so recovering a key's own raw token by
        # re-splitting is safe without repeating that validation. Built from
        # filter_pairs (not filters.items()) in the same left-to-right order
        # filters itself was built in, so a repeated key maps to its last
        # (winning) occurrence -- the same one whose value ended up in
        # filters, matching _parse_kv_pairs's own override rule.
        raw_filter_tokens = {raw.partition("=")[0].strip(): raw for raw in filter_pairs}

        predicates: list[FieldPredicate] = []
        for key, value in filters.items():
            try:
                predicates.append(FieldPredicate(f"$.{key}", FieldOp.EQ, value))
            except InvalidFilterPathError:
                _fail(
                    as_json=as_json,
                    kind="malformed_filter",
                    message=(
                        f"Malformed --filter {raw_filter_tokens[key]!r}: not a valid filter path."
                    ),
                    code=2,
                )
        metadata_filter = MetadataFilter(predicates) if predicates else None

        async def _recall() -> list[NoticeId]:
            async with _opened_full_store(resolved, cfg, create=False, command="recall") as store:
                _report_resolution(cfg, resolved)

                # The collector belongs to this task: the search takes it and
                # records its notices on it instead of warning.
                with collecting_notices() as collector:
                    result = await store.recall(query, top_k=top_k, filters=metadata_filter)
                rows = []
                for thought_id, score in result.results:
                    thought = await store.get_thought(thought_id)
                    rows.append(
                        {
                            "thought_id": thought_id,
                            "score": score,
                            "essence": thought.essence if thought is not None else None,
                        }
                    )

                if as_json:
                    payload = {
                        "schema": _RECALL_SCHEMA,
                        "query": query,
                        "top_k": top_k,
                        "backends_used": sorted(result.backends_used),
                        "results": rows,
                    }
                    click.echo(json.dumps(payload, ensure_ascii=False))
                else:
                    from engrava.cli.main import _format_rows  # noqa: PLC0415

                    click.echo(
                        _format_rows(
                            rows, cfg.output_format, columns=["thought_id", "score", "essence"]
                        )
                    )
                return collector.notices

        # Printed only now: the search, hydration, rendering and the store's
        # close have all succeeded, so a failed recall never prints a note.
        for notice in _run(_recall()):
            click.echo(_RECALL_NOTES[notice], err=True)


# ------------------------------------------------------------------
# link
# ------------------------------------------------------------------


@cli.command()
@click.argument("from_id", metavar="FROM")
@click.argument("to_id", metavar="TO")
@click.option("--type", "edge_type_str", required=True, metavar="EDGE_TYPE", help="Edge type.")
@click.option(
    "--weight",
    type=float,
    default=1.0,
    show_default=True,
    help="Relation strength, 0.0-1.0.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit a JSON object instead of a bare id.")
@click.pass_context
def link(
    ctx: click.Context,
    from_id: str,
    to_id: str,
    edge_type_str: str,
    weight: float,
    *,
    as_json: bool,
) -> None:
    """Create a typed edge FROM one thought TO another, and print its id.

    --type names the edge type and accepts any letter case. Creates the
    database if it does not exist yet, printing its path to stderr when it
    does. The core schema of an existing database is not migrated, and it is
    checked before the two thought ids are: an older schema is refused with a
    message naming "engrava migrate", a newer one as too new for this build,
    both with exit 1 and the file untouched. With --config, opening the
    configured store applies the pending migrations of the extensions that
    file lists.

    \f
    Builds an ``EdgeRecord`` and calls the public ``create_edge()`` — there is
    no public ``link()`` to call instead.

    The whole body below runs under :func:`_error_boundary`: a validation
    failure this function checks for itself keeps its own specific ``error``
    kind and exit code, but any *other* exception — a corrupt database, an
    unreadable ``--config`` — becomes the documented error object with a
    generic kind instead of a traceback.
    """  # noqa: D301 -- the form feed is click's cut of the help page
    with _error_boundary(as_json=as_json, command="link") as boundary_database:
        # Any letter case is accepted; the raw token is kept for the message.
        edge_type_name = edge_type_str.upper()
        if edge_type_name not in _VALID_EDGE_TYPES:
            _fail(
                as_json=as_json,
                kind="invalid_edge_type",
                message=(
                    f"Invalid edge type {edge_type_str!r}; valid values: "
                    f"{', '.join(_VALID_EDGE_TYPES)}"
                ),
                code=2,
            )

        # Checked here, before the database is resolved or opened -- EdgeRecord's
        # own Pydantic field validation would catch the same out-of-range value,
        # but only once construction actually runs, deep inside `_link()` below
        # and after `_opened_full_store` has already created the database (and
        # its parent directories) for a `link` that was never going to succeed.
        # It is checked explicitly so it keeps its own specific kind rather
        # than falling through to the generic one.
        if not 0.0 <= weight <= 1.0:
            _fail(
                as_json=as_json,
                kind="invalid_weight",
                message=f"link: --weight must be between 0.0 and 1.0, got {weight}.",
                code=2,
            )

        # Also checked before the database is resolved or opened: ``create_edge()``
        # refuses an edge from a thought to itself, but that refusal would
        # surface only after the database had been created, and as the generic
        # ``unexpected_error``. Equal ids are a usage error whatever the store holds.
        _refuse_equal_link_endpoints(from_id, to_id, as_json=as_json)

        cfg, resolved = _resolve_for_command(ctx, as_json=as_json)
        boundary_database.path = resolved.db_path

        async def _link() -> None:
            pre_existing = resolved.db_path.exists()
            async with _opened_full_store(resolved, cfg, create=True, command="link") as store:
                if not pre_existing:
                    click.echo(f"Created database: {resolved.db_path}", err=True)
                _report_resolution(cfg, resolved)

                edge = EdgeRecord(
                    edge_id=str(uuid.uuid4()),
                    from_thought_id=from_id,
                    to_thought_id=to_id,
                    edge_type=EdgeType(edge_type_name),
                    weight=weight,
                    created_cycle=0,
                )
                try:
                    created = await store.create_edge(edge)
                except ReferentialIntegrityError as exc:
                    # ReferentialIntegrityError is a public library class (see
                    # engrava.domain.exceptions), so a third-party subclass is
                    # realistic, not theoretical -- and .column /
                    # .referenced_id are as subclass-overridable as any other
                    # attribute. Reading from a subclass whose accessor
                    # raises would silently downgrade it to unexpected_error
                    # (losing the exit code docs/cli.md promises
                    # categorically for a missing FROM/TO); reading from one
                    # raising SystemExit would escape with no error object
                    # at all. The class hierarchy is still trustworthy
                    # even when a subclass's own attributes are not: a
                    # ReferentialIntegrityError subclass genuinely *is* a
                    # missing-reference failure, so it keeps
                    # missing_thought / exit 4 either way -- a subclass gets
                    # a fixed literal message, with nothing read off it at
                    # all -- not even through the hardened describer --
                    # because a believable-looking fabricated column or id
                    # would be worse than not naming which endpoint is
                    # missing.
                    #
                    # An *exact* instance is not automatically safe either --
                    # .column and .referenced_id are still whatever values
                    # were assigned to them, exact-type or not, and either
                    # can still hold a hostile value in exactly this shape.
                    # So this reads both once and requires each rule below in
                    # order, never comparing or interpolating an unvalidated
                    # value:
                    #   1. both .column and .referenced_id are exact `str`
                    #      instances (`type(x) is str`, never `isinstance`,
                    #      and checked before anything else touches them);
                    #   2. .column is one of the two real column names this
                    #      command could actually violate;
                    #   3. .referenced_id equals *this invocation's own*
                    #      value for that endpoint (FROM_ID for
                    #      from_thought_id, TO_ID for to_thought_id) -- a
                    #      value store.create_edge() was never given cannot
                    #      legitimately be the one it rejected.
                    # The rendered message then names the endpoint from this
                    # invocation's own FROM_ID/TO_ID, not from the exception
                    # -- by rule 3 they are equal, but only the invocation's
                    # copy is ever interpolated. This confirms an id this
                    # command was actually asked to link is the one that is
                    # missing; it does not prove which endpoint is absent
                    # from the database, and a `str` equal to FROM_ID/TO_ID
                    # can still be a lie about *why* the write failed.
                    # Any rule failing falls back to the same fixed message
                    # the subclass branch uses.
                    if type(exc) is ReferentialIntegrityError:
                        column = exc.column
                        referenced_id = exc.referenced_id
                        if (
                            type(column) is str
                            and type(referenced_id) is str
                            and column in ("from_thought_id", "to_thought_id")
                        ):
                            endpoint_value = from_id if column == "from_thought_id" else to_id
                            if referenced_id == endpoint_value:
                                _fail(
                                    as_json=as_json,
                                    kind="missing_thought",
                                    message=(
                                        f"link: {column} {endpoint_value!r} "
                                        "does not reference an existing thought."
                                    ),
                                    code=4,
                                )
                        _fail(
                            as_json=as_json,
                            kind="missing_thought",
                            message=_MISSING_THOUGHT_ENDPOINT_OMITTED_MESSAGE,
                            code=4,
                        )
                    _fail(
                        as_json=as_json,
                        kind="missing_thought",
                        message=_MISSING_THOUGHT_ENDPOINT_OMITTED_MESSAGE,
                        code=4,
                    )

                if as_json:
                    payload = {
                        "schema": _LINK_SCHEMA,
                        "edge_id": created.edge_id,
                        "from_thought_id": created.from_thought_id,
                        "to_thought_id": created.to_thought_id,
                        "edge_type": created.edge_type.value,
                        "weight": created.weight,
                    }
                    click.echo(json.dumps(payload, ensure_ascii=False))
                else:
                    click.echo(created.edge_id)

        _run(_link())
