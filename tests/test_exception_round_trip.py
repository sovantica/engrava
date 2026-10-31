"""Every engrava exception survives pickle and copy with its type, message and attributes.

A caller that runs engrava in a worker process gets an exception back through pickle, and a
framework that clones errors goes through ``copy``. The restore rule lives once, on
``EngravaError``, and never runs a subclass constructor (those take structured arguments and
format the message from them, so calling one with the formatted ``args`` fails or formats the
message twice).

The classes are discovered at run time: every exception class that the root ``engrava.__all__``
or any package module's ``__all__`` exports, and every ``EngravaError`` subclass defined in the
package. Each needs an entry in ``_BUILDERS``, so a class added later without one fails the
test that names it.
"""

from __future__ import annotations

import copy
import importlib
import json
import pickle
import pkgutil
import warnings
from typing import TYPE_CHECKING

import pytest

import engrava
from engrava import (
    ActionNotFoundError,
    ConfigError,
    ConnectionQuarantinedError,
    CoreMigrationError,
    CorruptRecordError,
    CycleProviderError,
    DedupLockReentryError,
    DerivedRecordError,
    DuplicateEdgeError,
    EdgeNotFoundError,
    EmbeddingDimensionUnknownError,
    EmbeddingGenerationError,
    EmbeddingModelMismatchError,
    EmbeddingProviderContractError,
    EmbeddingQueryPrefixMismatchError,
    EngineOwnedFieldError,
    EngravaError,
    ExtensionMigrationError,
    InvalidFilterError,
    InvalidFilterPathError,
    InvalidRecencyArgumentError,
    InvalidRevisionTokenError,
    InvalidTransitionError,
    JournalIntegrityError,
    MalformedRestoreEpochError,
    MindQLParseError,
    ReadOnlyOpenError,
    ReadOnlyViolationError,
    RecencyModeConflictError,
    ReferentialIntegrityError,
    SchemaVersionError,
    SourceThoughtNotFoundError,
    StaleDataError,
    SupersessionError,
    ThoughtNotFoundError,
    VectorDimensionMismatchError,
    WriteContentionError,
    WriteLockTimeoutError,
)
from engrava.benchmarks.longmemeval.dataset_loader import DatasetDownloadError
from engrava.benchmarks.longmemeval.evaluate import LLMJudgeError
from tests._corrupt_record_support import (
    SENTINEL,
    THOUGHT_DAMAGES,
    damage_thought,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

PROTOCOLS = list(range(pickle.HIGHEST_PROTOCOL + 1))

#: The attribute a caller adds to an error before it crosses a process boundary.
CALLER_ATTRIBUTE = "caller_tag"
CALLER_VALUE = {"tag": ["worker", 7]}
CALLER_NOTE = "raised while handling request 42"


def _package_modules() -> list[ModuleType]:
    """Return the package root and every module under it, imported."""
    modules = [engrava]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # some modules are old import paths
        for info in pkgutil.walk_packages(engrava.__path__, f"{engrava.__name__}."):
            if info.name.endswith(".__main__"):
                continue
            modules.append(importlib.import_module(info.name))
    return modules


def _exported_exceptions(modules: list[ModuleType]) -> set[type[BaseException]]:
    """Return the exception classes that the root or any module lists in ``__all__``."""
    found: set[type[BaseException]] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # the old names resolve with a warning
        for module in modules:
            for name in getattr(module, "__all__", ()):
                member = getattr(module, name, None)
                if isinstance(member, type) and issubclass(member, BaseException):
                    found.add(member)
    return found


def _engrava_error_subclasses() -> set[type[BaseException]]:
    """Return ``EngravaError`` and every subclass defined in the package (not in a test)."""
    found: set[type[BaseException]] = {EngravaError}
    pending: list[type[BaseException]] = [EngravaError]
    while pending:
        for subclass in pending.pop().__subclasses__():
            if subclass not in found:
                found.add(subclass)
                pending.append(subclass)
    return {c for c in found if c.__module__ == "engrava" or c.__module__.startswith("engrava.")}


def _discover() -> list[type[BaseException]]:
    classes = _exported_exceptions(_package_modules()) | _engrava_error_subclasses()
    return sorted(classes, key=lambda c: (c.__module__, c.__qualname__))


CLASSES = _discover()


#: How this file builds an instance of each class. A class missing here fails the test below.
_BUILDERS: dict[type[BaseException], Callable[[], BaseException]] = {
    ActionNotFoundError: lambda: ActionNotFoundError("a-1"),
    ConfigError: lambda: ConfigError("max_results must be positive"),
    ConnectionQuarantinedError: lambda: ConnectionQuarantinedError("rollback failed"),
    CoreMigrationError: lambda: CoreMigrationError(7, "step failed"),
    CorruptRecordError: lambda: CorruptRecordError(
        "thought", "t-1", ("metadata_json",), ("ValidationError",), repair_blocked=True
    ),
    CycleProviderError: lambda: CycleProviderError("not an integer"),
    DatasetDownloadError: lambda: DatasetDownloadError("download failed"),
    DedupLockReentryError: DedupLockReentryError,
    DerivedRecordError: lambda: DerivedRecordError("t-1", "derived row is wrong"),
    DuplicateEdgeError: lambda: DuplicateEdgeError("t-1", "t-2", "ASSOCIATED"),
    EdgeNotFoundError: lambda: EdgeNotFoundError("e-1"),
    EmbeddingDimensionUnknownError: lambda: EmbeddingDimensionUnknownError("not known yet"),
    EmbeddingGenerationError: lambda: EmbeddingGenerationError("t-1", "provider failed"),
    EmbeddingModelMismatchError: lambda: EmbeddingModelMismatchError("m-1", "m-2", 384, 768),
    EmbeddingProviderContractError: lambda: EmbeddingProviderContractError(
        provider_class="Provider", member="embed_many", expected_count=3, returned_count=2
    ),
    EmbeddingQueryPrefixMismatchError: lambda: EmbeddingQueryPrefixMismatchError(
        "query: ", "search: "
    ),
    EngineOwnedFieldError: lambda: EngineOwnedFieldError("thought", ("created_at", "version")),
    EngravaError: lambda: EngravaError("base message"),
    ExtensionMigrationError: lambda: ExtensionMigrationError("ext", "step failed", "001.sql"),
    InvalidFilterError: lambda: InvalidFilterError("bad filter"),
    InvalidFilterPathError: lambda: InvalidFilterPathError("a..b"),
    InvalidRecencyArgumentError: lambda: InvalidRecencyArgumentError("bad recency"),
    InvalidRevisionTokenError: lambda: InvalidRevisionTokenError("not a token"),
    InvalidTransitionError: lambda: InvalidTransitionError("LifecycleStatus", "active", "new"),
    JournalIntegrityError: lambda: JournalIntegrityError(5, "hash mismatch"),
    LLMJudgeError: lambda: LLMJudgeError("judge failed"),
    MalformedRestoreEpochError: lambda: MalformedRestoreEpochError("restore epoch is not an int"),
    MindQLParseError: lambda: MindQLParseError("unexpected token"),
    ReadOnlyOpenError: lambda: ReadOnlyOpenError("cannot open read-only"),
    ReadOnlyViolationError: lambda: ReadOnlyViolationError("create_thought"),
    RecencyModeConflictError: lambda: RecencyModeConflictError("both modes given"),
    ReferentialIntegrityError: lambda: ReferentialIntegrityError("edge", "to_thought_id", "t-9"),
    SchemaVersionError: lambda: SchemaVersionError.populated_sub_floor(1, 3),
    SourceThoughtNotFoundError: lambda: SourceThoughtNotFoundError("t-1"),
    StaleDataError: lambda: StaleDataError("thought", "t-1", 3),
    SupersessionError: lambda: SupersessionError(
        "self_supersession", "t-1", "t-2", "cannot supersede itself"
    ),
    ThoughtNotFoundError: lambda: ThoughtNotFoundError("t-1"),
    VectorDimensionMismatchError: lambda: VectorDimensionMismatchError(
        expected=384, actual=768, thought_id="t-1"
    ),
    WriteContentionError: lambda: WriteContentionError(operation="create_thought", attempts=3),
    WriteLockTimeoutError: lambda: WriteLockTimeoutError(timeout_seconds=1.5),
}


def build(cls: type[BaseException]) -> BaseException:
    """Build one instance of ``cls`` with a caller-added attribute and a note."""
    builder = _BUILDERS.get(cls)
    if builder is None:
        pytest.fail(
            f"{cls.__module__}.{cls.__qualname__} has no entry in _BUILDERS "
            f"({__file__}); add one that builds an instance"
        )
    error = builder()
    assert type(error) is cls
    setattr(error, CALLER_ATTRIBUTE, json.loads(json.dumps(CALLER_VALUE)))
    error.add_note(CALLER_NOTE)
    return error


def assert_restored(original: BaseException, clone: BaseException) -> None:
    """Assert what a round trip must keep: type, args, text, attributes and notes."""
    assert clone is not original
    assert type(clone) is type(original)
    assert clone.args == original.args
    assert str(clone) == str(original)
    assert repr(clone) == repr(original)
    assert clone.__dict__ == original.__dict__
    assert getattr(clone, CALLER_ATTRIBUTE) == CALLER_VALUE
    assert clone.__notes__ == [CALLER_NOTE]


class TestTheDiscovery:
    def test_it_finds_the_classes_the_package_exports_and_raises(self) -> None:
        """Guard the discovery: a scan that misses a corner would make the sweep vacuous."""
        found = set(CLASSES)
        assert {EngravaError, ThoughtNotFoundError, CorruptRecordError} <= found
        assert {ConfigError, MalformedRestoreEpochError, MindQLParseError} <= found
        assert {DatasetDownloadError, LLMJudgeError} <= found

    def test_every_table_entry_is_a_discovered_class(self) -> None:
        stale = sorted(c.__qualname__ for c in set(_BUILDERS) - set(CLASSES))
        assert not stale, f"_BUILDERS names classes that are neither exported nor raised: {stale}"

    def test_a_class_without_an_entry_fails_naming_the_class(self) -> None:
        class NotInTheTableError(EngravaError):
            pass

        with pytest.raises(pytest.fail.Exception, match="NotInTheTableError"):
            build(NotInTheTableError)


class TestEveryClass:
    @pytest.mark.parametrize("protocol", PROTOCOLS)
    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_it_survives_pickle(self, cls: type[BaseException], protocol: int) -> None:
        original = build(cls)

        clone = pickle.loads(pickle.dumps(original, protocol))  # noqa: S301 -- a local value

        assert_restored(original, clone)
        assert getattr(clone, CALLER_ATTRIBUTE) is not getattr(original, CALLER_ATTRIBUTE)

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_it_survives_copy(self, cls: type[BaseException]) -> None:
        original = build(cls)

        clone = copy.copy(original)

        assert_restored(original, clone)
        assert getattr(clone, CALLER_ATTRIBUTE) is getattr(original, CALLER_ATTRIBUTE)

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_it_survives_deepcopy(self, cls: type[BaseException]) -> None:
        original = build(cls)

        clone = copy.deepcopy(original)

        assert_restored(original, clone)
        assert getattr(clone, CALLER_ATTRIBUTE) is not getattr(original, CALLER_ATTRIBUTE)

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_the_cause_and_the_traceback_do_not_cross(self, cls: type[BaseException]) -> None:
        """As for any Python exception: pickle drops the chain and the traceback."""
        cause = ValueError("original")
        with pytest.raises(cls) as caught:
            raise build(cls) from cause
        error = caught.value
        assert error.__cause__ is cause
        assert error.__traceback__ is not None

        for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):  # noqa: S301
            assert_restored(error, clone)
            assert clone.__cause__ is None
            assert clone.__traceback__ is None


class KeywordOnlyError(EngravaError):
    """A future subclass: a keyword-only constructor and a derived attribute, no reduction.

    Rebuilding it as ``KeywordOnlyError(*args)`` would fail, and so would any restore that
    runs the constructor: ``args`` holds the formatted message, not ``code`` and ``subject``.
    """

    constructed = 0

    def __init__(self, *, code: int, subject: str) -> None:
        type(self).constructed += 1
        self.code = code
        self.subject = subject
        self.label = f"{subject}#{code}"
        super().__init__(f"{subject} failed with code {code}")


class TestAFutureSubclass:
    """A subclass with its own constructor round-trips with no code of its own."""

    @staticmethod
    def make() -> KeywordOnlyError:
        error = KeywordOnlyError(code=7, subject="import")
        error.add_note(CALLER_NOTE)
        setattr(error, CALLER_ATTRIBUTE, json.loads(json.dumps(CALLER_VALUE)))
        return error

    @pytest.mark.parametrize("protocol", PROTOCOLS)
    def test_pickle_restores_it_without_running_its_constructor(self, protocol: int) -> None:
        original = self.make()
        constructed = KeywordOnlyError.constructed

        clone = pickle.loads(pickle.dumps(original, protocol))  # noqa: S301 -- a local value

        assert isinstance(clone, KeywordOnlyError)
        assert_restored(original, clone)
        assert (clone.code, clone.subject, clone.label) == (7, "import", "import#7")
        assert str(clone) == "import failed with code 7"
        assert KeywordOnlyError.constructed == constructed

    def test_copy_and_deepcopy_restore_it_without_running_its_constructor(self) -> None:
        original = self.make()
        constructed = KeywordOnlyError.constructed

        for clone in (copy.copy(original), copy.deepcopy(original)):
            assert isinstance(clone, KeywordOnlyError)
            assert_restored(original, clone)
            assert clone.label == "import#7"
        assert KeywordOnlyError.constructed == constructed

    def test_it_is_not_buildable_from_its_args(self) -> None:
        """Building a class from another instance's ``args`` is not a contract."""
        original = self.make()

        with pytest.raises(TypeError):
            KeywordOnlyError(*original.args)  # type: ignore[misc]


class TestACyclicReference:
    """An attribute that points back at the exception keeps pointing at the restored one."""

    @staticmethod
    def cyclic(error: BaseException) -> BaseException:
        error.details = {"exception": error}  # type: ignore[attr-defined]
        return error

    @pytest.mark.parametrize(
        "make",
        [
            lambda: KeywordOnlyError(code=1, subject="cycle"),
            lambda: ThoughtNotFoundError("t-1"),
            lambda: CorruptRecordError("edge", "e-1"),
            lambda: ConfigError("bad value"),
        ],
        ids=["future-subclass", "thought-not-found", "corrupt-record", "config-error"],
    )
    def test_pickle_and_deepcopy_keep_the_identity(self, make: Callable[[], BaseException]) -> None:
        original = self.cyclic(make())

        clones = [pickle.loads(pickle.dumps(original, p)) for p in PROTOCOLS]  # noqa: S301
        clones.append(copy.deepcopy(original))

        for clone in clones:
            assert type(clone) is type(original)
            assert clone is not original
            assert clone.details["exception"] is clone  # type: ignore[attr-defined]
            assert str(clone) == str(original)

    def test_a_shallow_copy_shares_the_attribute_values(self) -> None:
        original = self.cyclic(ThoughtNotFoundError("t-1"))

        clone = copy.copy(original)

        assert clone.details is original.details  # type: ignore[attr-defined]
        assert clone.details["exception"] is original  # type: ignore[attr-defined]


class TestCorruptRecordError:
    """It crosses with its fields and nothing else: no cause, no stored text."""

    @staticmethod
    def stored_payload() -> str:
        payload = next(d.metadata for d in THOUGHT_DAMAGES if d.name == "nul-after-object")
        assert isinstance(payload, str)
        assert SENTINEL in payload
        return payload

    def raised_with_a_cause(self) -> tuple[CorruptRecordError, ValueError]:
        """Raise the error from the original decoding failure, which holds the stored text."""
        with pytest.raises(json.JSONDecodeError) as decoding:
            json.loads(self.stored_payload())
        cause = decoding.value
        error = CorruptRecordError("thought", "t-1", ("metadata_json",), (type(cause).__name__,))
        with pytest.raises(CorruptRecordError) as caught:
            raise error from cause
        assert caught.value.__cause__ is cause
        return caught.value, cause

    def test_the_fixture_discriminates(self) -> None:
        """The cause carries the stored text, so the checks below can fail."""
        _, cause = self.raised_with_a_cause()

        assert SENTINEL.encode() in pickle.dumps(cause)

    @pytest.mark.parametrize("protocol", PROTOCOLS)
    def test_it_crosses_without_its_cause_or_the_stored_text(self, protocol: int) -> None:
        error, _ = self.raised_with_a_cause()

        data = pickle.dumps(error, protocol)
        clone = pickle.loads(data)  # noqa: S301 -- a local value

        assert SENTINEL.encode() not in data
        assert isinstance(clone, CorruptRecordError)
        assert clone.__cause__ is None
        assert clone.__context__ is None
        assert clone.__traceback__ is None
        assert (clone.record_kind, clone.record_id) == ("thought", "t-1")
        assert clone.columns == ("metadata_json",)
        assert clone.cause_types == ("JSONDecodeError",)
        assert clone.repair_blocked is False
        assert str(clone) == str(error)

    def test_copy_and_deepcopy_drop_the_cause_too(self) -> None:
        error, _ = self.raised_with_a_cause()

        for clone in (copy.copy(error), copy.deepcopy(error)):
            assert isinstance(clone, CorruptRecordError)
            assert clone.__cause__ is None
            assert clone.__dict__ == error.__dict__
            assert SENTINEL not in repr(clone.__dict__)

    async def test_a_row_the_store_could_not_read_crosses_without_the_stored_text(self) -> None:
        damage = next(d for d in THOUGHT_DAMAGES if d.name == "nested-array")
        conn = await open_connection()
        try:
            store = await new_store(conn)
            await store.create_thought(thought("t-1"))
            await damage_thought(conn, "t-1", damage)
            row = await store._get_thought_row("t-1")
            assert row is not None
            with pytest.raises(CorruptRecordError) as caught:
                store._row_to_thought(row)
        finally:
            await conn.close()
        error = caught.value
        assert SENTINEL not in repr(error.__dict__)

        for protocol in PROTOCOLS:
            data = pickle.dumps(error, protocol)
            clone = pickle.loads(data)  # noqa: S301 -- a local value
            assert SENTINEL.encode() not in data
            assert clone.__dict__ == error.__dict__
            assert (clone.record_kind, clone.record_id) == ("thought", "t-1")
            assert (clone.columns, clone.cause_types) == (damage.columns, damage.cause_types)


class TestConfigError:
    """``ConfigError`` is not an ``EngravaError``; the default reducer already round-trips it."""

    def test_it_is_not_an_engrava_error(self) -> None:
        assert not issubclass(ConfigError, EngravaError)

    @pytest.mark.parametrize("protocol", PROTOCOLS)
    def test_pickle_keeps_the_message_the_attributes_and_the_notes(self, protocol: int) -> None:
        original = build(ConfigError)

        clone = pickle.loads(pickle.dumps(original, protocol))  # noqa: S301 -- a local value

        assert_restored(original, clone)
        assert isinstance(clone, ConfigError)
        assert clone.message == "max_results must be positive"
        assert isinstance(clone, ValueError)

    def test_copy_and_deepcopy_keep_them_too(self) -> None:
        original = build(ConfigError)

        for clone in (copy.copy(original), copy.deepcopy(original)):
            assert_restored(original, clone)
