"""A wrong keyword name is refused by ``evolve``; a missing member is named by the view.

``ThoughtRecord.evolve`` and ``ActionRecord.evolve`` used to return an unchanged
copy for a keyword that is not a field, so a typo looked like a successful edit.
``ReadOnlyEngrava`` used to say that a store lacked ``suppress_access_tracking``
even when it was a read member that was missing.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import pytest

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    ThoughtRecord,
    ThoughtType,
    VerificationStatus,
)
from engrava.domain.protocols.engrava_read import EngravaReadProtocol

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _thought() -> ThoughtRecord:
    return ThoughtRecord(
        thought_id="t-1",
        thought_type=ThoughtType.TASK,
        essence="Original essence",
        content="Test content",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.8,
        source_type=KnowledgeSource.EXPERIENCE,
    )


def _action() -> ActionRecord:
    return ActionRecord(
        action_id="a-1",
        source_thought_id="t-1",
        action_type=ActionType.CLI_OUTPUT,
        intent="Original intent",
        status=ActionStatus.PLANNED,
        verification_status=VerificationStatus.PENDING,
    )


class TestThoughtEvolveRefusesUnknownNames:
    def test_a_typo_is_refused_and_named(self) -> None:
        with pytest.raises(ValueError, match="essnce"):
            _thought().evolve(essnce="typo")

    def test_every_unknown_name_is_named(self) -> None:
        with pytest.raises(ValueError) as caught:
            _thought().evolve(zeta=1, essnce="typo", content="fine")
        message = str(caught.value)
        assert "'essnce'" in message
        assert "'zeta'" in message
        assert "fields" in message
        assert "'content'" not in message

    def test_the_unchecked_variant_refuses_too(self) -> None:
        with pytest.raises(ValueError, match="essnce"):
            _thought()._evolve_unchecked(essnce="typo")

    def test_a_valid_change_still_works(self) -> None:
        original = _thought()
        changed = original.evolve(essence="New essence")
        assert changed.essence == "New essence"
        assert changed.updated_at is not None
        assert changed.updated_at != original.updated_at

    def test_an_explicit_updated_at_is_kept(self) -> None:
        changed = _thought().evolve(essence="x", updated_at="2026-01-02T03:04:05+00:00")
        assert changed.updated_at == "2026-01-02T03:04:05+00:00"


class TestActionEvolveRefusesUnknownNames:
    def test_a_typo_is_refused_and_named(self) -> None:
        with pytest.raises(ValueError, match="intnt"):
            _action().evolve(intnt="typo")

    def test_every_unknown_name_is_named(self) -> None:
        with pytest.raises(ValueError) as caught:
            _action().evolve(zeta=1, intnt="typo", intent="fine")
        message = str(caught.value)
        assert "'intnt'" in message
        assert "'zeta'" in message
        assert "'intent'" not in message

    def test_a_valid_change_still_works(self) -> None:
        changed = _action().evolve(intent="New intent")
        assert changed.intent == "New intent"
        assert changed.status is ActionStatus.PLANNED


def _stub(*, without: frozenset[str] = frozenset(), suppression: bool = True) -> object:
    """A store stand-in with every read member except those named in ``without``."""
    members = {
        name
        for klass in EngravaReadProtocol.__mro__
        for name in vars(klass)
        if not name.startswith("_")
    }

    async def _read(*args: object, **kwargs: object) -> None:
        return None

    body: dict[str, object] = dict.fromkeys(members - without, _read)
    if suppression:

        @contextlib.asynccontextmanager
        async def _suppress(self: object) -> AsyncIterator[None]:
            yield

        body["suppress_access_tracking"] = _suppress
    return type("_Stub", (), body)()


class TestReadOnlyConstructorNamesWhatIsMissing:
    def test_a_missing_read_member_is_named(self) -> None:
        stub = _stub(without=frozenset({"get_thought_versioned"}))
        with pytest.raises(TypeError) as caught:
            ReadOnlyEngrava(stub)  # type: ignore[arg-type]
        message = str(caught.value)
        assert "lacks the read members get_thought_versioned, so a read-only" in message

    def test_a_missing_suppression_is_named_alone(self) -> None:
        stub = _stub(suppression=False)
        with pytest.raises(TypeError) as caught:
            ReadOnlyEngrava(stub)  # type: ignore[arg-type]
        message = str(caught.value)
        assert "lacks a suppress_access_tracking() context manager, so a read-only" in message
        assert "read members" not in message

    def test_both_missing_are_both_named(self) -> None:
        stub = _stub(without=frozenset({"get_thought_versioned", "recall"}), suppression=False)
        with pytest.raises(TypeError) as caught:
            ReadOnlyEngrava(stub)  # type: ignore[arg-type]
        message = str(caught.value)
        assert "the read members get_thought_versioned, recall and" in message
        assert "lacks the read members" in message
        assert message.endswith("cannot be enforced over it.")
        assert "and a suppress_access_tracking() context manager, so" in message

    @pytest.mark.parametrize(
        ("nulled", "expected"),
        [
            (("get_thought_versioned",), "lacks the read members get_thought_versioned, so"),
            (("suppress_access_tracking",), "lacks a suppress_access_tracking() context manager"),
            (
                ("get_thought_versioned", "suppress_access_tracking"),
                "the read members get_thought_versioned and a suppress_access_tracking()",
            ),
        ],
    )
    def test_a_member_set_to_none_on_the_instance_is_refused(
        self, nulled: tuple[str, ...], expected: str
    ) -> None:
        stub = _stub()
        for name in nulled:
            setattr(stub, name, None)
        with pytest.raises(TypeError) as caught:
            ReadOnlyEngrava(stub)  # type: ignore[arg-type]
        assert expected in str(caught.value)

    def test_a_complete_stub_is_accepted(self) -> None:
        assert isinstance(ReadOnlyEngrava(_stub()), ReadOnlyEngrava)  # type: ignore[arg-type]
