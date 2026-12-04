"""ActionRecord — persisted external or internal action attempt."""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from engrava.domain.enums import ActionStatus, ActionType, VerificationStatus
from engrava.domain.exceptions import InvalidTransitionError

#: Validates a value the way the ``ActionRecord.status`` field does, so ``evolve``
#: reads a status given by name as the member the record would store.
_ACTION_STATUS_ADAPTER: Final = TypeAdapter(ActionStatus)


def _as_action_status(value: object) -> ActionStatus | None:
    """Return the member ``value`` names, or ``None`` when the field rejects it.

    Accepts exactly what the ``status`` field accepts: a member, its name as
    ``str``, ``bytes`` or ``bytearray``, and any other value the field
    validator coerces to a member.

    Args:
        value: The target a caller passed for the action status.

    Returns:
        The member, or ``None`` when the field would reject ``value``. The
        caller then leaves ``value`` as given, so model validation raises the
        field's own ``ValidationError``.

    """
    try:
        return _ACTION_STATUS_ADAPTER.validate_python(value)
    except ValidationError:
        return None


class ActionRecord(BaseModel):
    """Persisted external or internal action attempt.

    Args:
        action_id: Stable UUID identity.
        source_thought_id: UUID of the originating thought.
        action_type: Classification of the action.
        intent: Intended effect description.
        status: Current execution status.
        verification_status: Current verification status.
        raw_metrics_json: Optional ground-truth facts for verification.

    Examples:
        >>> action = ActionRecord(
        ...     action_id="act-001",
        ...     source_thought_id="thought-001",
        ...     action_type=ActionType.CLI_OUTPUT,
        ...     intent="Display analysis results",
        ...     status=ActionStatus.PLANNED,
        ...     verification_status=VerificationStatus.PENDING,
        ... )

    """

    model_config = ConfigDict(frozen=True)

    action_id: str
    source_thought_id: str
    action_type: ActionType
    intent: str = Field(min_length=1)
    status: ActionStatus
    verification_status: VerificationStatus
    raw_metrics_json: str | None = None

    @field_validator("action_id", "source_thought_id")
    @classmethod
    def _validate_non_empty(cls, v: str) -> str:
        """Validate that ID fields are not empty or whitespace."""
        if not v.strip():
            msg = "ID field must not be empty or whitespace"
            raise ValueError(msg)
        return v

    def can_transition_to(self, target: ActionStatus) -> bool:
        """Check if transition to target action status is allowed.

        Args:
            target: The desired target action status.

        Returns:
            True if the transition is valid per the state machine.

        """
        return self.status.can_transition_to(target)

    def evolve(self, **changes: object) -> ActionRecord:
        """Create a new ActionRecord with specified fields changed.

        Validates status transitions when status is changed.  A status given by
        name (``"CONFIRMED"``, ``b"CONFIRMED"``) is read as the member the field
        would store and checked like the member; restating the current status is
        not a transition and is refused too.  A value the field rejects raises
        the field's ``ValidationError`` unchanged.

        Args:
            **changes: Fields to override in the new instance.

        Returns:
            A new ActionRecord with the specified changes applied.

        Raises:
            InvalidTransitionError: If status change is invalid.
            ValueError: If a keyword is not a field of the model (an input alias
                is not a field name); the message carries every such name, sorted.
            pydantic.ValidationError: If a changed field fails validation,
                including a ``status`` that is not a member or the name of one.

        """
        unknown = sorted(name for name in changes if name not in type(self).model_fields)
        if unknown:
            label = "field" if len(unknown) == 1 else "fields"
            names = ", ".join(repr(name) for name in unknown)
            msg = f"{type(self).__name__} has no {label} named {names}"
            raise ValueError(msg)
        if "status" in changes:
            target = _as_action_status(changes["status"])
            if target is not None:
                if not self.can_transition_to(target):
                    raise InvalidTransitionError(
                        entity_type="ActionStatus",
                        current_state=self.status.value,
                        target_state=target.value,
                    )
                changes["status"] = target
        current_data = self.model_dump()
        current_data.update(changes)
        return ActionRecord.model_validate(current_data)
