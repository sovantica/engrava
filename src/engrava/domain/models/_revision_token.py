"""The revision token's encoding: the one place that builds and reads it.

Private to the package. A token is ``"rv1."`` followed by the unpadded
URL-safe base64 of a compact JSON object ``{"e": epoch, "t": entity, "i": id,
"r": revision}``:

* ``e`` is the database's restore epoch when the token was issued, so a
  restore that commits invalidates every token held from before it;
* ``t`` is the entity type (``thought``, ``edge`` or ``action``);
* ``i`` is the entity's id, so a token cannot be replayed against another row;
* ``r`` is the row's ``revision`` when the token was issued.

The prefix versions the encoding: a later encoding can coexist with this one,
and a token of a version this engine does not know is recognised as such. The
token carries no signature. It is not a security boundary: a forged token can
at worst make the engine compare against a revision the caller made up, which
fails as stale or matches the truth. The encoding is opaque by contract and may
change in a later release, so a caller must not parse, compare or build one.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from typing import Final, NamedTuple

from engrava.domain.exceptions import InvalidRevisionTokenError
from engrava.domain.models.versioned import RevisionToken

#: The version prefix every token of this encoding starts with.
VERSION_PREFIX: Final = "rv1."

#: The entity types a token can name.
ENTITY_TYPES: Final = frozenset({"thought", "edge", "action"})

_PAYLOAD_ALPHABET: Final = re.compile(r"[A-Za-z0-9_-]+")
_PAYLOAD_KEYS: Final = frozenset({"e", "t", "i", "r"})


class DecodedRevisionToken(NamedTuple):
    """The four facts a token carries, validated.

    Attributes:
        epoch: The restore epoch when the token was issued.
        entity: The entity type: ``thought``, ``edge`` or ``action``.
        entity_id: The entity's id.
        revision: The row's ``revision`` when the token was issued.

    """

    epoch: int
    entity: str
    entity_id: str
    revision: int

    def require_target(self, *, entity: str, entity_id: str | None = None) -> None:
        """Refuse a token that was issued for a different target.

        Args:
            entity: The entity type the call targets.
            entity_id: The id the call targets, or ``None`` when the id is not
                known yet (``upsert_by_hash`` learns it from the content-hash
                probe) and is checked later with this method.

        Raises:
            InvalidRevisionTokenError: If the token names another entity type,
                or, when ``entity_id`` is given, another id.

        """
        if self.entity != entity:
            msg = f"the token was issued for a {self.entity}, not a {entity}"
            raise InvalidRevisionTokenError(msg)
        if entity_id is not None and self.entity_id != entity_id:
            msg = f"the token was issued for a different {entity} than the call's {entity_id!r}"
            raise InvalidRevisionTokenError(msg)


def _is_plain_int(value: object) -> bool:
    """Return whether ``value`` is a non-negative ``int`` that is not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def encode_revision_token(
    *, epoch: int, entity: str, entity_id: str, revision: int
) -> RevisionToken:
    """Build the token for one version of one row.

    The arguments come from the store's own row reads, so they are not
    validated here; :func:`decode_revision_token` validates every token it is
    given, whoever built it.

    Args:
        epoch: The restore epoch read together with the row.
        entity: The entity type, one of :data:`ENTITY_TYPES`.
        entity_id: The row's id.
        revision: The row's ``revision``.

    Returns:
        The opaque token.

    """
    payload = json.dumps(
        {"e": epoch, "t": entity, "i": entity_id, "r": revision}, separators=(",", ":")
    )
    body = base64.urlsafe_b64encode(payload.encode("ascii")).rstrip(b"=").decode("ascii")
    return RevisionToken(f"{VERSION_PREFIX}{body}")


def decode_revision_token(token: object) -> DecodedRevisionToken:
    """Read and validate a token a caller passed as ``expected_revision``.

    The check is strict on purpose: the prefix, the base64 alphabet and its
    canonical form, the JSON shape, the exact key set and every value's type
    must all be right, so only a token this encoding could have produced is
    accepted. ``e`` and ``r`` must be non-negative integers (a ``bool`` is not
    one), ``t`` one of :data:`ENTITY_TYPES`, ``i`` a non-empty string.

    Args:
        token: The value passed as ``expected_revision``.

    Returns:
        The token's validated contents.

    Raises:
        InvalidRevisionTokenError: If ``token`` is not a string, has no known
            version prefix, or its payload is malformed in any way.

    """
    if not isinstance(token, str):
        msg = f"expected a string, got {type(token).__name__}"
        raise InvalidRevisionTokenError(msg)
    if not token.startswith(VERSION_PREFIX):
        msg = f"no known version prefix (expected {VERSION_PREFIX!r})"
        raise InvalidRevisionTokenError(msg)
    body = token[len(VERSION_PREFIX) :]
    if _PAYLOAD_ALPHABET.fullmatch(body) is None:
        msg = "the payload is not unpadded URL-safe base64"
        raise InvalidRevisionTokenError(msg)
    try:
        raw = base64.b64decode(body + "=" * (-len(body) % 4), altchars=b"-_", validate=True)
        fields = json.loads(raw.decode("utf-8"))
    except (binascii.Error, ValueError, RecursionError) as exc:
        msg = "the payload cannot be decoded"
        raise InvalidRevisionTokenError(msg) from exc
    # A payload with stray trailing bits decodes to the same bytes as the
    # canonical one; only the canonical spelling is a token the engine issued.
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") != body:
        msg = "the payload is not in canonical base64 form"
        raise InvalidRevisionTokenError(msg)
    if not isinstance(fields, dict) or fields.keys() != _PAYLOAD_KEYS:
        msg = "the payload does not hold exactly the fields e, t, i and r"
        raise InvalidRevisionTokenError(msg)
    epoch, entity, entity_id, revision = fields["e"], fields["t"], fields["i"], fields["r"]
    if not (_is_plain_int(epoch) and _is_plain_int(revision)):
        msg = "the epoch and the revision must be non-negative integers"
        raise InvalidRevisionTokenError(msg)
    if not isinstance(entity, str) or entity not in ENTITY_TYPES:
        msg = "the entity type is not one of thought, edge or action"
        raise InvalidRevisionTokenError(msg)
    if not isinstance(entity_id, str) or not entity_id:
        msg = "the entity id must be a non-empty string"
        raise InvalidRevisionTokenError(msg)
    return DecodedRevisionToken(epoch=epoch, entity=entity, entity_id=entity_id, revision=revision)
