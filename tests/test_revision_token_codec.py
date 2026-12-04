"""The revision token's codec, its envelope and the epoch rule it shares with the CLI.

A token is an opaque string the engine issues and later reads back, so the
codec has to accept exactly the strings it can issue and refuse every other
string with a typed error, never a raw ``ValueError``, ``TypeError`` or
``RecursionError``. The cases here pin that in both directions: a generated
sweep proves what the encoder issues decodes to the same four facts, and a
table of hostile strings proves each way a token can be wrong is refused.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import random
import sqlite3

import aiosqlite
import pytest

from engrava import (
    EngravaError,
    InvalidRevisionTokenError,
    LifecycleStatus,
    Priority,
    RevisionToken,
    ThoughtRecord,
    ThoughtType,
    Versioned,
)
from engrava.domain.models._revision_token import (
    ENTITY_TYPES,
    VERSION_PREFIX,
    DecodedRevisionToken,
    decode_revision_token,
    encode_revision_token,
)
from engrava.infrastructure.sqlite.core.restore_epoch import (
    RESTORE_EPOCH_FINGERPRINT_SQL,
    RESTORE_EPOCH_METADATA_KEY,
    MalformedRestoreEpochError,
    interpret_restore_epoch,
    read_restore_epoch,
)


def _raw_token(payload: object, *, prefix: str = VERSION_PREFIX) -> str:
    """Build a token string around an arbitrary JSON payload, bypassing the encoder."""
    text = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    body = base64.urlsafe_b64encode(text.encode("utf-8")).rstrip(b"=").decode("ascii")
    return f"{prefix}{body}"


def _good_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {"e": 3, "t": "thought", "i": "t-1", "r": 7}
    payload.update(overrides)
    return payload


class TestEncodeDecodeRoundTrip:
    """What the encoder issues, the decoder reads back as the same four facts."""

    def test_the_token_has_the_documented_shape(self) -> None:
        token = encode_revision_token(epoch=3, entity="thought", entity_id="t-1", revision=7)

        assert token.startswith("rv1.")
        body = token.removeprefix("rv1.")
        assert body
        assert "=" not in body
        assert set(body) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
        padded = body + "=" * (-len(body) % 4)
        assert json.loads(base64.urlsafe_b64decode(padded)) == {
            "e": 3,
            "t": "thought",
            "i": "t-1",
            "r": 7,
        }

    def test_decoding_returns_the_four_facts(self) -> None:
        token = encode_revision_token(epoch=3, entity="edge", entity_id="e-9", revision=0)

        assert decode_revision_token(token) == DecodedRevisionToken(
            epoch=3, entity="edge", entity_id="e-9", revision=0
        )

    @pytest.mark.parametrize("entity", sorted(ENTITY_TYPES))
    def test_every_entity_type_round_trips(self, entity: str) -> None:
        token = encode_revision_token(epoch=1, entity=entity, entity_id="x", revision=2)

        assert decode_revision_token(token).entity == entity

    def test_a_generated_sweep_round_trips(self) -> None:
        """Ids with quotes, NULs, non-ASCII text and big numbers all survive."""
        rng = random.Random(386)  # noqa: S311 -- deterministic test data, not security
        alphabet = ['"', "\\", "\x00", "\n", "\u00e9", "\u4e2d", "\U0001f600", "a", "-", "_", "."]
        for _ in range(300):
            entity_id = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 24)))
            entity = rng.choice(sorted(ENTITY_TYPES))
            epoch = rng.choice([0, 1, rng.randint(0, 10**6), 10**30])
            revision = rng.choice([0, 1, rng.randint(0, 10**6), 10**30])

            token = encode_revision_token(
                epoch=epoch, entity=entity, entity_id=entity_id, revision=revision
            )

            assert decode_revision_token(token) == (epoch, entity, entity_id, revision)

    def test_the_same_facts_give_the_same_token(self) -> None:
        facts: dict[str, object] = {
            "epoch": 2,
            "entity": "thought",
            "entity_id": "t-1",
            "revision": 5,
        }

        assert encode_revision_token(**facts) == encode_revision_token(**facts)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["epoch", "entity_id", "revision"])
    def test_a_different_fact_gives_a_different_token(self, field: str) -> None:
        facts: dict[str, object] = {
            "epoch": 2,
            "entity": "thought",
            "entity_id": "t-1",
            "revision": 5,
        }
        changed = dict(facts)
        changed[field] = {"epoch": 3, "entity_id": "t-2", "revision": 6}[field]

        assert encode_revision_token(**facts) != encode_revision_token(**changed)  # type: ignore[arg-type]


class TestDecodeRefusesEveryWrongToken:
    """Each way a token can be wrong raises ``InvalidRevisionTokenError``, nothing else."""

    @pytest.mark.parametrize(
        "value",
        [None, 5, 5.0, b"rv1.abc", ["rv1."], object()],
        ids=["none", "int", "float", "bytes", "list", "object"],
    )
    def test_a_value_that_is_not_a_string(self, value: object) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(value)

    @pytest.mark.parametrize(
        "token",
        ["", "rv1", "rv2.abc", "RV1.abc", " rv1.abc", "v1.abc", "rv1:abc", "abc"],
    )
    def test_no_known_version_prefix(self, token: str) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(token)

    def test_a_future_version_prefix_is_recognised_as_unknown(self) -> None:
        good = encode_revision_token(epoch=0, entity="thought", entity_id="t", revision=0)

        with pytest.raises(InvalidRevisionTokenError, match="version prefix"):
            decode_revision_token("rv2." + good.removeprefix(VERSION_PREFIX))

    @pytest.mark.parametrize(
        "body",
        [
            "",
            "a",
            "abcde",
            "ab=",
            "ab==",
            "a b",
            "ab/c",
            "ab+c",
            "abc\n",
            "\u00e9\u00e9\u00e9\u00e9",
        ],
    )
    def test_a_payload_that_is_not_unpadded_urlsafe_base64(self, body: str) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(VERSION_PREFIX + body)

    def test_a_non_canonical_spelling_of_a_good_payload(self) -> None:
        """Stray trailing bits decode to the same bytes, but the engine never issued them."""
        raw = json.dumps(_good_payload(i="t-12"), separators=(",", ":")).encode("ascii")
        assert len(raw) % 3 != 0, "the payload must end in a partial base64 group"
        canonical = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        same_bytes = [
            variant
            for variant in (canonical[:-1] + char for char in alphabet)
            if variant != canonical
            and base64.b64decode(
                variant + "=" * (-len(variant) % 4), altchars=b"-_", validate=False
            )
            == raw
        ]
        assert same_bytes, "the control found no second spelling of the same bytes"

        assert decode_revision_token(VERSION_PREFIX + canonical).entity_id == "t-12"
        for variant in same_bytes:
            with pytest.raises(InvalidRevisionTokenError, match="canonical"):
                decode_revision_token(VERSION_PREFIX + variant)

    @pytest.mark.parametrize(
        "token",
        [
            VERSION_PREFIX + base64.urlsafe_b64encode(b"\xff\xfe\xfd").decode("ascii").rstrip("="),
            _raw_token("not json"),
            _raw_token("{"),
            _raw_token("[1,2,3,4]"),
            _raw_token('"just a string"'),
            _raw_token("null"),
            _raw_token("7"),
            _raw_token('{"e":NaN,"t":"thought","i":"t","r":1}'),
        ],
        ids=["not-utf8", "not-json", "truncated", "list", "string", "null", "number", "nan"],
    )
    def test_a_payload_that_is_not_the_expected_json(self, token: str) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(token)

    def test_deeply_nested_json_is_a_typed_error_not_a_recursion_error(self) -> None:
        token = _raw_token("[" * 100_000)

        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(token)

    def test_an_integer_beyond_the_digit_limit_is_a_typed_error(self) -> None:
        token = _raw_token('{"e":' + "9" * 5000 + ',"t":"thought","i":"t","r":1}')

        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(token)

    @pytest.mark.parametrize("missing", ["e", "t", "i", "r"])
    def test_a_missing_field(self, missing: str) -> None:
        payload = _good_payload()
        del payload[missing]

        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(_raw_token(payload))

    def test_an_extra_field(self) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(_raw_token(_good_payload(x=1)))

    @pytest.mark.parametrize("field", ["e", "r"])
    @pytest.mark.parametrize(
        "value",
        [True, False, -1, 1.0, 1.5, "1", None, [1], {"a": 1}],
        ids=["true", "false", "negative", "float-int", "float", "str", "null", "list", "dict"],
    )
    def test_a_counter_that_is_not_a_non_negative_int(self, field: str, value: object) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(_raw_token(_good_payload(**{field: value})))

    @pytest.mark.parametrize(
        "entity",
        ["", "Thought", "table", "thoughts", None, 1, ["thought"], {"t": 1}],
        ids=["empty", "case", "unknown", "plural", "null", "int", "list", "dict"],
    )
    def test_an_entity_type_outside_the_three(self, entity: object) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(_raw_token(_good_payload(t=entity)))

    @pytest.mark.parametrize("entity_id", ["", None, 1, True, ["t-1"], {"i": "t-1"}])
    def test_an_id_that_is_not_a_non_empty_string(self, entity_id: object) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            decode_revision_token(_raw_token(_good_payload(i=entity_id)))

    def test_the_error_never_echoes_the_token(self) -> None:
        token = _raw_token(_good_payload(r=-1))

        with pytest.raises(InvalidRevisionTokenError) as caught:
            decode_revision_token(token)

        assert token not in str(caught.value)
        assert token.removeprefix(VERSION_PREFIX) not in str(caught.value)


class TestRequireTarget:
    """A token belongs to one entity type and one id."""

    def _decoded(self) -> DecodedRevisionToken:
        return decode_revision_token(
            encode_revision_token(epoch=1, entity="thought", entity_id="t-1", revision=2)
        )

    def test_the_matching_target_passes(self) -> None:
        self._decoded().require_target(entity="thought", entity_id="t-1")

    def test_an_unknown_id_checks_only_the_entity_type(self) -> None:
        self._decoded().require_target(entity="thought")

    def test_another_entity_type_is_refused(self) -> None:
        with pytest.raises(InvalidRevisionTokenError, match="not a edge"):
            self._decoded().require_target(entity="edge", entity_id="t-1")

    def test_another_id_is_refused(self) -> None:
        with pytest.raises(InvalidRevisionTokenError, match="different thought"):
            self._decoded().require_target(entity="thought", entity_id="t-2")


class TestTheEnvelopeAndTheError:
    """``Versioned`` keeps the token out of the record; the error is a typed argument error."""

    def test_versioned_is_a_frozen_slotted_generic_dataclass(self) -> None:
        assert dataclasses.is_dataclass(Versioned)
        assert [field.name for field in dataclasses.fields(Versioned)] == ["record", "token"]
        envelope = Versioned(record="r", token=RevisionToken("rv1.x"))
        with pytest.raises(dataclasses.FrozenInstanceError):
            envelope.record = "other"  # type: ignore[misc]
        assert not hasattr(envelope, "__dict__")
        assert Versioned[ThoughtRecord].__origin__ is Versioned  # type: ignore[attr-defined]

    def test_versioned_compares_by_record_and_token(self) -> None:
        one = Versioned(record=1, token=RevisionToken("rv1.a"))

        assert one == Versioned(record=1, token=RevisionToken("rv1.a"))
        assert one != Versioned(record=1, token=RevisionToken("rv1.b"))
        assert one != Versioned(record=2, token=RevisionToken("rv1.a"))

    def test_the_token_type_is_a_string(self) -> None:
        assert RevisionToken.__supertype__ is str  # type: ignore[attr-defined]
        assert RevisionToken("rv1.x") == "rv1.x"

    def test_no_domain_model_carries_a_token(self) -> None:
        """The contract: the token lives in the envelope, never on a record."""
        record = ThoughtRecord(
            thought_id="t-1",
            thought_type=ThoughtType.OBSERVATION,
            essence="e",
            content="c",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="test",
        )

        assert "token" not in ThoughtRecord.model_fields
        assert "revision" not in ThoughtRecord.model_fields
        assert "token" not in record.model_dump()

    def test_the_error_is_an_engrava_error_with_a_reason(self) -> None:
        error = InvalidRevisionTokenError("the payload cannot be decoded")

        assert isinstance(error, EngravaError)
        assert error.reason == "the payload cannot be decoded"
        assert str(error) == "Invalid revision token: the payload cannot be decoded"


class TestTheSharedEpochRule:
    """``interpret_restore_epoch`` is the one rule for ``(present, raw)``."""

    def test_the_malformed_epoch_error_is_exported_from_the_package_root(self) -> None:
        """The versioned read and the token writes raise it, so a caller can import it."""
        import engrava

        assert engrava.MalformedRestoreEpochError is MalformedRestoreEpochError
        assert "MalformedRestoreEpochError" in engrava.__all__
        assert issubclass(MalformedRestoreEpochError, ValueError)
        assert not issubclass(MalformedRestoreEpochError, engrava.EngravaError)

    @pytest.mark.parametrize("raw", [None, "abc", "7", b"7", 7, 7.0, ""])
    def test_an_absent_key_is_zero_whatever_the_value(self, raw: object) -> None:
        assert interpret_restore_epoch(present=False, raw=raw) == 0

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("0", 0), ("7", 7), ("007", 7), ("10", 10), ("9" * 40, int("9" * 40))],
    )
    def test_ascii_digit_text_is_that_integer(self, raw: str, expected: int) -> None:
        assert interpret_restore_epoch(present=True, raw=raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            "",
            "abc",
            "-1",
            "+1",
            " 1",
            "1 ",
            "1_0",
            "1.0",
            "\u0663",
            "\u00b2",
            "7\x00",
            b"7",
            7,
            7.0,
            True,
            "9" * 5000,
        ],
        ids=[
            "stored-null",
            "empty",
            "letters",
            "negative",
            "plus",
            "leading-blank",
            "trailing-blank",
            "underscore",
            "decimal-point",
            "arabic-digit",
            "superscript",
            "embedded-nul",
            "blob",
            "integer-typed",
            "real-typed",
            "bool",
            "beyond-digit-limit",
        ],
    )
    def test_anything_else_present_is_malformed(self, raw: object) -> None:
        with pytest.raises(MalformedRestoreEpochError, match=RESTORE_EPOCH_METADATA_KEY):
            interpret_restore_epoch(present=True, raw=raw)

    @pytest.mark.parametrize(
        ("stored", "outcome"),
        [(None, 0), ("0", 0), ("12", 12), ("abc", "malformed"), ("-1", "malformed")],
    )
    async def test_the_cli_reader_agrees_on_a_real_database(
        self, stored: str | None, outcome: object
    ) -> None:
        """``read_restore_epoch`` answers with the helper's rule over the real row."""
        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute("CREATE TABLE _metadata (key TEXT PRIMARY KEY, value TEXT)")
            if stored is not None:
                await conn.execute(
                    "INSERT INTO _metadata (key, value) VALUES (?, ?)",
                    (RESTORE_EPOCH_METADATA_KEY, stored),
                )
            if outcome == "malformed":
                with pytest.raises(MalformedRestoreEpochError):
                    await read_restore_epoch(conn)
            else:
                assert await read_restore_epoch(conn) == outcome

    async def test_a_stored_null_is_malformed_for_the_cli_reader_too(self) -> None:
        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute("CREATE TABLE _metadata (key TEXT PRIMARY KEY, value TEXT)")
            await conn.execute(
                "INSERT INTO _metadata (key, value) VALUES (?, NULL)", (RESTORE_EPOCH_METADATA_KEY,)
            )

            with pytest.raises(MalformedRestoreEpochError):
                await read_restore_epoch(conn)


class TestTheEpochFingerprint:
    """The fingerprint tells apart every state the epoch rule admits, and more."""

    @staticmethod
    def _fingerprint(db: sqlite3.Connection) -> object:
        return db.execute(
            f"SELECT {RESTORE_EPOCH_FINGERPRINT_SQL}",
            (RESTORE_EPOCH_METADATA_KEY,),
        ).fetchone()[0]

    @staticmethod
    def _store(db: sqlite3.Connection, value: object) -> None:
        db.execute("DELETE FROM _metadata")
        db.execute(
            "INSERT INTO _metadata (key, value) VALUES (?, ?)", (RESTORE_EPOCH_METADATA_KEY, value)
        )

    @pytest.fixture
    def db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE _metadata (key TEXT PRIMARY KEY, value TEXT)")
        return conn

    def test_an_absent_key(self, db: sqlite3.Connection) -> None:
        assert self._fingerprint(db) == "absent"

    def test_a_stored_null_is_not_an_absent_key(self, db: sqlite3.Connection) -> None:
        self._store(db, None)

        assert self._fingerprint(db) == "null:"

    def test_ascii_digit_text(self, db: sqlite3.Connection) -> None:
        self._store(db, "5")

        assert self._fingerprint(db) == "text:35"

    def test_text_with_an_embedded_nul_differs_where_quote_does_not(
        self, db: sqlite3.Connection
    ) -> None:
        self._store(db, "5")
        plain = self._fingerprint(db)
        plain_quote = db.execute("SELECT quote(value) FROM _metadata").fetchone()[0]
        self._store(db, "5\x00bad")
        nul = self._fingerprint(db)
        nul_quote = db.execute("SELECT quote(value) FROM _metadata").fetchone()[0]

        assert plain_quote == nul_quote  # the control: quote() truncates at the NUL
        assert plain != nul

    def test_every_distinct_state_has_its_own_fingerprint(self, db: sqlite3.Connection) -> None:
        states: list[object] = [None, "0", "5", "05", "6", "abc", "-1", "", b"5", "5\x00bad"]
        fingerprints = []
        for state in states:
            self._store(db, state)
            fingerprints.append(self._fingerprint(db))
        db.execute("DELETE FROM _metadata")
        fingerprints.append(self._fingerprint(db))

        assert len(set(fingerprints)) == len(states) + 1
