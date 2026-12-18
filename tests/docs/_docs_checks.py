"""The registry types of the shell-block run, and the checks made on a finished run.

A block's registry row (:class:`BlockSpec`) names its start state, the lines that are
expected to fail (:class:`Row`), and the effects that are checked right after a line
(:class:`Effect`). The guarantee is bounded on purpose: every line is checked for its
outcome, transcripts for their output, and the effects listed here for what they did. What
a command does beyond that is the subject of the CLI's own tests.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from engrava.domain.enums import LifecycleStatus
from engrava.domain.models.metrics import EngravaMetrics
from engrava.infrastructure.sqlite.engrava_core import CORE_SCHEMA_HEAD_VERSION
from tests.docs import _network_guard
from tests.docs._docs_lines import BlockRun, Recorder, log_name
from tests.docs._docs_template import ACTIVE_IDS, ARCHIVED_ID, TEMPLATE_THOUGHTS, Seed
from tests.docs._docs_transcripts import Bindings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tests.docs._docs_sandbox import Sandbox

#: How many archived thoughts a template database holds, and so what its first ``gc`` collects.
ARCHIVED_COUNT = sum(
    1 for _id, _kind, status, _content in TEMPLATE_THOUGHTS if status is LifecycleStatus.ARCHIVED
)

#: The metrics schema version a fresh ``info`` prints.
METRICS_SCHEMA_VERSION: int = EngravaMetrics().schema_version

_INFO_DATABASE_RE = re.compile(r"^Database: (.+)$", re.MULTILINE)
_INFO_VERSIONS_RE = re.compile(
    r"^Metrics schema version: (\d+) \(database schema version: (\d+)\)$", re.MULTILINE
)
_INFO_THOUGHTS_RE = re.compile(r"^Thoughts: (\d+) \((\{.*\})\)$", re.MULTILINE)
_VERIFY_RE = re.compile(r"^Journal integrity OK .+? (\d+) entries verified\.$", re.MULTILINE)


#: The documented id of a ``bound-thought`` effect that the registry does not carry: the id is
#: read from the page, from the last line of the output block that follows the bash block.
PAGE_ID = "@page-id"


class Reason(Enum):
    """Why a line is expected to fail; the failure cannot be seeded away."""

    PLACEHOLDER_VALUE = "placeholder-value"
    NEEDS_EMBEDDING_PROVIDER = "needs-embedding-provider"
    ABSENT_PATH = "absent-path"
    DEMONSTRATED_FAILURE = "demonstrated-failure"


@dataclass(frozen=True)
class Row:
    """A line the page shows failing: its exit code and one complete output line.

    Attributes:
        line: The line's exact text.
        code: The expected exit code.
        output: One complete line the program must print (trailing whitespace ignored).
        reason: Why it cannot be seeded away.

    """

    line: str
    code: int
    output: str
    reason: Reason


@dataclass(frozen=True)
class Effect:
    """One effect checked right after a line, from the state a recorder saved there.

    Attributes:
        line: The line's exact text.
        kind: ``info``, ``verify``, ``snapshot``, ``export``, ``restore``, ``migrate``,
            ``gc``, ``gc-refused``, ``filtered-recall``, ``remember``, ``bound-thought`` or
            ``bound-edge``.
        dbs: The databases to dump, relative to the sandbox.
        files: The snapshot or export file to read; it is removed before the line runs.
        arg: What the kind needs: an expected text, a status filter or the documented ids. For
            ``bound-thought`` the first item may be ``PAGE_ID``: the id the page shows in the
            output block that follows the bash block, read when the run is checked.

    """

    line: str
    kind: str
    dbs: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    arg: tuple[str, ...] = ()


@dataclass(frozen=True)
class BlockSpec:
    """The registry row of one bash block.

    Attributes:
        rel: The page, relative to the repository root.
        anchor: A unique substring of the block's body.
        digest: The block's ``block_digest``; a moved digest fails the block.
        start: ``template``, ``empty`` or ``chain`` (the end state of ``chain_from``).
        chain_from: ``(rel, anchor)`` of the earlier block this one starts from.
        snapshots: Supply the prebuilt snapshot files (the block reads one as input).
        variants: Variant file to put in place of a database, by destination.
        services_config: Use the ``engrava.yaml`` that has a ``services`` section.
        seeds: Extra thoughts, with caller-chosen ids.
        setup: Commands (``engrava`` arguments) run in the sandbox before the block.
        rows: The lines that are expected to fail.
        effects: The effects checked after a line.

    """

    rel: str
    anchor: str
    digest: str
    start: str = "template"
    chain_from: tuple[str, str] | None = None
    snapshots: bool = False
    variants: tuple[tuple[str, str], ...] = ()
    services_config: bool = False
    seeds: tuple[Seed, ...] = ()
    setup: tuple[tuple[str, ...], ...] = ()
    rows: tuple[Row, ...] = ()
    effects: tuple[Effect, ...] = ()


def line_index(texts: Sequence[str], line: str, label: str) -> int:
    """Return the position of a registry line among a block's lines (it must be unique)."""
    positions = [i for i, text in enumerate(texts) if text == line]
    if len(positions) != 1:
        message = (
            f"{label}: the registered line {line!r} matches {len(positions)} lines of the "
            "block (want exactly 1)"
        )
        raise AssertionError(message)
    return positions[0]


def effect_line(effect: Effect, texts: Sequence[str], label: str) -> int:
    """Return the index of the line an effect is checked right after."""
    return line_index(texts, effect.line, label)


def recorders_for(spec: BlockSpec, texts: Sequence[str], label: str) -> list[Recorder]:
    """Build the recorders a block's effects need, in the order they run.

    A refused ``gc`` gets two: one before the line, to read the stamped version it started
    with, and one after it.
    """
    recorders: list[Recorder] = []
    for effect in spec.effects:
        line = effect_line(effect, texts, label)
        if effect.kind == "gc-refused":
            recorders.append(Recorder(line, effect.kind, dbs=effect.dbs, when="before"))
        recorders.append(
            Recorder(
                line,
                effect.kind,
                dbs=effect.dbs,
                files=effect.files,
                clear_before=effect.files if effect.kind in {"snapshot", "export"} else (),
                always=effect.kind == "gc-refused",
            )
        )
    return sorted(recorders, key=lambda recorder: (recorder.line, recorder.when != "before"))


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------


def _output_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.splitlines()]


def check_outcomes(label: str, run: BlockRun, rows: Sequence[Row]) -> None:
    """Every line succeeds unless a row says otherwise, and each row holds for its own line.

    Raises:
        AssertionError: Naming the block and the line, for an unregistered failing line, a
            row whose line succeeds, fails with another code or does not print its output
            line, and a row whose line no longer exists.

    """
    assert run.expected_lines in {-1, len(run.lines)}, (
        f"{label}: the block stopped after line {len(run.lines)} ({run.lines[-1].text!r}, exit "
        f"{run.lines[-1].exit_code}); the other {run.expected_lines - len(run.lines)} lines "
        "did not run"
    )
    for result in run.lines:
        for refusal in (_network_guard.GUARD_MESSAGE, _network_guard.AUDIT_MESSAGE):
            assert refusal not in result.output, (
                f"{label}: line {result.text!r} was stopped by a runtime guard, which is a "
                f"safety net and never an outcome: {run.unmap(result.output)!r}"
            )
    by_line = {row.line: row for row in rows}
    seen: set[str] = set()
    for result in run.lines:
        row = by_line.get(result.text)
        if row is None:
            assert result.exit_code == 0, (
                f"{label}: unregistered failing line {result.text!r} exited "
                f"{result.exit_code}: {run.unmap(result.output)!r}"
            )
            continue
        seen.add(result.text)
        assert result.exit_code != 0, (
            f"{label}: the registered failure {result.text!r} succeeded (exit 0)"
        )
        assert result.exit_code == row.code, (
            f"{label}: line {result.text!r} exited {result.exit_code}, the row says {row.code}"
        )
        printed = _output_lines(run.unmap(result.output))
        assert row.output.rstrip() in printed, (
            f"{label}: line {result.text!r} did not print the registered line "
            f"{row.output!r}; it printed {printed!r}"
        )
    missing = [row.line for row in rows if row.line not in seen]
    assert not missing, f"{label}: registered rows for lines that no longer exist: {missing!r}"


# ---------------------------------------------------------------------------
# The page's own numbers
# ---------------------------------------------------------------------------

_COMMENT_VERSIONS_RE = re.compile(
    r"^# Metrics schema version: (\d+) \(database schema version: (\d+)\)$", re.MULTILINE
)


def check_info_comment(body: str) -> None:
    """The version numbers in the page's ``info`` example equal the build's constants.

    Raises:
        AssertionError: When the comment is missing, or either number is stale.

    """
    match = _COMMENT_VERSIONS_RE.search(body)
    assert match is not None, "the info example has no 'Metrics schema version' comment"
    published = (int(match.group(1)), int(match.group(2)))
    current = (METRICS_SCHEMA_VERSION, CORE_SCHEMA_HEAD_VERSION)
    assert published == current, (
        f"the info example shows (metrics, database) schema versions {published}, "
        f"this build prints {current}"
    )


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------


def _database(state: dict[str, Any], rel: str, label: str) -> dict[str, Any]:
    database: dict[str, Any] = state["dbs"][rel]
    assert database.get("exists"), f"{label}: the database {rel} does not exist"
    assert "error" not in database, f"{label}: {rel} could not be read: {database['error']}"
    return database


def _thought_ids(database: dict[str, Any]) -> set[str]:
    return {row[0] for row in database["thoughts"]}


def _counts(database: dict[str, Any]) -> tuple[int, dict[str, int]]:
    by_type: dict[str, int] = {}
    for row in database["thoughts"]:
        by_type[row[1]] = by_type.get(row[1], 0) + 1
    return len(database["thoughts"]), by_type


def _check_info(
    label: str, output: str, state: dict[str, Any], effect: Effect, sandbox: Sandbox
) -> None:
    """The fixture-derived fields of ``info``: path, both versions, count and type split."""
    relative = effect.dbs[0]
    database = _database(state, relative, label)
    expected_path = str(sandbox.path / relative)
    count, by_type = _counts(database)
    if "--format json" in effect.line:
        payload = json.loads(output)
        printed_path = payload["db_path"]
        printed_versions = (payload["metrics_schema_version"], payload["database_schema_version"])
        printed_count = payload["thoughts"]["total"]
        printed_split = payload["thoughts"]["by_type"]
    else:
        path_match = _INFO_DATABASE_RE.search(output)
        versions_match = _INFO_VERSIONS_RE.search(output)
        thoughts_match = _INFO_THOUGHTS_RE.search(output)
        assert path_match, f"{label}: info prints no database line: {output!r}"
        assert versions_match, f"{label}: info prints no version line: {output!r}"
        assert thoughts_match, f"{label}: info prints no thought count: {output!r}"
        printed_path = path_match.group(1)
        printed_versions = (int(versions_match.group(1)), int(versions_match.group(2)))
        printed_count = int(thoughts_match.group(1))
        printed_split = ast.literal_eval(thoughts_match.group(2))
    assert printed_path == expected_path, (
        f"{label}: info names {printed_path!r}, the fixture's file is {expected_path!r}"
    )
    assert printed_versions == (METRICS_SCHEMA_VERSION, CORE_SCHEMA_HEAD_VERSION), (
        f"{label}: info prints versions {printed_versions}, the build has "
        f"{(METRICS_SCHEMA_VERSION, CORE_SCHEMA_HEAD_VERSION)}"
    )
    assert printed_count == count, (
        f"{label}: info counts {printed_count} thoughts, the file has {count}"
    )
    assert printed_split == by_type, f"{label}: info splits {printed_split}, the file has {by_type}"
    if len(effect.dbs) > 1:
        other = _database(state, effect.dbs[1], label)
        assert _counts(other) == (count, by_type), (
            f"{label}: the counts of {relative} differ from those of {effect.dbs[1]}"
        )


def _check_verify(label: str, output: str, state: dict[str, Any], effect: Effect) -> None:
    """Validity, and the number of entries checked equal to the fixture's journal rows."""
    database = _database(state, effect.dbs[0], label)
    journal_rows = database["journal_entries"][0][0]
    assert journal_rows > 0, f"{label}: the fixture's journal is empty, verify would check nothing"
    if "--format json" in effect.line:
        payload = json.loads(output)
        assert payload["valid"] is True, f"{label}: verify reports the journal invalid: {payload}"
        assert payload["entries_checked"] == journal_rows, (
            f"{label}: verify checked {payload['entries_checked']} entries, the journal has "
            f"{journal_rows}"
        )
        return
    match = _VERIFY_RE.search(output)
    assert match, f"{label}: verify did not report a valid journal: {output!r}"
    assert int(match.group(1)) == journal_rows, (
        f"{label}: verify checked {match.group(1)} entries, the journal has {journal_rows}"
    )


def _check_written_file(label: str, state: dict[str, Any], effect: Effect) -> None:
    """A snapshot or export file exists and holds exactly the source ids its filter selects."""
    source = _database(state, effect.dbs[0], label)
    written = state["files"][effect.files[0]]
    assert written["exists"], f"{label}: {effect.files[0]} was not written"
    status = effect.arg[0] if effect.arg else None
    expected = {row[0] for row in source["thoughts"] if status is None or row[2] == status}
    assert expected, f"{label}: the fixture selects no thoughts for the filter {status!r}"
    assert set(written["thought_ids"]) == expected, (
        f"{label}: {effect.files[0]} holds {sorted(written['thought_ids'])}, the source's "
        f"selected ids are {sorted(expected)}"
    )


def _check_restore(label: str, state: dict[str, Any], effect: Effect) -> None:
    """Right after a restore into a new target, its thought ids equal the snapshot's."""
    target = _database(state, effect.dbs[0], label)
    snapshot = state["files"][effect.files[0]]
    assert snapshot["exists"], f"{label}: the snapshot {effect.files[0]} is missing"
    assert _thought_ids(target) == set(snapshot["thought_ids"]), (
        f"{label}: {effect.dbs[0]} holds {sorted(_thought_ids(target))}, the snapshot holds "
        f"{sorted(snapshot['thought_ids'])}"
    )


def check_migrate_version(label: str, state: dict[str, Any], effect: Effect) -> None:
    """After migrating an older store, the head version is stamped."""
    database = _database(state, effect.dbs[0], label)
    assert database["user_version"] == CORE_SCHEMA_HEAD_VERSION, (
        f"{label}: user_version is {database['user_version']}, "
        f"the head is {CORE_SCHEMA_HEAD_VERSION}"
    )


def check_migrate_orphan(label: str, state: dict[str, Any], effect: Effect) -> None:
    """After migrating an older store, the orphan ``embedding`` row is gone."""
    database = _database(state, effect.dbs[0], label)
    assert database["orphan_embeddings"][0][0] == 0, (
        f"{label}: the orphan embedding row survived the migration"
    )


def _check_migrate(label: str, state: dict[str, Any], effect: Effect) -> None:
    check_migrate_version(label, state, effect)
    check_migrate_orphan(label, state, effect)


def _check_gc(label: str, state: dict[str, Any], effect: Effect) -> None:
    """The archived thought is gone and the active ones remain."""
    ids = _thought_ids(_database(state, effect.dbs[0], label))
    assert ARCHIVED_ID not in ids, f"{label}: the archived thought survived gc: {sorted(ids)}"
    assert set(ACTIVE_IDS) <= ids, f"{label}: gc removed an active thought: {sorted(ids)}"


def _check_gc_output(label: str, output: str) -> None:
    """The first collecting ``gc`` of a block reports the one archived thought it collected."""
    assert f"Collected {ARCHIVED_COUNT} archived thoughts." in output.splitlines(), (
        f"{label}: gc did not report collecting the fixture's archived thought: {output!r}"
    )


def _check_gc_refused(
    label: str, before: dict[str, Any] | None, state: dict[str, Any], effect: Effect
) -> None:
    """A refused ``gc`` leaves the archived thought and the stamped version as they were.

    The version after the line is compared with the version the database had before it.
    """
    assert before is not None, f"{label}: no state was recorded before the refused gc"
    start = _database(before, effect.dbs[0], label)
    database = _database(state, effect.dbs[0], label)
    assert start["user_version"] != CORE_SCHEMA_HEAD_VERSION, (
        f"{label}: the refusal fixture is not below the head version"
    )
    assert ARCHIVED_ID in _thought_ids(database), f"{label}: the refused gc deleted a thought"
    assert database["user_version"] == start["user_version"], (
        f"{label}: the refused gc changed the stamped version from {start['user_version']} "
        f"to {database['user_version']}"
    )


def _check_filtered_recall(label: str, output: str, state: dict[str, Any], effect: Effect) -> None:
    """The output holds the tagged thought and not the untagged one that matches the text."""
    database = _database(state, effect.dbs[0], label)
    tagged = [row[0] for row in database["thoughts"] if row[3] == effect.arg[0]]
    assert len(tagged) == 1, f"{label}: expected one thought with the text {effect.arg[0]!r}"
    untagged = effect.arg[1]
    assert untagged in _thought_ids(database), f"{label}: the untagged thought is not seeded"
    assert tagged[0] in output, f"{label}: the filtered recall does not list the tagged thought"
    assert untagged not in output, f"{label}: the filtered recall lists the untagged thought"


def _check_remember(label: str, output: str, state: dict[str, Any], effect: Effect) -> None:
    """The printed id is a thought with the given text."""
    printed = output.strip().splitlines()[-1].strip()
    contents = {row[0]: row[3] for row in _database(state, effect.dbs[0], label)["thoughts"]}
    assert printed in contents, f"{label}: the printed id {printed!r} is not a thought"
    assert contents[printed].strip() == effect.arg[0], (
        f"{label}: the printed id has the text {contents[printed]!r}, not {effect.arg[0]!r}"
    )


def _bound(where: str, bindings: Bindings | None, documented: str) -> str:
    """Return the actual id a documented UUID is bound to."""
    actual = None if bindings is None else bindings.forward.get(documented)
    assert actual is not None, f"{where}: the documented id {documented} was never bound"
    return actual


def _check_bound_thought(
    where: str, state: dict[str, Any], effect: Effect, bindings: Bindings | None, output: str
) -> None:
    """The id bound to a documented UUID is a thought with the documented content.

    With ``PAGE_ID`` as the documented id, the id is the one this very line printed (the last
    line of its output), which must have been bound to the id on the page's output block.
    """
    if effect.arg[0] == PAGE_ID:
        actual = output.rstrip("\n").rsplit("\n", 1)[-1]
        assert bindings is not None, f"{where}: no bindings were made for the page's id"
        assert actual in bindings.backward, (
            f"{where}: the printed id {actual!r} was never bound to an id on the page"
        )
    else:
        actual = _bound(where, bindings, effect.arg[0])
    contents = {row[0]: row[3] for row in _database(state, effect.dbs[0], where)["thoughts"]}
    assert actual in contents, f"{where}: id lookup: {actual} is not a thought of the database"
    assert contents[actual] == effect.arg[1], (
        f"{where}: id lookup: {actual} has the content {contents[actual]!r}, "
        f"the page says {effect.arg[1]!r}"
    )


def _check_bound_edge(
    where: str, state: dict[str, Any], effect: Effect, bindings: Bindings | None
) -> None:
    """The id bound to a documented UUID is an edge of the documented endpoints, type and weight."""
    actual = _bound(where, bindings, effect.arg[0])
    source = _bound(where, bindings, effect.arg[1])
    target = _bound(where, bindings, effect.arg[2])
    edges = {row[0]: row for row in _database(state, effect.dbs[0], where)["edges"]}
    assert actual in edges, f"{where}: id lookup: {actual} is not an edge of the database"
    _, from_id, to_id, edge_type, weight = edges[actual]
    assert (from_id, to_id) == (source, target), (
        f"{where}: id lookup: the edge runs {from_id} -> {to_id}, "
        f"the page links {source} -> {target}"
    )
    assert edge_type == effect.arg[3], (
        f"{where}: id lookup: the edge has the type {edge_type}, the page says {effect.arg[3]}"
    )
    assert weight == float(effect.arg[4]), (
        f"{where}: id lookup: the edge has the weight {weight}, the page says {effect.arg[4]}"
    )


def check_effect(
    label: str,
    run: BlockRun,
    effect: Effect,
    index: int,
    bindings: Bindings | None = None,
) -> None:
    """Check one effect against the state recorded right after its line.

    Args:
        label: The block's location.
        run: The finished run.
        effect: The registered effect.
        index: The line's index.
        bindings: The transcript's bindings, for the kinds that look a bound id up.

    """
    state = run.states.get(index)
    assert state is not None, f"{label}: no state was recorded after line {effect.line!r}"
    output = run.lines[index].output
    where = f"{label}: {effect.line!r}"
    kind = effect.kind
    if kind == "info":
        _check_info(where, output, state, effect, run.sandbox)
    elif kind == "verify":
        _check_verify(where, output, state, effect)
    elif kind == "filtered-recall":
        _check_filtered_recall(where, output, state, effect)
    elif kind == "remember":
        _check_remember(where, output, state, effect)
    elif kind == "bound-thought":
        _check_bound_thought(where, state, effect, bindings, output)
    elif kind == "bound-edge":
        _check_bound_edge(where, state, effect, bindings)
    elif kind == "gc-refused":
        _check_gc_refused(where, run.states_before.get(index), state, effect)
    else:
        _check_state_only(where, state, effect)
    if kind == "gc":
        _check_gc_output(where, output)


def _check_state_only(where: str, state: dict[str, Any], effect: Effect) -> None:
    """The kinds that read nothing but the recorded state."""
    checks = {
        "snapshot": _check_written_file,
        "export": _check_written_file,
        "restore": _check_restore,
        "migrate": _check_migrate,
        "gc": _check_gc,
    }
    check = checks.get(effect.kind)
    assert check is not None, f"{where}: unknown effect kind {effect.kind!r}"
    check(where, state, effect)


def check_effects(
    label: str,
    run: BlockRun,
    spec: BlockSpec,
    texts: Sequence[str],
    bindings: Bindings | None = None,
) -> None:
    """Check every registered effect of a block, and that the recorders ran as registered.

    The recorders must have run at exactly the registered lines, in order. The log holds the
    line each recorder was told it ran at, which the script names itself just before the line
    runs, not the line the registry configured.
    """
    expected = [(r.line, log_name(r)) for r in recorders_for(spec, texts, label)]
    assert run.recorder_log == expected, (
        f"{label}: the recorders ran at {run.recorder_log!r}, the registry names {expected!r}"
    )
    for effect in spec.effects:
        check_effect(label, run, effect, effect_line(effect, texts, label), bindings)


def template_ids() -> set[str]:
    """The ids of the three thoughts a template database holds."""
    return {thought_id for thought_id, *_ in TEMPLATE_THOUGHTS}
