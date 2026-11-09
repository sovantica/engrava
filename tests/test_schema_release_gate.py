"""Tests for the schema-version release gate.

Most cases drive the pure logic functions directly with crafted values —
no git needed. The ``TestFailabilityOnRealHistory`` class is the exception:
it runs the gate against this repository's own tags, because a check like
this is only worth anything once it has actually been seen red as well as
green (see the module docstring in ``check_schema_release_gate.py``).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

from engrava.infrastructure.sqlite.core.schema_constants import CORE_SCHEMA_HEAD_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_schema_release_gate.py"


@pytest.fixture
def gate_module() -> object:
    """Load ``scripts/check_schema_release_gate.py`` as a module for direct testing."""
    spec = importlib.util.spec_from_file_location("check_schema_release_gate", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        msg = f"could not load schema release gate module from {SCRIPT_PATH}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tag_exists(tag: str) -> bool:
    completed = subprocess.run(  # noqa: S603
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"],  # noqa: S607
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


REQUIRES_V0_6_0_AND_V0_7_0 = pytest.mark.skipif(
    not (_tag_exists("v0.6.0") and _tag_exists("v0.7.0")),
    reason="requires the v0.6.0 and v0.7.0 tags to be present in this checkout",
)


class TestIsPatchOnlyBump:
    def test_patch_only(self, gate_module: object) -> None:
        assert gate_module.is_patch_only_bump("0.6.0", "0.6.1") is True  # type: ignore[attr-defined]

    def test_minor_bump_is_not_patch_only(self, gate_module: object) -> None:
        assert gate_module.is_patch_only_bump("0.6.0", "0.7.0") is False  # type: ignore[attr-defined]

    def test_major_bump_is_not_patch_only(self, gate_module: object) -> None:
        assert gate_module.is_patch_only_bump("0.6.0", "1.0.0") is False  # type: ignore[attr-defined]

    def test_unchanged_version_is_not_patch_only(self, gate_module: object) -> None:
        assert gate_module.is_patch_only_bump("0.6.0", "0.6.0") is False  # type: ignore[attr-defined]


class TestParseVersion:
    def test_parses_bare_semver(self, gate_module: object) -> None:
        assert gate_module.parse_version("1.2.3") == (1, 2, 3)  # type: ignore[attr-defined]

    def test_rejects_a_leading_v(self, gate_module: object) -> None:
        with pytest.raises(gate_module.GateInputError):  # type: ignore[attr-defined]
            gate_module.parse_version("v1.2.3")  # type: ignore[attr-defined]

    def test_rejects_a_prerelease_suffix(self, gate_module: object) -> None:
        with pytest.raises(gate_module.GateInputError):  # type: ignore[attr-defined]
            gate_module.parse_version("1.2.3-rc.1")  # type: ignore[attr-defined]


class TestSchemaMoved:
    def test_unchanged_sql_and_no_old_constant_is_not_moved(self, gate_module: object) -> None:
        moved = gate_module.schema_moved(  # type: ignore[attr-defined]
            old_sql=20,
            new_sql=20,
            old_constant=None,
            new_constant=20,
        )
        assert moved is False

    def test_changed_sql_is_moved_even_without_an_old_constant(self, gate_module: object) -> None:
        moved = gate_module.schema_moved(  # type: ignore[attr-defined]
            old_sql=18,
            new_sql=20,
            old_constant=None,
            new_constant=20,
        )
        assert moved is True

    def test_changed_constant_is_moved_even_if_sql_somehow_agreed(
        self, gate_module: object
    ) -> None:
        """Either stamp moving is enough -- neither one is trusted alone."""
        moved = gate_module.schema_moved(  # type: ignore[attr-defined]
            old_sql=20,
            new_sql=20,
            old_constant=19,
            new_constant=20,
        )
        assert moved is True


class TestRunGateWithStubbedReads:
    """Drive run_gate() with monkeypatched stamp readers -- no git involved.

    Covers the integrity paths that real history cannot exercise: a
    candidate release missing the constant entirely, and a candidate
    release whose two stamps contradict each other.
    """

    def test_new_ref_missing_the_constant_fails_closed_instead_of_falling_back_to_sql(
        self, monkeypatch: pytest.MonkeyPatch, gate_module: object
    ) -> None:
        """The candidate release must define the constant; the SQL stamp alone is not enough.

        Here the SQL stamp has not moved and the bump is a patch, which a
        fall-back to the SQL stamp would let through. The gate refuses to judge
        instead, so a refactor that moves the constant cannot silently make the
        gate read one stamp fewer.
        """
        monkeypatch.setattr(gate_module, "read_sql_stamp", lambda _ref: 20)  # type: ignore[attr-defined]
        monkeypatch.setattr(  # type: ignore[attr-defined]
            gate_module, "read_core_constant", lambda _ref: None
        )
        with pytest.raises(gate_module.GateInputError, match="CORE_SCHEMA_HEAD_VERSION"):  # type: ignore[attr-defined]
            gate_module.run_gate(  # type: ignore[attr-defined]
                old_tag="v0.6.0",
                new_version="0.6.1",
                new_ref="deadbeef",
            )

    def test_old_tag_missing_the_constant_is_still_judged_on_the_sql_stamp(
        self, monkeypatch: pytest.MonkeyPatch, gate_module: object
    ) -> None:
        """Tags from before the constant existed stay comparable: that side is best-effort."""
        sql_by_ref = {"v0.6.0": 18, "deadbeef": 20}
        constant_by_ref = {"v0.6.0": None, "deadbeef": 20}
        monkeypatch.setattr(  # type: ignore[attr-defined]
            gate_module, "read_sql_stamp", lambda ref: sql_by_ref[ref]
        )
        monkeypatch.setattr(  # type: ignore[attr-defined]
            gate_module, "read_core_constant", lambda ref: constant_by_ref[ref]
        )
        passed, messages = gate_module.run_gate(  # type: ignore[attr-defined]
            old_tag="v0.6.0",
            new_version="0.6.1",
            new_ref="deadbeef",
        )
        assert passed is False
        assert any(line.startswith("FAIL") for line in messages)

    def test_disagreeing_stamps_at_candidate_release_fails(
        self, monkeypatch: pytest.MonkeyPatch, gate_module: object
    ) -> None:
        sql_by_ref = {"v0.6.0": 20, "deadbeef": 21}
        constant_by_ref = {"v0.6.0": 20, "deadbeef": 20}
        monkeypatch.setattr(  # type: ignore[attr-defined]
            gate_module, "read_sql_stamp", lambda ref: sql_by_ref[ref]
        )
        monkeypatch.setattr(  # type: ignore[attr-defined]
            gate_module, "read_core_constant", lambda ref: constant_by_ref[ref]
        )
        passed, messages = gate_module.run_gate(  # type: ignore[attr-defined]
            old_tag="v0.6.0",
            new_version="0.6.1",
            new_ref="deadbeef",
        )
        assert passed is False
        assert any("stamps disagree" in line for line in messages)

    def test_patch_bump_with_no_schema_move_passes(
        self, monkeypatch: pytest.MonkeyPatch, gate_module: object
    ) -> None:
        monkeypatch.setattr(gate_module, "read_sql_stamp", lambda _ref: 20)  # type: ignore[attr-defined]
        monkeypatch.setattr(  # type: ignore[attr-defined]
            gate_module, "read_core_constant", lambda _ref: 20
        )
        passed, messages = gate_module.run_gate(  # type: ignore[attr-defined]
            old_tag="v0.6.0",
            new_version="0.6.1",
            new_ref="deadbeef",
        )
        assert passed is True
        assert any(line.startswith("PASS") for line in messages)


@REQUIRES_V0_6_0_AND_V0_7_0
class TestFailabilityOnRealHistory:
    """The acceptance bar this gate exists to meet: seen both green and red.

    v0.6.0 -> v0.7.0 is real, published history in which the core schema
    version moved (20 -> 21) across a minor bump -- that must pass. v0.6.0
    predates CORE_SCHEMA_HEAD_VERSION, so the old side is judged on the SQL
    stamp alone; v0.7.0 defines the constant in ``engrava_core.py``, where the
    reader still finds it.

    The failing case reuses that exact same schema move but relabels it
    with a synthetic patch-only version pair, since no real release has
    ever actually broken this rule.
    """

    def test_a_real_minor_release_that_moved_the_schema_passes(self, gate_module: object) -> None:
        passed, messages = gate_module.run_gate(  # type: ignore[attr-defined]
            old_tag="v0.6.0",
            new_version="0.7.0",
            new_ref="v0.7.0",
        )
        assert passed is True, messages
        assert any(line.startswith("PASS") for line in messages)

    def test_a_synthetic_patch_relabelling_of_the_same_move_fails(
        self, gate_module: object
    ) -> None:
        passed, messages = gate_module.run_gate(  # type: ignore[attr-defined]
            old_tag="v0.6.0",
            new_version="0.6.1",
            new_ref="v0.7.0",
        )
        assert passed is False, messages
        assert any(line.startswith("FAIL") for line in messages)

    def test_a_candidate_from_before_the_constant_existed_fails_closed(
        self, gate_module: object
    ) -> None:
        """v0.6.0 has no constant anywhere: as a candidate it cannot be judged."""
        with pytest.raises(gate_module.GateInputError, match="CORE_SCHEMA_HEAD_VERSION"):  # type: ignore[attr-defined]
            gate_module.run_gate(  # type: ignore[attr-defined]
                old_tag="v0.5.0",
                new_version="0.6.0",
                new_ref="v0.6.0",
            )


class TestThisTree:
    """The gate reads this tree's own stamps, where this tree defines them."""

    @pytest.fixture(autouse=True)
    def _requires_a_commit(self) -> None:
        resolved = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],  # noqa: S607
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if resolved.returncode != 0:
            pytest.skip("requires a git checkout with a commit")

    def test_the_constant_is_found_in_schema_constants_and_is_22(self, gate_module: object) -> None:
        found = gate_module.read_core_constant("HEAD")  # type: ignore[attr-defined]

        assert found == CORE_SCHEMA_HEAD_VERSION
        assert found == 22

    def test_the_two_stamps_agree_on_this_tree(self, gate_module: object) -> None:
        assert gate_module.read_core_constant("HEAD") == gate_module.read_sql_stamp("HEAD")  # type: ignore[attr-defined]

    def test_the_constant_is_required_here(self, gate_module: object) -> None:
        assert gate_module.require_core_constant("HEAD") == 22  # type: ignore[attr-defined]


_CONSTANT_22 = "CORE_SCHEMA_HEAD_VERSION = 22\n"
_CONSTANT_21 = "CORE_SCHEMA_HEAD_VERSION = 21\n"
_STAMP_22 = "PRAGMA user_version = 22;\n"
_STAMP_21 = "PRAGMA user_version = 21;\n"
#: What ``engrava_core.py`` holds: the name is imported, not defined.
_CORE_IMPORTING_THE_NAME = (
    "from engrava.infrastructure.sqlite.core.schema_constants import (\n"
    "    CORE_SCHEMA_HEAD_VERSION as CORE_SCHEMA_HEAD_VERSION,\n"
    ")\n"
)


class TestTheConstantIsReadWhereItIsDefined:
    """Real git trees, built in a temporary repository, for every place the constant can be."""

    @staticmethod
    def _git(repo: Path, *args: str) -> None:
        subprocess.run(  # noqa: S603
            ["git", "-c", "user.name=gate", "-c", "user.email=gate@example.invalid", *args],  # noqa: S607
            cwd=repo,
            check=True,
            capture_output=True,
            env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull},
        )

    @classmethod
    def _commit(cls, repo: Path, files: dict[str, str | None], *, tag: str | None = None) -> None:
        """Write ``files`` (``None`` deletes), commit them, and optionally tag the commit."""
        for relative, text in files.items():
            path = repo / relative
            if text is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        cls._git(repo, "add", "-A")
        cls._git(repo, "commit", "-q", "--no-verify", "--allow-empty", "-m", "snapshot")
        if tag is not None:
            cls._git(repo, "tag", tag)

    @pytest.fixture
    def repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_module: object) -> Path:
        """An empty repository the gate reads instead of this one."""
        self._git(tmp_path, "init", "-q")
        monkeypatch.setattr(gate_module, "REPO_ROOT", tmp_path)  # type: ignore[attr-defined]
        return tmp_path

    def _paths(self, gate_module: object) -> tuple[str, str, str]:
        return (
            gate_module.SCHEMA_CONSTANTS_PATH,  # type: ignore[attr-defined]
            gate_module.ENGRAVA_CORE_PATH,  # type: ignore[attr-defined]
            gate_module.SCHEMA_SQL_PATH,  # type: ignore[attr-defined]
        )

    def test_the_constant_is_found_in_the_module_that_defines_it(
        self, repo: Path, gate_module: object
    ) -> None:
        constants, core, sql = self._paths(gate_module)
        self._commit(
            repo, {constants: _CONSTANT_22, core: _CORE_IMPORTING_THE_NAME, sql: _STAMP_22}
        )

        assert gate_module.read_core_constant("HEAD") == 22  # type: ignore[attr-defined]

    def test_an_import_of_the_name_is_not_a_definition(
        self, repo: Path, gate_module: object
    ) -> None:
        constants, core, sql = self._paths(gate_module)
        self._commit(
            repo, {constants: "OTHER = 1\n", core: _CORE_IMPORTING_THE_NAME, sql: _STAMP_22}
        )

        assert gate_module.read_core_constant("HEAD") is None  # type: ignore[attr-defined]

    def test_the_constant_is_read_from_engrava_core_when_schema_constants_lacks_it(
        self, repo: Path, gate_module: object
    ) -> None:
        _constants, core, sql = self._paths(gate_module)
        self._commit(repo, {core: _CONSTANT_21, sql: _STAMP_21})

        assert gate_module.read_core_constant("HEAD") == 21  # type: ignore[attr-defined]

    def test_a_ref_git_cannot_resolve_is_an_input_error_not_a_missing_constant(
        self, repo: Path, gate_module: object
    ) -> None:
        constants, _core, sql = self._paths(gate_module)
        self._commit(repo, {constants: _CONSTANT_22, sql: _STAMP_22})

        with pytest.raises(gate_module.GateInputError, match="cannot resolve"):  # type: ignore[attr-defined]
            gate_module.read_core_constant("no-such-ref")  # type: ignore[attr-defined]

    def _release(
        self,
        repo: Path,
        gate_module: object,
        *,
        old: dict[str, str | None],
        new: dict[str, str | None],
        version: str,
    ) -> int:
        """Commit ``old`` as v0.7.2 and ``new`` on top, then run the gate's own entry point."""
        self._commit(repo, old, tag="v0.7.2")
        self._commit(repo, new)
        return gate_module.main(  # type: ignore[attr-defined, no-any-return]
            ["--old-tag", "v0.7.2", "--new-version", version]
        )

    def test_a_minor_release_that_moved_the_schema_passes_when_the_constant_changes_files(
        self, repo: Path, gate_module: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        constants, core, sql = self._paths(gate_module)

        code = self._release(
            repo,
            gate_module,
            old={core: _CONSTANT_21, sql: _STAMP_21},
            new={constants: _CONSTANT_22, core: _CORE_IMPORTING_THE_NAME, sql: _STAMP_22},
            version="0.8.0",
        )

        out = capsys.readouterr().out
        assert code == 0, out
        assert "CORE_SCHEMA_HEAD_VERSION = 22" in out

    def test_a_candidate_where_the_constant_cannot_be_found_fails_with_a_message(
        self, repo: Path, gate_module: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A fall-back to the SQL stamp would pass this: nothing moved, and it is a patch."""
        constants, core, sql = self._paths(gate_module)

        code = self._release(
            repo,
            gate_module,
            old={core: _CONSTANT_21, sql: _STAMP_21},
            new={core: _CORE_IMPORTING_THE_NAME, sql: _STAMP_21},
            version="0.7.3",
        )

        captured = capsys.readouterr()
        assert code == 1
        assert "CORE_SCHEMA_HEAD_VERSION is not defined" in captured.err
        assert constants in captured.err
        assert "PASS" not in captured.out

    def test_a_constant_that_disagrees_with_the_sql_stamp_fails(
        self, repo: Path, gate_module: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        constants, core, sql = self._paths(gate_module)

        code = self._release(
            repo,
            gate_module,
            old={core: _CONSTANT_21, sql: _STAMP_21},
            new={constants: _CONSTANT_22, core: _CORE_IMPORTING_THE_NAME, sql: _STAMP_21},
            version="0.8.0",
        )

        out = capsys.readouterr().out
        assert code == 1
        assert "stamps disagree" in out
        assert "CORE_SCHEMA_HEAD_VERSION = 22" in out
        assert "user_version = 21" in out

    def test_a_patch_release_that_moved_the_schema_fails_when_the_constant_is_in_schema_constants(
        self, repo: Path, gate_module: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        constants, core, sql = self._paths(gate_module)

        code = self._release(
            repo,
            gate_module,
            old={core: _CONSTANT_21, sql: _STAMP_21},
            new={constants: _CONSTANT_22, core: _CORE_IMPORTING_THE_NAME, sql: _STAMP_22},
            version="0.7.3",
        )

        out = capsys.readouterr().out
        assert code == 1
        assert "patch-only bump" in out
