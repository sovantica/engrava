"""The publish gate's ``--run`` wrapper: capture, scan, then print only what is clean.

Each case runs a stand-in for a build with a sentinel behind ``&&`` that stands in
for publication. Every term is invented (see ``_publish_denylist_support``).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING

import pytest

from tests._publish_denylist_support import (
    CONTROL_DENYLIST,
    CONTROL_TERMS,
    DENYLIST,
    SCRIPT_PATH,
    SHORT_TERM,
    SINGLE_TERM,
    assert_no_fragment,
    assert_no_term,
    clean_environment,
    clean_repo,
    make_sdist,
    make_wheel,
    run_gate,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

SENTINEL = "SENTINEL_REACHED"
STAND_IN = textwrap.dedent(
    """
    import json, os, pathlib, shutil, sys
    spec = json.loads(sys.argv[1])
    for dest, value in spec["write"].items():
        target = pathlib.Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value, encoding="utf-8")
    for dest, source in spec["copy"].items():
        target = pathlib.Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for dest in spec["dirs"]:
        pathlib.Path(dest).mkdir(parents=True, exist_ok=True)
    for dest, target in spec["links"].items():
        link = pathlib.Path(dest)
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link)
    sys.stdout.write(spec["stdout"])
    sys.stderr.write(spec["stderr"])
    sys.exit(spec["status"])
    """
)


def stand_in(
    *,
    write: Mapping[str, str] | None = None,
    copy: Mapping[str, str] | None = None,
    links: Mapping[str, str] | None = None,
    dirs: Sequence[str] = (),
    stdout: str = "",
    stderr: str = "",
    status: int = 0,
) -> list[str]:
    """Return a command that creates files, prints, and exits with ``status``."""
    spec = {
        "write": dict(write or {}),
        "copy": dict(copy or {}),
        "links": dict(links or {}),
        "dirs": list(dirs),
        "stdout": stdout,
        "stderr": stderr,
        "status": status,
    }
    return [sys.executable, "-c", STAND_IN, json.dumps(spec)]


def wrapped(
    cwd: Path,
    command: list[str],
    denylist: str | None = DENYLIST,
    options: tuple[str, ...] = (),
) -> tuple[int, str, str]:
    """Run ``gate --run [options] -- command && echo SENTINEL`` and return code, stdout, stderr."""
    gate = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT_PATH))} --run "
    line = f"{gate}{shlex.join(options)} -- {shlex.join(command)} && echo {SENTINEL}"
    completed = subprocess.run(  # noqa: S603
        ["bash", "-c", line],  # noqa: S607
        cwd=cwd,
        env=clean_environment(denylist),
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return clean_repo(tmp_path / "repo")


class TestAGeneratedNameThatNothingTracked:
    def test_a_build_that_prints_a_generated_name_with_a_term_is_stopped(self, repo: Path) -> None:
        assert run_gate(["--tree"], repo).returncode == 0
        name = f"dist/pkg_{SINGLE_TERM}_data.txt"
        command = stand_in(write={name: "payload\n"}, stdout=f"building {name}\n")
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert SENTINEL not in out
        assert_no_term(out, err)
        lines = err.splitlines()
        assert "generated: dist/pkg_[***]_data.txt (name): term 2" in lines
        assert "output: stdout:1: term 2" in lines
        assert lines[-1].startswith("FAIL: 2 finding(s)")

    def test_the_raw_output_is_never_printed_on_a_hit(self, repo: Path) -> None:
        command = stand_in(stdout=f"line one\nuses {SINGLE_TERM}\n", stderr=f"warn {SHORT_TERM}\n")
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert out == ""
        assert err.splitlines()[:2] == ["output: stdout:2: term 2", "output: stderr:1: term 3"]
        assert "line one" not in err


class TestAFailedCommandWithCleanOutput:
    @pytest.mark.parametrize("status", [1, 2, 3, 77])
    def test_the_wrapper_fails_with_the_commands_status_and_prints_its_output(
        self, repo: Path, status: int
    ) -> None:
        code, out, err = wrapped(
            repo, stand_in(stdout="partial work\n", stderr="oops\n", status=status)
        )
        assert code == status
        assert SENTINEL not in out
        assert out == "partial work\n"
        assert err == f"oops\nthe wrapped command failed with status {status}\n"

    def test_a_command_killed_by_a_signal_fails_the_wrapper(self, repo: Path) -> None:
        kill = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
        code, out, _ = wrapped(repo, kill)
        assert code == 128 + 9
        assert SENTINEL not in out

    def test_a_command_that_does_not_exist_fails_the_wrapper(self, repo: Path) -> None:
        code, out, err = wrapped(repo, ["no-such-command-for-this-test"])
        assert code == 127
        assert SENTINEL not in out
        assert "was not found" in err

    def test_a_hit_wins_over_the_commands_failure(self, repo: Path) -> None:
        code, out, err = wrapped(repo, stand_in(stdout=f"{SINGLE_TERM}\n", status=5))
        assert code == 1
        assert SENTINEL not in out
        assert_no_term(out, err)


class TestACleanCommand:
    def test_its_output_is_printed_and_the_wrapper_exits_zero(self, repo: Path) -> None:
        code, out, err = wrapped(repo, stand_in(stdout="built it\n", stderr="a warning\n"))
        assert code == 0
        assert out == f"built it\n{SENTINEL}\n"
        assert err == "a warning\n"

    def test_clean_generated_files_do_not_stop_it(self, repo: Path) -> None:
        command = stand_in(write={"dist/pkg.txt": "x\n", "CHANGELOG.md": "# Changelog\n"})
        code, out, _ = wrapped(repo, command)
        assert code == 0
        assert SENTINEL in out

    def test_it_runs_from_the_directory_the_wrapper_was_started_in(self, repo: Path) -> None:
        marker = [sys.executable, "-c", "import os; print(os.path.basename(os.getcwd()))"]
        code, out, _ = wrapped(repo, marker)
        assert (code, out) == (0, f"repo\n{SENTINEL}\n")


class TestGeneratedTrees:
    @pytest.mark.parametrize(
        "relative",
        [
            "CHANGELOG.md",
            "dist/notes.txt",
            "build/lib/pkg/mod.py",
            "pkg.egg-info/PKG-INFO",
            "src/pkg.egg-info/SOURCES.txt",
        ],
    )
    def test_a_term_in_what_a_build_generated_is_found(self, repo: Path, relative: str) -> None:
        code, out, err = wrapped(repo, stand_in(write={relative: f"a\n{SINGLE_TERM}\n"}))
        assert code == 1
        assert SENTINEL not in out
        assert_no_term(out, err)
        assert err.splitlines()[0].endswith(":2: term 2")

    def test_a_term_in_a_wheel_member_in_dist_is_found(self, repo: Path, tmp_path: Path) -> None:
        wheel = make_wheel(tmp_path / "w.whl", {"pkg/mod.py": f"x = '{SINGLE_TERM}'\n"})
        command = stand_in(copy={"dist/pkg-1.0-py3-none-any.whl": str(wheel)})
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert SENTINEL not in out
        assert_no_term(out, err)
        assert err.splitlines()[0] == "wheel: dist/pkg-1.0-py3-none-any.whl!pkg/mod.py:1: term 2"

    def test_a_term_in_an_sdist_member_in_dist_is_found(self, repo: Path, tmp_path: Path) -> None:
        sdist = make_sdist(tmp_path / "s.tar.gz", {"pkg-1.0/mod.py": f"{SHORT_TERM} = 1\n"})
        code, out, err = wrapped(repo, stand_in(copy={"dist/pkg-1.0.tar.gz": str(sdist)}))
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == "sdist: dist/pkg-1.0.tar.gz!pkg-1.0/mod.py:1: term 3"

    def test_a_clean_wheel_and_sdist_pass(self, repo: Path, tmp_path: Path) -> None:
        wheel = make_wheel(tmp_path / "w.whl", {"pkg/mod.py": "x = 1\n"})
        sdist = make_sdist(tmp_path / "s.tar.gz", {"pkg-1.0/mod.py": "x = 1\n"})
        command = stand_in(
            copy={"dist/pkg-1.0-py3-none-any.whl": str(wheel), "dist/pkg-1.0.tar.gz": str(sdist)}
        )
        assert wrapped(repo, command)[0] == 0

    def test_a_file_left_over_in_dist_before_the_command_is_found_too(self, repo: Path) -> None:
        stale = repo / "dist"
        stale.mkdir()
        (stale / "old.txt").write_text(f"{SINGLE_TERM}\n", encoding="utf-8")
        code, out, _ = wrapped(repo, stand_in())
        assert code == 1
        assert SENTINEL not in out

    def test_a_dependency_tree_is_not_part_of_what_a_build_generated(self, repo: Path) -> None:
        command = stand_in(write={"node_modules/pkg/index.js": f"{SINGLE_TERM}\n"})
        assert wrapped(repo, command)[0] == 0


class TestDiscovery:
    def test_an_unreadable_ancestor_of_an_egg_info_tree_is_not_a_clean_scan(
        self, repo: Path
    ) -> None:
        if os.geteuid() == 0:
            pytest.skip("root can list a directory with mode 0")
        hidden = f"pkg_{SINGLE_TERM}"
        statements = [
            "import os, pathlib",
            f"p = pathlib.Path('{hidden}/x.egg-info')",
            "p.mkdir(parents=True)",
            "(p / 'PKG-INFO').write_text('x')",
            f"os.chmod('{hidden}', 0)",
        ]
        try:
            code, out, err = wrapped(repo, [sys.executable, "-c", "; ".join(statements)])
        finally:
            (repo / hidden).chmod(0o700)
        assert code == 2
        assert SENTINEL not in out
        assert "could not list a directory" in err
        assert "no verified scan" in err
        assert_no_term(out, err)

    @pytest.mark.parametrize(
        "relative",
        [
            "build/lib/pkg/venv/mod.py",
            "build/lib/pkg/node_modules/mod.js",
            "dist/venv/notes.txt",
            "pkg.egg-info/.git/notes.txt",
            "src/pkg.egg-info/node_modules/notes.txt",
        ],
    )
    def test_a_generated_tree_is_scanned_whatever_its_directories_are_called(
        self, repo: Path, relative: str
    ) -> None:
        code, out, err = wrapped(repo, stand_in(write={relative: f"{SINGLE_TERM}\n"}))
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0].endswith(":1: term 2")
        assert_no_term(out, err)


class TestEveryEntryNameIsScanned:
    """The name of an entry is checked whether or not anything is inside it."""

    @pytest.mark.parametrize(
        ("directory", "label"),
        [
            (f"{SINGLE_TERM}.egg-info", "[***].egg-info"),
            (f"src/pkg_{SINGLE_TERM}.egg-info", "src/pkg_[***].egg-info"),
            (f"build/lib/pkg/{SINGLE_TERM}", "build/lib/pkg/[***]"),
            (f"build/{SINGLE_TERM}", "build/[***]"),
            (f"dist/{SINGLE_TERM}", "dist/[***]"),
            (f"pkg.egg-info/{SINGLE_TERM}", "pkg.egg-info/[***]"),
            (f"{SINGLE_TERM}.egg-info/{SINGLE_TERM}", "[***].egg-info/[***]"),
        ],
    )
    def test_an_empty_generated_directory_named_with_a_term_is_found(
        self, repo: Path, directory: str, label: str
    ) -> None:
        code, out, err = wrapped(repo, stand_in(dirs=[directory]))
        assert code == 1
        assert SENTINEL not in out
        assert f"generated: {label} (name): term 2" in err.splitlines()
        assert_no_term(out, err)

    def test_the_roots_of_build_dist_and_an_egg_info_tree_are_checked_themselves(
        self, repo: Path
    ) -> None:
        command = stand_in(dirs=["build", "dist", "pkg.egg-info"])
        code, out, err = wrapped(repo, command, denylist="build\ndist\npkg")
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[:3] == [
            "generated: [***].egg-info (name): term 3",
            "generated: [***] (name): term 1",
            "generated: [***] (name): term 2",
        ]

    def test_an_empty_generated_directory_with_a_clean_name_passes(self, repo: Path) -> None:
        command = stand_in(dirs=["build", "dist", "pkg.egg-info", "build/lib/empty"])
        assert wrapped(repo, command)[0] == 0

    def test_a_link_to_an_empty_directory_has_its_own_name_checked(self, repo: Path) -> None:
        command = stand_in(dirs=["empty"], links={f"{SINGLE_TERM}.egg-info": "empty"})
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert "generated: [***].egg-info (name): term 2" in err.splitlines()
        assert_no_term(out, err)


class TestGeneratedLinks:
    """A link in generated output is never skipped: its name and its target text are checked."""

    def test_a_dangling_link_whose_name_holds_a_term_is_found(self, repo: Path) -> None:
        command = stand_in(links={f"pkg_{SINGLE_TERM}.egg-info": "missing-target"})
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == "generated: pkg_[***].egg-info (name): term 2"
        assert_no_term(out, err)

    def test_a_dangling_link_whose_target_text_holds_a_term_is_found(self, repo: Path) -> None:
        command = stand_in(links={"pkg.egg-info": f"gone/{SINGLE_TERM}"})
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == "generated: pkg.egg-info:1: term 2"
        assert_no_term(out, err)

    def test_a_dangling_link_with_a_clean_name_and_target_is_clean(self, repo: Path) -> None:
        code, out, err = wrapped(repo, stand_in(links={"pkg.egg-info": "missing-target"}))
        assert (code, err) == (0, "")
        assert SENTINEL in out

    @pytest.mark.parametrize("tree", ["dist", "build"])
    def test_a_dangling_link_in_place_of_a_named_tree_is_checked_too(
        self, repo: Path, tree: str
    ) -> None:
        clean = wrapped(repo, stand_in(links={tree: "missing-target"}))
        assert clean[0] == 0
        (repo / tree).unlink()
        dirty = wrapped(repo, stand_in(links={tree: f"gone/{SINGLE_TERM}"}))
        assert dirty[0] == 1
        assert SENTINEL not in dirty[1]
        assert_no_term(dirty[1], dirty[2])

    def test_a_link_to_a_directory_is_followed_at_the_top_of_a_generated_tree(
        self, repo: Path
    ) -> None:
        command = stand_in(
            write={"meta/PKG-INFO": f"a\n{SINGLE_TERM}\n"}, links={"pkg.egg-info": "meta"}
        )
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert SENTINEL not in out
        assert "generated: pkg.egg-info/PKG-INFO:2: term 2" in err.splitlines()
        assert_no_term(out, err)

    @pytest.mark.parametrize(
        "link",
        ["dist/notes.txt", "build/lib/pkg/data", "pkg.egg-info/SOURCES.txt"],
    )
    def test_a_link_inside_a_generated_tree_has_its_target_text_checked(
        self, repo: Path, link: str
    ) -> None:
        code, out, err = wrapped(repo, stand_in(links={link: f"gone/{SINGLE_TERM}"}))
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0].endswith(":1: term 2")
        assert_no_term(out, err)

    def test_a_link_to_a_directory_inside_a_generated_tree_has_its_target_text_checked(
        self, repo: Path
    ) -> None:
        command = stand_in(
            write={f"elsewhere/{SINGLE_TERM}/a.txt": "x\n"},
            links={"dist/linked": f"../elsewhere/{SINGLE_TERM}"},
        )
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert "generated: dist/linked:1: term 2" in err.splitlines()
        assert_no_term(out, err)

    def test_a_changelog_that_is_a_link_is_read_through_the_link(self, repo: Path) -> None:
        command = stand_in(
            write={"notes/real.md": f"x\n{SINGLE_TERM}\n"}, links={"CHANGELOG.md": "notes/real.md"}
        )
        code, out, err = wrapped(repo, command)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == "changelog: CHANGELOG.md:2: term 2"
        assert_no_term(out, err)

    def test_a_clean_link_inside_a_generated_tree_passes(self, repo: Path) -> None:
        command = stand_in(write={"real.txt": "x\n"}, links={"dist/notes.txt": "../real.txt"})
        assert wrapped(repo, command)[0] == 0

    def test_a_dangling_link_named_like_a_wheel_is_checked_and_not_an_error(
        self, repo: Path
    ) -> None:
        command = stand_in(links={"dist/pkg-1.0-py3-none-any.whl": "gone/nowhere"})
        assert wrapped(repo, command)[0] == 0
        dirty = stand_in(links={"dist/pkg-1.0-py3-none-any.whl": f"gone/{SINGLE_TERM}"})
        assert wrapped(repo, dirty)[0] == 1


class TestWhitespaceSpellingsInGeneratedOutput:
    @pytest.mark.parametrize("gap", ["\n", "\r\n", "\t", "\N{NO-BREAK SPACE}", " \n -\t"])
    def test_a_term_wrapped_in_the_output_is_found_and_the_output_is_not_printed(
        self, repo: Path, gap: str
    ) -> None:
        command = stand_in(stdout=f"made zorblax{gap}quuxnode ok\n")
        code, out, err = wrapped(repo, command, denylist="zorblax quuxnode")
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == "output: stdout:1: term 1"
        assert_no_term(out, err)

    def test_a_generated_name_with_a_wrapped_term_is_masked_whole(self, repo: Path) -> None:
        command = stand_in(write={"dist/zorblax\nquuxnode.txt": "x\n"})
        code, out, err = wrapped(repo, command, denylist="zorblax quuxnode")
        assert code == 1
        assert err.splitlines()[0] == "generated: dist/[***].txt (name): term 1"
        assert_no_term(out, err)


class TestControlCharactersInGeneratedOutput:
    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_a_generated_name_with_a_control_character_in_the_term_is_masked_whole(
        self, repo: Path, term: str
    ) -> None:
        code, out, err = wrapped(
            repo, stand_in(write={f"dist/{term}.txt": "x\n"}), denylist=CONTROL_DENYLIST
        )
        assert code == 1
        assert SENTINEL not in out
        number = CONTROL_TERMS.index(term) + 1
        assert err.splitlines()[0] == f"generated: dist/[***].txt (name): term {number}"
        assert_no_fragment(CONTROL_TERMS, out, err)

    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_output_with_the_term_is_not_printed(self, repo: Path, term: str) -> None:
        command = stand_in(stdout=f"made {term}\n", stderr=f"warn {term}\n")
        code, out, err = wrapped(repo, command, denylist=CONTROL_DENYLIST)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[:2] == [
            f"output: stdout:1: term {CONTROL_TERMS.index(term) + 1}",
            f"output: stderr:1: term {CONTROL_TERMS.index(term) + 1}",
        ]
        assert_no_fragment(CONTROL_TERMS, out, err)


class TestNoVerifiedScan:
    def test_a_missing_variable_exits_two_and_the_command_never_starts(self, repo: Path) -> None:
        command = stand_in(write={"started.txt": "x"}, stdout="ran\n")
        code, out, err = wrapped(repo, command, denylist=None)
        assert code == 2
        assert (out, SENTINEL in out) == ("", False)
        assert not (repo / "started.txt").exists()
        assert "missing or empty" in err

    def test_an_empty_variable_exits_two_and_the_command_never_starts(self, repo: Path) -> None:
        code, out, _ = wrapped(repo, stand_in(write={"started.txt": "x"}), denylist="\n \n")
        assert code == 2
        assert SENTINEL not in out
        assert not (repo / "started.txt").exists()

    def test_a_failed_control_exits_two_and_the_command_never_starts(self, repo: Path) -> None:
        # A byte that is not UTF-8 reaches the script as a lone surrogate.
        command = stand_in(write={"started.txt": "x"})
        code, out, err = wrapped(repo, command, denylist=f"{SINGLE_TERM}\nbad\udcffterm")
        assert code == 2
        assert SENTINEL not in out
        assert not (repo / "started.txt").exists()
        assert_no_term(out, err)

    def test_a_wrapper_without_a_command_exits_two(self, repo: Path) -> None:
        completed = run_gate(["--run"], repo)
        assert completed.returncode == 2

    def test_a_generated_directory_that_cannot_be_listed_is_not_a_clean_scan(
        self, repo: Path
    ) -> None:
        if os.geteuid() == 0:
            pytest.skip("root can list a directory with mode 0")
        statements = ["import os, pathlib", "p = pathlib.Path('dist/sub')", "p.mkdir(parents=True)"]
        statements.append("os.chmod(p, 0)")
        locked = [sys.executable, "-c", "; ".join(statements)]
        try:
            code, out, err = wrapped(repo, locked)
        finally:
            (repo / "dist" / "sub").chmod(0o700)
        assert code == 2
        assert SENTINEL not in out
        assert "no verified scan" in err


class TestNesting:
    def test_an_inner_wrapper_that_stops_fails_the_outer_one_without_leaking(
        self, repo: Path
    ) -> None:
        inner = [
            sys.executable,
            str(SCRIPT_PATH),
            "--run",
            "--",
            *stand_in(stdout=f"made {SINGLE_TERM}\n"),
        ]
        code, out, err = wrapped(repo, inner, options=("--pass-denylist",))
        assert code == 1
        assert SENTINEL not in out
        assert_no_term(out, err)
        lines = err.splitlines()
        assert lines[0] == "output: stdout:1: term 2"
        assert lines[-1] == "the wrapped command failed with status 1"

    def test_an_inner_wrapper_that_passes_lets_the_outer_one_pass(self, repo: Path) -> None:
        inner = [sys.executable, str(SCRIPT_PATH), "--run", "--", *stand_in(stdout="fine\n")]
        code, out, _ = wrapped(repo, inner, options=("--pass-denylist",))
        assert (code, out) == (0, f"fine\n{SENTINEL}\n")


PROBE = "import os, pathlib; "
SEEN = "pathlib.Path('seen.txt').write_text(str(len(os.environ.get('PUBLISH_DENYLIST', ''))))"
PROBE_COMMAND = [sys.executable, "-c", PROBE + SEEN]


class TestTheListInTheChildEnvironment:
    """The wrapper scans with the list; the wrapped command gets it only on request."""

    def test_by_default_the_child_does_not_see_the_list(self, repo: Path) -> None:
        code, out, _ = wrapped(repo, PROBE_COMMAND)
        assert (code, SENTINEL in out) == (0, True)
        assert (repo / "seen.txt").read_text(encoding="utf-8") == "0"

    def test_the_wrapper_still_scans_with_the_list_the_child_never_saw(self, repo: Path) -> None:
        code_text = (
            PROBE
            + "pathlib.Path('dist').mkdir(); "
            + f"pathlib.Path('dist/{SINGLE_TERM}_data.txt').write_text('x'); "
            + SEEN
        )
        code, out, err = wrapped(repo, [sys.executable, "-c", code_text])
        assert code == 1
        assert SENTINEL not in out
        assert_no_term(out, err)
        assert (repo / "seen.txt").read_text(encoding="utf-8") == "0"

    def test_with_the_flag_the_child_sees_the_list(self, repo: Path) -> None:
        code, out, _ = wrapped(repo, PROBE_COMMAND, options=("--pass-denylist",))
        assert (code, SENTINEL in out) == (0, True)
        assert (repo / "seen.txt").read_text(encoding="utf-8") == str(len(DENYLIST))

    def test_a_nested_wrapper_gets_the_list_only_when_the_outer_one_passes_it(
        self, repo: Path
    ) -> None:
        inner = [sys.executable, str(SCRIPT_PATH), "--run", "--", *PROBE_COMMAND]
        code, out, _ = wrapped(repo, inner, options=("--pass-denylist",))
        assert (code, SENTINEL in out) == (0, True)
        assert (repo / "seen.txt").read_text(encoding="utf-8") == "0"

    def test_without_the_flag_a_nested_wrapper_has_no_list_and_stops(self, repo: Path) -> None:
        inner = [sys.executable, str(SCRIPT_PATH), "--run", "--", *PROBE_COMMAND]
        code, out, err = wrapped(repo, inner)
        assert code == 2
        assert SENTINEL not in out
        assert "missing or empty" in err
        assert not (repo / "seen.txt").exists()

    def test_the_flag_without_a_variable_still_stops_before_the_command(self, repo: Path) -> None:
        code, out, _ = wrapped(repo, PROBE_COMMAND, denylist=None, options=("--pass-denylist",))
        assert (code, SENTINEL in out) == (2, False)
        assert not (repo / "seen.txt").exists()

    def test_the_flag_needs_the_wrapper(self, repo: Path) -> None:
        assert run_gate(["--tree", "--pass-denylist"], repo).returncode == 2
