"""The publish gate's history scan: every commit message reachable from HEAD.

The release reads the commits since its last release, and which tag that is
need not be the nearest ``v*`` tag, so the scan reads all of them. Each case
puts a sentinel behind the gate with ``&&``, standing in for the release.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests._publish_denylist_support import (
    SCRIPT_PATH,
    SINGLE_TERM,
    assert_no_term,
    clean_environment,
    commit,
    git,
    init_repo,
    run_gate,
    write_tracked,
)

if TYPE_CHECKING:
    from pathlib import Path

SENTINEL = "SENTINEL_REACHED"
TERM_MESSAGES = (
    f"fix: handle {SINGLE_TERM} input",
    f"feat: add a thing\n\nbody that says {SINGLE_TERM}\n",
)


def _gate_then_sentinel(repo: Path, arguments: str = "--tree --history") -> tuple[int, str, str]:
    gate = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT_PATH))} {arguments}"
    command = f"{gate} && echo {SENTINEL}"
    completed = subprocess.run(  # noqa: S603
        ["bash", "-c", command],  # noqa: S607
        cwd=repo,
        env=clean_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _release_history(repo: Path, messages: tuple[str, str, str]) -> list[str]:
    """Three commits, a valid release tag on the second, a later non-release v* tag on the third."""
    write_tracked(repo, "README.txt", "nothing to see\n")
    shas = [commit(repo, message) for message in messages[:2]]
    git(repo, "tag", "v1.0.0")
    shas.append(commit(repo, messages[2]))
    git(repo, "tag", "vnext-preview")
    return shas


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "repo")


class TestHistoryScan:
    def test_a_term_in_a_commit_before_the_release_tag_is_found_past_a_nearer_tag(
        self, repo: Path
    ) -> None:
        shas = _release_history(repo, ("chore: start", TERM_MESSAGES[0], "chore: later"))
        code, out, err = _gate_then_sentinel(repo)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == f"history: commit {shas[1][:12]}:1: term 2"
        assert_no_term(out, err)

    def test_a_term_in_a_commit_older_than_every_tag_is_found(self, repo: Path) -> None:
        shas = _release_history(repo, (TERM_MESSAGES[0], "fix: a change", "chore: later"))
        code, out, err = _gate_then_sentinel(repo)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == f"history: commit {shas[0][:12]}:1: term 2"
        assert_no_term(out, err)

    def test_a_term_in_the_newest_commit_is_found(self, repo: Path) -> None:
        shas = _release_history(repo, ("chore: start", "fix: a change", TERM_MESSAGES[0]))
        code, out, err = _gate_then_sentinel(repo)
        assert code == 1
        assert SENTINEL not in out
        assert f"history: commit {shas[2][:12]}:1: term 2" in err
        assert_no_term(out, err)

    def test_a_term_in_a_message_body_is_reported_with_its_line(self, repo: Path) -> None:
        shas = _release_history(repo, ("chore: start", TERM_MESSAGES[1], "chore: later"))
        _, _, err = _gate_then_sentinel(repo)
        assert err.splitlines()[0] == f"history: commit {shas[1][:12]}:3: term 2"

    def test_a_message_that_is_not_valid_utf8_is_still_scanned(
        self, repo: Path, tmp_path: Path
    ) -> None:
        # `git commit` re-encodes such a message, so the raw commit object is written directly.
        write_tracked(repo, "README.txt", "nothing to see\n")
        tree = git(repo, "write-tree")
        raw = tmp_path / "commit.txt"
        raw.write_bytes(
            f"tree {tree}\nauthor T <t@example.invalid> 1 +0000\n".encode()
            + b"committer T <t@example.invalid> 1 +0000\n\n"
            + b"fix: \xff odd byte before "
            + SINGLE_TERM.encode()
            + b"\n"
        )
        sha = git(repo, "hash-object", "-t", "commit", "-w", str(raw))
        git(repo, "update-ref", "refs/heads/main", sha)
        code, out, err = _gate_then_sentinel(repo)
        assert code == 1
        assert err.splitlines()[0] == f"history: commit {sha[:12]}:1: term 2"
        assert SENTINEL not in out
        assert_no_term(out, err)

    def test_a_term_on_a_merged_branch_is_found(self, repo: Path) -> None:
        write_tracked(repo, "README.txt", "nothing to see\n")
        commit(repo, "chore: start")
        git(repo, "checkout", "--quiet", "-b", "side")
        side = commit(repo, TERM_MESSAGES[0])
        git(repo, "checkout", "--quiet", "main")
        commit(repo, "chore: main moves on")
        git(repo, "merge", "--quiet", "--no-ff", "-m", "chore: merge side", "side")
        code, out, err = _gate_then_sentinel(repo)
        assert code == 1
        assert f"history: commit {side[:12]}:1: term 2" in err
        assert SENTINEL not in out

    def test_a_clean_history_lets_the_sentinel_run(self, repo: Path) -> None:
        _release_history(repo, ("chore: start", "fix: a change", "chore: later"))
        code, out, err = _gate_then_sentinel(repo)
        assert (code, err) == (0, "")
        assert "clean (tree, history)" in out
        assert SENTINEL in out

    def test_a_term_in_the_tree_stops_the_sentinel_too(self, repo: Path) -> None:
        _release_history(repo, ("chore: start", "fix: a change", "chore: later"))
        write_tracked(repo, "notes.txt", f"{SINGLE_TERM}\n")
        code, out, err = _gate_then_sentinel(repo)
        assert code == 1
        assert SENTINEL not in out
        assert err.splitlines()[0] == "tree: notes.txt:1: term 2"

    def test_a_shallow_clone_is_refused_because_it_hides_commits(
        self, repo: Path, tmp_path: Path
    ) -> None:
        _release_history(repo, (TERM_MESSAGES[0], "fix: a change", "chore: later"))
        clone = tmp_path / "clone"
        git(tmp_path, "clone", "--quiet", "--depth", "1", repo.as_uri(), str(clone))
        shallow = run_gate(["--tree", "--history"], clone)
        assert shallow.returncode == 2
        assert "shallow" in shallow.stderr
        assert_no_term(shallow.stdout, shallow.stderr)
        assert run_gate(["--tree"], clone).returncode == 0
