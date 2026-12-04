"""Shared helpers for the publish-gate tests.

Every term here is invented for the tests. None of them is, or hints at, a real
name: the gate's terms live in a repository secret, never in this tree.
"""

from __future__ import annotations

import importlib.util
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_publish_denylist.py"
SCRIPT_RELATIVE = "scripts/check_publish_denylist.py"
ENV_NAME = "PUBLISH_DENYLIST"

# Three invented terms: two words that take every separator, one word, and a
# two-character term.
LONG_TERM = "zorblax quuxnode"
SINGLE_TERM = "frumbleton"
SHORT_TERM = "qz"
DENYLIST = f"{LONG_TERM}\n{SINGLE_TERM}\n{SHORT_TERM}"
LONG_SPELLINGS = (
    "zorblax quuxnode",
    "zorblax-quuxnode",
    "zorblax_quuxnode",
    "ZORBLAX QUUXNODE",
    "Zorblax-Quuxnode",
    "zorblax - quuxnode",
    "zorblax__quuxnode",
)
# Spellings of LONG_TERM with whitespace other than a space: a tab, a line break (LF and CRLF),
# a no-break space, a line separator, a run of mixed separators, and blank lines in between.
WHITESPACE_SPELLINGS = (
    "zorblax\tquuxnode",
    "zorblax\nquuxnode",
    "zorblax\r\nquuxnode",
    "zorblax\rquuxnode",
    "zorblax\N{NO-BREAK SPACE}quuxnode",
    "zorblax\N{LINE SEPARATOR}quuxnode",
    "zorblax -\t_ \r\n quuxnode",
    "zorblax\n\n\nquuxnode",
    "ZORBLAX\tQuuxnode",
)
# Fragments that must not appear in anything the gate prints. This check is
# independent of the gate's own matcher and stricter than it: a fragment inside
# a longer word counts too.
FORBIDDEN_FRAGMENTS = ("zorblax", "quuxnode", "frumbleton", "qz")


# Terms that overlap themselves and each other, for the masking tests.
OVERLAP_TERMS = ("zorblax zorblax", "ovlpa ovlpb", "ovlpb ovlpc")
OVERLAP_DENYLIST = "\n".join(OVERLAP_TERMS)
MIN_FRAGMENT = 3

# Terms that hold a control character: a tab, a vertical tab, an escape, a delete, and the
# unicode line separator. A term cannot hold a line feed or a carriage return: they split the list.
CONTROL_TERMS = (
    "zorblax\tquuxnode",
    "vtabone\x0bvtabtwo",
    "escone\x1besctwo",
    "delone\x7fdeltwo",
    "splitone\N{LINE SEPARATOR}splittwo",
)
CONTROL_DENYLIST = "\n".join(CONTROL_TERMS)


def fragments(term: str) -> list[str]:
    """Return every proper prefix and suffix of ``term`` that is MIN_FRAGMENT long or more."""
    lowered = term.lower()
    sizes = range(MIN_FRAGMENT, len(lowered))
    return sorted({lowered[:size] for size in sizes} | {lowered[-size:] for size in sizes})


def assert_no_fragment(terms: tuple[str, ...], *texts: str) -> None:
    """Fail if any text holds a term, a spelling of one, or a long prefix or suffix of one."""
    module = load_module()
    matcher = module.Matcher(list(terms))
    for text in texts:
        lowered = text.lower()
        for term in terms:
            for fragment in [term.lower(), *fragments(term)]:
                assert fragment not in lowered, f"{fragment!r} survives in {text!r}"
        assert not matcher.search(text), f"the matcher still finds a term in {text!r}"


def load_module() -> ModuleType:
    """Load ``scripts/check_publish_denylist.py`` as a module."""
    spec = importlib.util.spec_from_file_location("check_publish_denylist", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def assert_no_term(*texts: str) -> None:
    """Fail if any text holds a fragment of a synthetic term, in any case."""
    for text in texts:
        lowered = text.lower()
        for fragment in FORBIDDEN_FRAGMENTS:
            assert fragment not in lowered, f"a term fragment reached the output: {text!r}"
    module = load_module()
    matcher = module.Matcher(module.parse_terms(DENYLIST))
    for text in texts:
        assert not matcher.search(text), f"the matcher still finds a term in: {text!r}"


def clean_environment(denylist: str | None = DENYLIST) -> dict[str, str]:
    """Return a copy of this process's environment with the denylist set, or removed."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key != ENV_NAME and not key.startswith("GIT_")
    }
    if denylist is not None:
        env[ENV_NAME] = denylist
    return env


def run_gate(
    arguments: list[str], cwd: Path, denylist: str | None = DENYLIST
) -> subprocess.CompletedProcess[str]:
    """Run the script as a subprocess from ``cwd`` and return the completed process."""
    return subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT_PATH), *arguments],
        cwd=cwd,
        env=clean_environment(denylist),
        capture_output=True,
        text=True,
        check=False,
    )


def git(path: Path, *arguments: str) -> str:
    """Run git in ``path`` with signing, hooks and global config out of the way."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    completed = subprocess.run(  # noqa: S603
        ["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *arguments],  # noqa: S607
        cwd=path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def init_repo(path: Path) -> Path:
    """Create an empty repository with a local identity and return its path."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "--quiet", "--initial-branch=main")
    git(path, "config", "user.email", "tests@example.invalid")
    git(path, "config", "user.name", "Tests")
    return path


def write_tracked(repo: Path, relative: str, content: str | bytes = "clean\n") -> Path:
    """Write a file under ``repo`` and stage it."""
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        target.write_text(content, encoding="utf-8")
    else:
        target.write_bytes(content)
    git(repo, "add", "--", relative)
    return target


def commit(repo: Path, message: str) -> str:
    """Commit what is staged (or nothing) with ``message`` and return the new SHA."""
    git(repo, "commit", "--quiet", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def clean_repo(path: Path) -> Path:
    """Return a repository with one clean tracked file and one clean commit."""
    repo = init_repo(path)
    write_tracked(repo, "README.txt", "nothing to see\n")
    commit(repo, "chore: start")
    return repo


def make_wheel(path: Path, members: dict[str, str | bytes]) -> Path:
    """Write a zip archive named like a wheel with the given members."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def make_sdist(path: Path, members: dict[str, str | bytes]) -> Path:
    """Write a gzip-compressed tar archive with the given members."""
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path
