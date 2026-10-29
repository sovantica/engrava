"""Pin every runtime dependency to the floor ``pyproject.toml`` declares, and check the pins held.

The ``min-versions`` CI job proves the suite passes with each runtime
dependency at the lowest version the package claims to support. It needs the
floors in a form pip accepts, and the floors already exist: the lower bounds in
``[project] dependencies``. This script reads them from there, so a floor has
one source and a bump in ``pyproject.toml`` moves the job with it.

``python scripts/floor_constraints.py`` prints a pip constraints file, one
``name==floor`` line per runtime dependency. Optional extras are not read: the
job tests what ``pip install engrava`` brings in.

``python scripts/floor_constraints.py --check`` compares each runtime
dependency's installed version with its floor and exits 1 on any difference,
including a dependency that is not installed. The job runs it right before
pytest, because a constraints file only holds the versions down for the install
steps it was passed to: an install step that missed it, or a test dependency
that requires a newer runtime dependency, would otherwise leave the suite
running above the floors while the job reports it ran at them.

Only the standard library is used, so the script runs before anything is
installed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

#: A distribution name followed by its version specifiers. Extras, environment
#: markers and direct references are matched by none of it and are refused.
_REQUIREMENT = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>[<>=!~][^;@\[]*)"
)
_FLOOR_CLAUSE = re.compile(r">=\s*(?P<version>[0-9][A-Za-z0-9.]*)")


class FloorError(ValueError):
    """A runtime dependency whose lower bound this script cannot read."""


def _floor_of(requirement: str) -> tuple[str, str]:
    """Return ``(name, floor)`` for one ``[project] dependencies`` entry.

    Raises:
        FloorError: When the entry has no single ``>=`` lower bound, or uses
            extras, an environment marker or a direct reference.

    """
    matched = _REQUIREMENT.fullmatch(requirement.strip())
    if matched is None:
        msg = f"cannot read a floor from {requirement!r}: expected 'name>=version[,other clauses]'"
        raise FloorError(msg)
    floors = [
        clause.strip()
        for clause in matched.group("spec").split(",")
        if clause.strip().startswith(">=")
    ]
    if len(floors) != 1:
        msg = f"cannot read a floor from {requirement!r}: it needs exactly one '>=' clause"
        raise FloorError(msg)
    version = _FLOOR_CLAUSE.fullmatch(floors[0])
    if version is None:
        msg = f"cannot read a floor from {requirement!r}: {floors[0]!r} is not a plain version"
        raise FloorError(msg)
    return matched.group("name"), version.group("version")


def runtime_floors(pyproject: Path = PYPROJECT_PATH) -> list[tuple[str, str]]:
    """Return ``(name, floor)`` for every ``[project] dependencies`` entry, in declared order.

    Args:
        pyproject: The ``pyproject.toml`` to read.

    Returns:
        One pair per runtime dependency. Optional extras are not included.

    Raises:
        FloorError: When an entry has no readable floor, or there are no entries.

    """
    with pyproject.open("rb") as handle:
        declared = tomllib.load(handle).get("project", {}).get("dependencies", [])
    floors = [_floor_of(requirement) for requirement in declared]
    if not floors:
        msg = f"{pyproject} declares no runtime dependencies"
        raise FloorError(msg)
    return floors


def render_constraints(floors: Sequence[tuple[str, str]]) -> str:
    """Return *floors* as a pip constraints file: one ``name==floor`` line each."""
    return "".join(f"{name}=={floor}\n" for name, floor in floors)


def _comparable(version: str) -> tuple[int, ...] | str:
    """Return a version as its release numbers with trailing zeros dropped, else unchanged.

    ``6.0`` and ``6.0.0`` name the same release; a version with a letter in it
    (a pre-release or local part) is compared as written.
    """
    parts = version.split(".")
    if not all(part.isdigit() for part in parts):
        return version
    numbers = [int(part) for part in parts]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


def version_mismatches(
    floors: Sequence[tuple[str, str]],
    installed_version: Callable[[str], str] = importlib.metadata.version,
) -> list[str]:
    """Return one message per dependency whose installed version is not its floor.

    Args:
        floors: The ``(name, floor)`` pairs to check.
        installed_version: Returns a distribution's installed version, or
            raises ``importlib.metadata.PackageNotFoundError``.

    Returns:
        An empty list when every dependency is installed at exactly its floor.

    """
    problems: list[str] = []
    for name, floor in floors:
        try:
            found = installed_version(name)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{name}: not installed (floor {floor})")
            continue
        if _comparable(found) != _comparable(floor):
            problems.append(f"{name}: installed {found}, floor {floor}")
    return problems


def main(
    argv: Sequence[str] | None = None,
    *,
    pyproject: Path = PYPROJECT_PATH,
    installed_version: Callable[[str], str] = importlib.metadata.version,
) -> int:
    """Print the constraints, or with ``--check`` verify the installed versions.

    Returns:
        ``0`` on success. ``1`` when ``--check`` finds a dependency off its
        floor, and ``2`` when a floor cannot be read.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail unless every runtime dependency is installed at exactly its floor",
    )
    args = parser.parse_args(argv)
    try:
        floors = runtime_floors(pyproject)
    except FloorError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    if not args.check:
        sys.stdout.write(render_constraints(floors))
        return 0
    problems = version_mismatches(floors, installed_version)
    if problems:
        sys.stderr.write("runtime dependencies are not at their floors:\n")
        sys.stderr.write("".join(f"  {problem}\n" for problem in problems))
        return 1
    pins = ", ".join(f"{name}=={floor}" for name, floor in floors)
    sys.stdout.write(f"runtime dependencies are at their floors: {pins}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
