"""A hermetic sandbox, its launchers and the one subprocess runner of the documentation-run tests.

Every process the documentation-run tests start goes through :func:`run_process`: the
shell blocks, the MindQL queries, the documented SQL (a child Python process that runs the
statements of one fence or one ``sqlite3`` line) and the controls. The environment of such a
process is built by :func:`build_environment`, never inherited from the test process, and the
process starts in a new session so that the whole group can be killed when it outlives its
timeout.

The ``engrava`` command a documented line runs is a launcher generated into the
sandbox's ``bin/``. It runs the interpreter of the test process with the directory that
holds the imported ``engrava`` package on ``PYTHONPATH``, so it is the tree under test
that runs. A sandbox directory holding ``sitecustomize.py`` comes first on that path and
installs the network guard of ``tests/docs/_network_guard.py`` in every Python process of
the sandbox.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import engrava
from tests.docs import _network_guard

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

#: The directory that holds the imported ``engrava`` package; the launchers put it on
#: ``PYTHONPATH``, so the tree under test is the one that runs.
PACKAGE_PARENT = Path(engrava.__file__).resolve().parent.parent

#: The proxies point here: a local port nothing listens on.
CLOSED_PROXY = "http://127.0.0.1:9"

#: Seconds a block or a query may run before its process group is killed.
DEFAULT_TIMEOUT = 120.0

#: Seconds the runner waits for a killed group's output before it gives the pipe up.
_KILL_GRACE = 3.0

#: The documented absolute prefixes the runner maps into the sandbox, and where to.
DEFAULT_MAPPED_PREFIXES: Mapping[str, str] = {"/data/": "root/data"}

# Every Python process of a sandbox starts through this ``sitecustomize``. It starts the
# recording layer when a control asks for it, then the guard, if the sandbox has a guard
# directory on its path. The two live in separate directories on purpose: a launcher without
# the guard directory still records an attempt, and still makes no real connection.
#
# An ordinary launcher exports ``DOCS_TEST_GUARD_REQUIRED=1``. There the whole startup (the
# import of the support module, the recording layer, the import and the installation of the
# guard hook) is inside one boundary: any failure writes a message and ends the process with
# status 97 before its payload runs. The process is ended with ``os._exit``, because an
# exception raised while the site is imported does not do it: ``SystemExit`` there is a fatal
# startup error with status 1, and an ``ImportError`` is printed and ignored, so the payload
# runs. Only a launcher built on purpose without the guard (a control) does not set the
# variable, and so may run without one. The startup file is not trusted to have done its work:
# each launcher checks again, in the interpreter that runs its payload, that both guards report
# themselves installed (``require_installed``), so an empty or inert startup file ends the process
# with status 97 as well.
_SITECUSTOMIZE = """\
import os
import sys


def _start():
    import engrava_docs_network_guard as guard

    guard.install_recording_from_environment()
    try:
        import engrava_docs_guard_hook
    except ModuleNotFoundError as missing:
        required = os.environ.get("DOCS_TEST_GUARD_REQUIRED") == "1"
        if required or missing.name != "engrava_docs_guard_hook":
            raise
        return
    engrava_docs_guard_hook.install()


try:
    _start()
except BaseException as _failure:
    if os.environ.get("DOCS_TEST_GUARD_REQUIRED") == "1":
        sys.stderr.write(
            "documentation test network guard: the guard startup failed ("
            + repr(_failure)
            + "); the process does not run without it\\n"
        )
        sys.stderr.flush()
        os._exit(97)
    raise
"""

#: The guard hook of one sandbox: it installs the network guard and the write guard, the second
#: held to the sandbox directory. ``%r`` is replaced by that directory.
_GUARD_HOOK = """\
import engrava_docs_network_guard as _guard

ROOT = %r


def install():
    _guard.install_guard()
    _guard.install_audit(ROOT)
"""

#: What the ``python`` launcher runs, in place of the interpreter's own command line. It checks,
#: inside the interpreter that runs the payload, that both guards report themselves installed
#: (when the launcher requires them), then runs ``-c CODE`` or a script as ``__main__``. Any other
#: interpreter option (``-S``, ``-I``, ``-m`` ...) is refused, so no option can start the payload
#: without the startup file having run.
_PYTHON_BOOTSTRAP = """\
import os
import sys
import types


def _stop(text):
    sys.stderr.write("documentation test guard: " + text + "\\n")
    sys.stderr.flush()
    os._exit(97)


def _run():
    if os.environ.get("DOCS_TEST_GUARD_REQUIRED") == "1":
        try:
            import engrava_docs_network_guard

            engrava_docs_network_guard.require_installed()
        except BaseException as failure:
            _stop(
                "the guard check failed (" + repr(failure) + "); "
                "the process does not run without it"
            )
    arguments = sys.argv[1:]
    if not arguments:
        _stop("the python launcher runs '-c CODE' or a script; it was given neither")
    module = types.ModuleType("__main__")
    if arguments[0] == "-c":
        if len(arguments) < 2:
            _stop("the option -c needs the code to run")
        code = compile(arguments[1], "<string>", "exec")
        sys.argv = ["-c", *arguments[2:]]
        sys.path[0] = ""
    elif arguments[0].startswith("-"):
        _stop(
            "the interpreter option " + repr(arguments[0]) + " is not allowed; "
            "only '-c CODE' or a script runs"
        )
    else:
        script = arguments[0]
        with open(script, "rb") as handle:
            code = compile(handle.read(), script, "exec")
        module.__file__ = script
        sys.argv = arguments
        sys.path[0] = os.path.dirname(os.path.abspath(script))
    sys.modules["__main__"] = module
    exec(code, module.__dict__)


_run()
"""

#: The ``-c`` entry of the ``engrava`` launcher. Before ``engrava.cli.main`` is imported it checks,
#: in the interpreter that runs the command, that both guards report themselves installed.
_ENGRAVA_ENTRY = """\
import os
import sys

try:
    import engrava_docs_network_guard as _guard

    _guard.require_installed()
except BaseException as _failure:
    if os.environ.get("DOCS_TEST_GUARD_REQUIRED") == "1":
        sys.stderr.write(
            "documentation test guard: the guard check failed ("
            + repr(_failure)
            + "); the process does not run without it\\n"
        )
        sys.stderr.flush()
        os._exit(97)
    raise
sys.argv[0] = "engrava"
from engrava.cli.main import main

main()
"""

_PROCESS_GROUPS: list[int] = []


@dataclass(frozen=True)
class Sandbox:
    """One fresh sandbox directory: the working directory of everything that runs in it.

    Attributes:
        path: The resolved sandbox directory.
        mapped_prefixes: Pairs of a documented absolute prefix (with a trailing slash)
            and the physical directory (with a trailing slash) it stands for.

    """

    path: Path
    mapped_prefixes: tuple[tuple[str, str], ...]

    @property
    def bin_dir(self) -> Path:
        """Where the generated launchers live."""
        return self.path / "bin"

    @property
    def home(self) -> Path:
        """The ``HOME`` of every process of the sandbox."""
        return self.path / "home"

    @property
    def tmp(self) -> Path:
        """The ``TMPDIR`` of every process of the sandbox."""
        return self.path / "tmp"

    @property
    def support(self) -> Path:
        """The directory of the recorder, its logs and the generated scripts."""
        return self.path / "support"

    @property
    def hooks(self) -> Path:
        """The always-present startup directory: ``sitecustomize`` and the network layers."""
        return self.path / "support" / "hooks"

    @property
    def guard_dir(self) -> Path:
        """The directory whose presence on a launcher's path turns the guard on."""
        return self.path / "support" / "guard"


def make_sandbox(path: Path, mapped: Mapping[str, str] | None = None) -> Sandbox:
    """Create the sandbox directories under ``path`` (which must not exist yet).

    Args:
        path: The new sandbox directory.
        mapped: Documented absolute prefix to directory relative to the sandbox. The
            default maps ``/data/`` to ``root/data``.

    Returns:
        The sandbox, with its directories created and its mapped directories empty.

    Raises:
        ValueError: For a path with a colon in it, which cannot be written into ``PATH`` or
            ``PYTHONPATH``. A space, a quote, ``#``, ``?`` and ``%`` are all fine: every shell
            word and every ``file:`` URI made from the path is quoted or built with
            ``Path.as_uri()``.

    """
    root = path.resolve()
    if ":" in str(root):
        message = (
            f"the sandbox path {str(root)!r} has a colon, which PATH and PYTHONPATH cannot hold"
        )
        raise ValueError(message)
    pairs: list[tuple[str, str]] = []
    for prefix, relative in (mapped if mapped is not None else DEFAULT_MAPPED_PREFIXES).items():
        physical = root / relative
        physical.mkdir(parents=True, exist_ok=True)
        pairs.append((prefix, f"{physical}/"))
    for name in ("bin", "home", "tmp", "support", "support/hooks", "support/guard", "hf"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return Sandbox(path=root, mapped_prefixes=tuple(pairs))


def build_environment(sandbox: Sandbox, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build the environment of a sandbox process; nothing is inherited.

    The only ``ENGRAVA_*`` variable set is ``ENGRAVA_DISABLE_EXTENSIONS``, so that no
    installed third-party extension runs. The proxies point at a closed local port, and
    the offline switches keep a model library from looking for a download.

    Args:
        sandbox: The sandbox the process runs in.
        extra: Further variables, for a control.

    Returns:
        The complete environment.

    """
    env = {
        "PATH": f"{sandbox.bin_dir}:/usr/bin:/bin",
        "HOME": str(sandbox.home),
        "TMPDIR": str(sandbox.tmp),
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HOME": str(sandbox.path / "hf"),
        "NO_PROXY": "",
        "no_proxy": "",
        "ENGRAVA_DISABLE_EXTENSIONS": "1",
    }
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env[name] = CLOSED_PROXY
        env[name.lower()] = CLOSED_PROXY
    env.update(extra or {})
    return env


def _python_path(sandbox: Sandbox, *, guard: bool, extra: Sequence[Path]) -> str:
    """Return a launcher's ``PYTHONPATH``: the hooks, the guard if wanted, then the package's."""
    parts = [str(sandbox.hooks)]
    if guard:
        parts.append(str(sandbox.guard_dir))
    parts.extend(str(directory) for directory in extra)
    parts.append(str(PACKAGE_PARENT))
    return ":".join(parts)


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def write_launchers(
    sandbox: Sandbox,
    *,
    extra_python_path: Sequence[Path] = (),
    cli_guard: bool = True,
    python_guard: bool = True,
) -> None:
    """Generate the ``engrava``, ``python`` and ``uvx`` launchers and the guard files.

    Args:
        sandbox: The sandbox to write into.
        extra_python_path: Directories put on both launchers' ``PYTHONPATH`` after the
            guard directory (a control's fake distribution).
        cli_guard: Whether the ``engrava`` launcher's path has the guard directory on it.
        python_guard: Whether the ``python`` launcher's path has the guard directory on it.

    """
    shutil.copyfile(
        Path(_network_guard.__file__),
        sandbox.hooks / "engrava_docs_network_guard.py",
    )
    (sandbox.hooks / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
    (sandbox.hooks / "engrava_docs_python_bootstrap.py").write_text(
        _PYTHON_BOOTSTRAP, encoding="utf-8"
    )
    (sandbox.guard_dir / "engrava_docs_guard_hook.py").write_text(
        _GUARD_HOOK % str(sandbox.path), encoding="utf-8"
    )
    python = shlex.quote(sys.executable)
    entry = shlex.quote(_ENGRAVA_ENTRY)
    bootstrap = shlex.quote(str(sandbox.hooks / "engrava_docs_python_bootstrap.py"))
    cli_path = shlex.quote(_python_path(sandbox, guard=cli_guard, extra=extra_python_path))
    python_path = shlex.quote(_python_path(sandbox, guard=python_guard, extra=extra_python_path))
    required = "DOCS_TEST_GUARD_REQUIRED=1\nexport DOCS_TEST_GUARD_REQUIRED\n"
    _write_executable(
        sandbox.bin_dir / "engrava",
        f"#!/bin/sh\nPYTHONPATH={cli_path}\nexport PYTHONPATH\n{required if cli_guard else ''}"
        f'exec {python} -c {entry} "$@"\n',
    )
    _write_executable(
        sandbox.bin_dir / "python",
        f"#!/bin/sh\nPYTHONPATH={python_path}\nexport PYTHONPATH\n"
        f'{required if python_guard else ""}exec {python} {bootstrap} "$@"\n',
    )
    # `uvx --from engrava engrava ARGS` is the README's launcher for the package under test.
    # Only that exact form runs, and it runs the sandbox's own `engrava` launcher by its
    # absolute path (never a PATH lookup); anything else is refused. No network, no real uvx.
    engrava_launcher = shlex.quote(str(sandbox.bin_dir / "engrava"))
    _write_executable(
        sandbox.bin_dir / "uvx",
        "#!/bin/sh\n"
        'if [ "$#" -ge 3 ] && [ "$1" = "--from" ] && [ "$2" = "engrava" ] '
        '&& [ "$3" = "engrava" ]; then\n'
        "    shift 3\n"
        f'    exec {engrava_launcher} "$@"\n'
        "fi\n"
        "echo 'uvx: refused: only uvx --from engrava engrava ARGS runs in the sandbox' >&2\n"
        "exit 2\n",
    )


def write_curl_standin(sandbox: Sandbox) -> Path:
    """Put a ``curl`` into ``bin/`` that only writes a marker, and return the marker's path."""
    marker = sandbox.path / "curl.marker"
    _write_executable(
        sandbox.bin_dir / "curl",
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {shlex.quote(str(marker))}\n",
    )
    return marker


@dataclass(frozen=True)
class ProcessResult:
    """What :func:`run_process` observed.

    Attributes:
        pid: The process id, which is also the process-group id.
        returncode: The exit status, or ``None`` when the process had to be killed.
        output: stdout and stderr, merged in the order they were written (stdout alone
            when the streams were captured separately).
        timed_out: Whether the timeout expired.
        stderr: stderr, when the streams were captured separately.

    """

    pid: int
    returncode: int | None
    output: str
    timed_out: bool
    stderr: str = ""


def kill_group(pgid: int) -> None:
    """Send ``SIGKILL`` to a whole process group; a group that is gone is fine."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def kill_recorded_groups() -> None:
    """Kill every process group this module started that is still alive."""
    for pgid in _PROCESS_GROUPS:
        kill_group(pgid)
    _PROCESS_GROUPS.clear()


def process_is_alive(pid: int) -> bool:
    """Whether a process exists and is not a zombie (Linux ``/proc``)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float = DEFAULT_TIMEOUT,
    merge_stderr: bool = True,
) -> ProcessResult:
    """Run one process in a new session and kill its whole group at the timeout.

    This is the one runner: the bash blocks, the MindQL queries, the documented SQL and the
    controls all start their processes here. Stdout and stderr are merged into one stream, so the
    captured order is the terminal's, and stdin is empty. The process group is recorded
    in a ledger as soon as it exists, so a test can kill what survived, whatever the
    code under test did.

    Args:
        argv: The command and its arguments; no shell is involved.
        cwd: The working directory.
        env: The complete environment.
        timeout: Seconds before the group is killed.
        merge_stderr: Merge stderr into stdout; a channel check captures them separately.

    Returns:
        The result; ``timed_out`` is set when the group had to be killed.

    """
    proc = subprocess.Popen(  # noqa: S603 - an argv list, never a shell string
        list(argv),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        start_new_session=True,
    )
    _PROCESS_GROUPS.append(proc.pid)
    try:
        raw, raw_err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(proc.pid)
        try:
            raw, raw_err = proc.communicate(timeout=_KILL_GRACE)
        except subprocess.TimeoutExpired:
            # A survivor holds the pipe open; give the output up and let the ledger kill it.
            raw, raw_err = b"", b""
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        return ProcessResult(
            proc.pid,
            None,
            raw.decode("utf-8", "replace"),
            timed_out=True,
            stderr=(raw_err or b"").decode("utf-8", "replace"),
        )
    return ProcessResult(
        proc.pid,
        proc.returncode,
        raw.decode("utf-8", "replace"),
        timed_out=False,
        stderr=(raw_err or b"").decode("utf-8", "replace"),
    )


# ---------------------------------------------------------------------------
# The hermetic requirement, and its threat model
# ---------------------------------------------------------------------------
#
# The hermetic requirement protects the host from two things: the documented lines, and the
# engrava CLI and the Python payloads those lines and the controls run, mistakes in documented
# paths included. It is not a sandbox against Python code written to evade it: directory-
# descriptor-relative calls, another audit hook that vetoes ours, ``ctypes`` or raw system
# calls. ``src/engrava`` uses none of those, and a test scans it for ``dir_fd``, ``addaudithook``
# and ``ctypes``.
#
# Under that model a sandbox process is held by an environment built from nothing, the network
# guard and the write guard of ``_network_guard`` (refused writes outside the sandbox, checked
# again inside the interpreter that runs the payload), and the ``pwd -P`` check after a ``cd``;
# the test process is held the same way while a context below is active. The limits of the write
# guard are listed in the module docstring of ``_network_guard``: ``dir_fd``-relative opens, a
# file a child program writes, native code, and SQL that a database runs itself (the preflight of
# ``test_docs_sql_blocks`` covers the documented SQL).


@contextlib.contextmanager
def hermetic_process(
    home: Path, root: Path | None = None
) -> Iterator[_network_guard.RecordingTransport]:
    """Make the test process hermetic for the length of the block.

    Every ``ENGRAVA_*`` variable is removed except ``ENGRAVA_DISABLE_EXTENSIONS=1``, as in a
    sandbox process, so that no installed extension is looked up. ``HOME`` is a directory the
    caller chose, and the network guard is installed over a recording transport, so a
    connection that got past a broken guard would be recorded and would reach no host. The write
    guard refuses a write outside ``root`` (the audit hook stays installed, but
    refuses nothing once the block ends), and no bytecode is written, as in a sandbox process.
    Store building, configuration loading, target imports and the SQL and message checks run
    under it.

    Args:
        home: The directory ``HOME`` points at.
        root: The directory writes may go to; the parent of ``home`` by default.

    Yields:
        The recording transport; its ``attempts`` stay empty while the guard works.

    """
    with pytest.MonkeyPatch.context() as patch:
        for name in [name for name in os.environ if name.startswith("ENGRAVA_")]:
            patch.delenv(name)
        patch.setenv("ENGRAVA_DISABLE_EXTENSIONS", "1")
        patch.setenv("HOME", str(home))
        patch.setattr(sys, "dont_write_bytecode", True)
        transport = _network_guard.RecordingTransport()
        restore = _network_guard.install(transport)
        stop_audit = _network_guard.install_audit(root or home.parent)
        try:
            yield transport
        finally:
            stop_audit()
            restore()


@contextlib.contextmanager
def docs_test_environment(base: Path) -> Iterator[_network_guard.RecordingTransport]:
    """The environment every documentation-run test runs in; each module's autouse fixture.

    Under it every inherited ``ENGRAVA_*`` variable is removed and ``ENGRAVA_DISABLE_EXTENSIONS=1``
    is set (as in a sandbox process), ``HOME`` is ``base/home``, the network guard is installed
    over a recording transport, and a process group a test started is killed when the test
    ends. The write guard refuses a write outside the pytest temporary directory (the parent of
    ``base``, where a test's own directory and the directories of fixtures of wider scope are).
    """
    home = base / "home"
    home.mkdir(exist_ok=True)
    with process_ledger(), hermetic_process(home, root=base.parent) as transport:
        yield transport


@contextlib.contextmanager
def process_ledger() -> Iterator[None]:
    """Kill every process group started inside the block when it ends, however it ends."""
    try:
        yield
    finally:
        kill_recorded_groups()
