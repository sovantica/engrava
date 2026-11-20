"""A process-wide network guard for the documentation-run tests.

This module uses only the standard library, because it has two homes. The test process
imports it and installs the guard in process (see ``tests/docs/_docs_sandbox.py``). The shell
runner also copies this file, as it is, into each sandbox, and every Python process of the
sandbox starts through a ``sitecustomize`` that uses it, so the code is the same in both
places.

There are two layers, and a sandbox keeps them apart on purpose.

* The **recording layer** (:func:`install_recording`) replaces the socket entry points by a
  :class:`RecordingTransport`: nothing connects, and each attempt is recorded. A control that
  selects it through ``DOCS_TEST_NETWORK_RECORD`` therefore sees an attempt, and makes no real
  connection, whatever happens to the guard.
* The **guard** (:func:`install_guard`) wraps the entry points that are installed at that
  moment. It makes ``socket.socket.connect``, ``connect_ex``, ``sendto`` and ``sendmsg``,
  ``socket.create_connection`` and the name lookups ``socket.getaddrinfo``,
  ``gethostbyname``, ``gethostbyname_ex``, ``gethostbyaddr`` and ``getnameinfo`` refuse every
  address that is not a Unix-domain socket and not
  loopback. It writes its refusal message to stderr as well as raising, so the message reaches
  the captured output of a program that reports the failure by class name only.

A proxy variable alone does not stop a direct connection, and a documented line must never
reach a host.

The same module holds the **write guard**, the second runtime net. A static check of a shell
line predicts what Bash and Click will do with a path, and a prediction can be wrong, so the
Python process that runs the line refuses the write itself. :func:`install_audit` adds a
``sys.addaudithook`` that raises :class:`GuardedWriteError`, after writing the message to
stderr, for any of these on a path that resolves outside the sandbox root:

* ``open`` with a write, create, append or update mode, or a write flag given to ``os.open``;
* ``sqlite3.connect`` (any mode; a ``file:`` URI is read for its path);
* ``os.remove``, ``os.rmdir``, ``os.mkdir``, ``os.rename`` (and ``os.replace``), ``os.truncate``,
  ``os.link``, ``os.symlink``, ``os.chmod``, ``os.chown`` and ``os.utime``;
* the ``shutil`` copy, move, remove, archive and unpack events.

Reading is never refused, ``/dev/null`` is always allowed, and a descriptor has no path to
check. The hook cannot be removed once added, so it consults a stack of roots, and refuses
nothing while the stack is empty; it is process-wide while a root is on the stack, background
threads included.

**Threat model.** The hermetic requirement protects the host from two things: the documented
lines, and the engrava CLI and the Python payloads those lines and the controls run, mistakes in
documented paths included. It is not a sandbox against Python code written to evade it:
directory-descriptor-relative calls, another audit hook that vetoes ours, ``ctypes`` or raw
system calls. ``src/engrava`` uses none of those, and a test scans it for ``dir_fd``,
``addaudithook`` and ``ctypes``, so a limit below cannot become a real gap silently.

Known limits under that model:

* A ``dir_fd``-relative call: the ``open`` audit event carries no ``dir_fd``, so a relative
  name opened through a directory descriptor is resolved against the working directory. (The
  events of ``os.remove``, ``os.rename`` and the like do carry it, and are resolved through
  ``/proc/self/fd``.) Neither ``src/engrava`` nor any documented line uses ``dir_fd``.
* An audit hook registered before ours that vetoes the registration, or the probe event, makes
  the install fail. That is not silent: the installed flag is set only once our hook has seen a
  private probe event, and :func:`require_installed` ends the process with status 97 without it.
* A file a child program that is not Python writes, native code, and SQL that a database runs
  itself (``ATTACH``, ``VACUUM INTO``), none of which raises one of these events. The preflight
  of ``test_docs_sql_blocks`` covers the last of these for the documented SQL: it refuses an
  ``ATTACH``, a ``load_extension`` and a ``VACUUM INTO`` target that is not a literal relative
  path inside the sandbox, before the child process that runs the SQL is started.
* A write through a descriptor that was opened before the guard, and the events this module does
  not list (``os.mkfifo``, ``os.mknod``, extended attributes).
"""

from __future__ import annotations

import importlib.metadata
import ipaddress
import os
import socket
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

#: Every refusal starts with this text, so a test can assert it.
GUARD_MESSAGE = "documentation test network guard refused a connection to"

#: Every refusal of a write starts with this text, so a test can assert it.
AUDIT_MESSAGE = "documentation test write guard refused a write to"

#: Set to ``1`` by a launcher that requires both guards; see :func:`require_installed`.
REQUIRED_ENV = "DOCS_TEST_GUARD_REQUIRED"

#: Names a file the recording layer appends each attempt to; set only by the controls.
RECORD_ENV = "DOCS_TEST_NETWORK_RECORD"

#: Limits ``importlib.metadata.entry_points`` to the distributions in one directory.
ENTRY_POINTS_DIR_ENV = "DOCS_TEST_ENTRY_POINTS_DIR"

_MARK = "_docs_test_guard"


class GuardedNetworkError(OSError):
    """A connection or lookup the guard refused."""


class GuardedWriteError(OSError):
    """A write outside the sandbox that the audit hook refused."""


class RecordingTransport:
    """Stands in for the socket functions: records each attempt and connects to nothing.

    Attributes:
        attempts: What it was asked to reach, in order.

    """

    def __init__(self, record_file: str | None = None) -> None:
        self.attempts: list[str] = []
        self._record_file = record_file

    def note(self, kind: str, target: Any) -> None:  # noqa: ANN401
        """Record one attempt."""
        entry = f"{kind} {target!r}"
        self.attempts.append(entry)
        if self._record_file is not None:
            with Path(self._record_file).open("a", encoding="utf-8") as handle:
                handle.write(entry + "\n")


def _host_of(address: Any) -> str:  # noqa: ANN401
    """Return the host part of a socket address as text."""
    host = address[0] if isinstance(address, tuple) and address else address
    if isinstance(host, bytes):
        return host.decode("ascii", "replace")
    return str(host)


def _is_loopback(host: str) -> bool:
    """Whether ``host`` names this machine."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refuse(target: Any) -> None:  # noqa: ANN401
    """Write the refusal to stderr and raise it."""
    message = f"{GUARD_MESSAGE} {target!r}"
    sys.stderr.write(message + "\n")
    sys.stderr.flush()
    raise GuardedNetworkError(message)


def check_address(family: int, address: Any) -> None:  # noqa: ANN401
    """Raise :class:`GuardedNetworkError` unless the address is local.

    Args:
        family: The socket family, or ``socket.AF_INET`` for ``create_connection``.
        address: What the socket function was given.

    Raises:
        GuardedNetworkError: For every address that is not ``AF_UNIX`` or loopback.

    """
    if family == getattr(socket, "AF_UNIX", None):
        return
    if _is_loopback(_host_of(address)):
        return
    _refuse(address)


def check_host(host: Any) -> None:  # noqa: ANN401
    """Raise :class:`GuardedNetworkError` for a name or address lookup that is not local."""
    if host is None or host in {"", b""}:
        return
    if _is_loopback(_host_of(host)):
        return
    _refuse(host)


#: The socket entry points that can reach a host or resolve a name, by owner and name.
_ENTRY_POINTS: tuple[tuple[Any, str], ...] = (
    (socket.socket, "connect"),
    (socket.socket, "connect_ex"),
    (socket.socket, "sendto"),
    (socket.socket, "sendmsg"),
    (socket, "create_connection"),
    (socket, "getaddrinfo"),
    (socket, "gethostbyname"),
    (socket, "gethostbyname_ex"),
    (socket, "gethostbyaddr"),
    (socket, "getnameinfo"),
)


def _save() -> list[Any]:
    return [getattr(owner, name) for owner, name in _ENTRY_POINTS]


def _put_back(saved: list[Any]) -> None:
    for (owner, name), original in zip(_ENTRY_POINTS, saved, strict=True):
        setattr(owner, name, original)


def install_recording(transport: RecordingTransport) -> Callable[[], None]:  # noqa: C901
    """Replace the socket entry points by ``transport``; return a function that restores them.

    Every ``connect``, ``connect_ex``, ``sendto``, ``sendmsg``, ``create_connection`` and name
    lookup is recorded and refused, loopback included; nothing reaches a host.
    """
    saved = _save()

    def refuse_connection(kind: str, target: Any) -> Any:  # noqa: ANN401
        transport.note(kind, target)
        message = f"recording transport: {kind} reaches nothing"
        raise ConnectionRefusedError(message)

    def refuse_lookup(kind: str, target: Any) -> Any:  # noqa: ANN401
        transport.note(kind, target)
        message = f"recording transport: {kind} resolves nothing"
        raise socket.gaierror(message)

    def connect(self: socket.socket, address: Any) -> None:  # noqa: ANN401
        del self
        refuse_connection("connect", address)

    def connect_ex(self: socket.socket, address: Any) -> int:  # noqa: ANN401
        del self
        transport.note("connect_ex", address)
        return 111

    def sendto(self: socket.socket, data: Any, *rest: Any) -> int:  # noqa: ANN401
        del self, data
        return refuse_connection("sendto", rest[-1])  # type: ignore[no-any-return]

    def sendmsg(self: socket.socket, buffers: Any, *rest: Any, **kwargs: Any) -> int:  # noqa: ANN401
        del self, buffers
        return refuse_connection("sendmsg", _sendmsg_address(rest, kwargs))  # type: ignore[no-any-return]

    def create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:  # noqa: ANN401
        del args, kwargs
        return refuse_connection("create_connection", address)  # type: ignore[no-any-return]

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        del args, kwargs
        return refuse_lookup("getaddrinfo", host)

    def gethostbyname(host: str) -> str:
        return refuse_lookup("gethostbyname", host)  # type: ignore[no-any-return]

    def gethostbyname_ex(host: str) -> Any:  # noqa: ANN401
        return refuse_lookup("gethostbyname_ex", host)

    def gethostbyaddr(host: str) -> Any:  # noqa: ANN401
        return refuse_lookup("gethostbyaddr", host)

    def getnameinfo(sockaddr: Any, flags: int) -> Any:  # noqa: ANN401
        del flags
        return refuse_lookup("getnameinfo", sockaddr)

    replacements = (
        connect,
        connect_ex,
        sendto,
        sendmsg,
        create_connection,
        getaddrinfo,
        gethostbyname,
        gethostbyname_ex,
        gethostbyaddr,
        getnameinfo,
    )
    # The layers replace stdlib functions on purpose, which a type checker does not allow.
    for (owner, name), replacement in zip(_ENTRY_POINTS, replacements, strict=True):
        setattr(owner, name, replacement)

    def restore() -> None:
        _put_back(saved)

    return restore


def _sendmsg_address(rest: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
    """Return the address a ``sendmsg`` call names (its fourth argument), or ``None``."""
    return kwargs.get("address", rest[2] if len(rest) > 2 else None)


def _marked(function: Any) -> Any:  # noqa: ANN401
    setattr(function, _MARK, True)
    return function


def is_installed() -> bool:
    """Whether the guard is the outermost layer on ``socket.socket.connect`` right now."""
    return bool(getattr(socket.socket.connect, _MARK, False))


def install_guard() -> Callable[[], None]:  # noqa: C901
    """Wrap the socket entry points installed now in the guard; return a function that undoes it.

    A refusal is raised before the wrapped function is called, so the layer underneath never
    sees an address the guard turned away.
    """
    saved = _save()
    (
        inner_connect,
        inner_connect_ex,
        inner_sendto,
        inner_sendmsg,
        inner_create,
        inner_info,
        inner_name,
        inner_name_ex,
        inner_addr,
        inner_nameinfo,
    ) = saved

    @_marked
    def guarded_connect(self: socket.socket, address: Any) -> None:  # noqa: ANN401
        check_address(self.family, address)
        inner_connect(self, address)

    @_marked
    def guarded_connect_ex(self: socket.socket, address: Any) -> int:  # noqa: ANN401
        check_address(self.family, address)
        return inner_connect_ex(self, address)  # type: ignore[no-any-return]

    @_marked
    def guarded_sendto(self: socket.socket, data: Any, *rest: Any) -> int:  # noqa: ANN401
        check_address(self.family, rest[-1])
        return inner_sendto(self, data, *rest)  # type: ignore[no-any-return]

    @_marked
    def guarded_sendmsg(self: socket.socket, buffers: Any, *rest: Any, **kwargs: Any) -> int:  # noqa: ANN401
        address = _sendmsg_address(rest, kwargs)
        if address is not None:
            check_address(self.family, address)
        return inner_sendmsg(self, buffers, *rest, **kwargs)  # type: ignore[no-any-return]

    @_marked
    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:  # noqa: ANN401
        check_address(socket.AF_INET, address)
        return inner_create(address, *args, **kwargs)

    @_marked
    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        check_host(host)
        return inner_info(host, *args, **kwargs)

    @_marked
    def guarded_gethostbyname(host: str) -> str:
        check_host(host)
        return inner_name(host)

    @_marked
    def guarded_gethostbyname_ex(host: str) -> Any:  # noqa: ANN401
        check_host(host)
        return inner_name_ex(host)

    @_marked
    def guarded_gethostbyaddr(host: str) -> Any:  # noqa: ANN401
        check_host(host)
        return inner_addr(host)

    @_marked
    def guarded_getnameinfo(sockaddr: Any, flags: int) -> Any:  # noqa: ANN401
        check_host(sockaddr)
        return inner_nameinfo(sockaddr, flags)

    wrappers = (
        guarded_connect,
        guarded_connect_ex,
        guarded_sendto,
        guarded_sendmsg,
        guarded_create_connection,
        guarded_getaddrinfo,
        guarded_gethostbyname,
        guarded_gethostbyname_ex,
        guarded_gethostbyaddr,
        guarded_getnameinfo,
    )
    for (owner, name), wrapper in zip(_ENTRY_POINTS, wrappers, strict=True):
        setattr(owner, name, wrapper)

    def restore() -> None:
        _put_back(saved)

    return restore


def install(transport: RecordingTransport | None = None) -> Callable[[], None]:
    """Install the recording layer (when given a transport), then the guard over it.

    Returns:
        A callable that removes both.

    """
    restore_recording = install_recording(transport) if transport is not None else None
    restore_guard = install_guard()

    def restore() -> None:
        restore_guard()
        if restore_recording is not None:
            restore_recording()

    return restore


def limit_entry_points(directory: str) -> None:
    """Make ``importlib.metadata.entry_points`` see only the distributions in ``directory``."""

    def limited(**params: str) -> Any:  # noqa: ANN401
        found = importlib.metadata.EntryPoints(
            entry_point
            for distribution in importlib.metadata.distributions(path=[directory])
            for entry_point in distribution.entry_points
        )
        return found.select(**params) if params else found

    importlib.metadata.entry_points = limited  # type: ignore[assignment]


def install_recording_from_environment() -> None:
    """Start a sandbox process's recording layer and entry-point limit, as its env asks.

    ``DOCS_TEST_NETWORK_RECORD`` names a file; when it is set the socket entry points are
    replaced by a :class:`RecordingTransport` that appends each attempt to it. When
    ``DOCS_TEST_ENTRY_POINTS_DIR`` is set, entry-point discovery is limited to that directory.
    The guard is not installed here: a sandbox's guard directory does that, or does not.
    """
    record_file = os.environ.get(RECORD_ENV)
    if record_file:
        install_recording(RecordingTransport(record_file))
    entry_points_dir = os.environ.get(ENTRY_POINTS_DIR_ENV)
    if entry_points_dir:
        limit_entry_points(entry_points_dir)


# ---------------------------------------------------------------------------
# The write guard
# ---------------------------------------------------------------------------

#: The sandbox roots the audit hook is enforcing, innermost last; empty means it refuses nothing.
_AUDIT_ROOTS: list[str] = []
#: ``hook``: our hook is registered and has seen the probe event (it was acknowledged).
_AUDIT_STATE = {"hook": False, "acknowledged": False}

#: The private event :func:`install_audit` raises to learn that its hook is really installed.
_PROBE_EVENT = "engrava_docs_test.guard_probe"

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

#: Audit event -> the arguments that name a path it writes: ``(path index, dir_fd index)``.
_WRITE_EVENTS: dict[str, tuple[tuple[int, int | None], ...]] = {
    "os.remove": ((0, 1),),
    "os.rmdir": ((0, 1),),
    "os.mkdir": ((0, 2),),
    "os.truncate": ((0, None),),
    "os.chmod": ((0, 2),),
    "os.chown": ((0, 3),),
    "os.utime": ((0, 3),),
    "os.rename": ((0, 2), (1, 3)),
    "os.link": ((1, 3),),
    "os.symlink": ((1, 2),),
    "shutil.copyfile": ((1, None),),
    "shutil.copymode": ((1, None),),
    "shutil.copystat": ((1, None),),
    "shutil.copytree": ((1, None),),
    "shutil.move": ((0, None), (1, None)),
    "shutil.rmtree": ((0, 1),),
    "shutil.chown": ((0, None),),
    "shutil.make_archive": ((0, None),),
    "shutil.unpack_archive": ((1, None),),
}


def _resolve(path: Any, dir_fd: Any = None) -> str | None:  # noqa: ANN401
    """Return the real path a call names, or ``None`` when it names no path (a descriptor)."""
    if isinstance(path, int):
        return None
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        return None
    if not os.path.isabs(text):  # noqa: PTH117 - the hook stays on os.path, as the process does
        base = None
        if isinstance(dir_fd, int) and dir_fd >= 0:
            try:
                base = os.readlink(f"/proc/self/fd/{dir_fd}")  # noqa: PTH115
            except OSError:
                return None
        text = os.path.join(base or os.getcwd(), text)  # noqa: PTH118, PTH109
    return os.path.realpath(text)


def _database_path(database: Any) -> str | None:  # noqa: ANN401
    """Return the file ``sqlite3.connect`` is asked for, or ``None`` for one that has none."""
    try:
        text = os.fsdecode(os.fspath(database))
    except TypeError:
        return None
    if text in {"", ":memory:"}:
        return None
    if text.startswith("file:"):
        rest = text[len("file:") :].split("?", 1)[0].split("#", 1)[0]
        if rest.startswith("//"):
            rest = rest[2:]
            rest = rest[rest.find("/") :] if "/" in rest else ""
        if rest in {"", ":memory:"}:
            return None
        from urllib.parse import unquote  # only a URI needs it

        text = unquote(rest)
    return _resolve(text)


def _opens_for_writing(mode: Any, flags: Any) -> bool:  # noqa: ANN401
    if isinstance(mode, str) and any(char in mode for char in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _is_inside(resolved: str, root: str) -> bool:
    return resolved == root or resolved.startswith(root + os.sep)


def _refuse_write(event: str, resolved: str) -> None:
    message = f"{AUDIT_MESSAGE} {resolved!r} ({event})"
    sys.stderr.write(message + "\n")
    sys.stderr.flush()
    raise GuardedWriteError(message)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    """The audit hook: refuse a write outside the innermost sandbox root."""
    if event == _PROBE_EVENT:
        _AUDIT_STATE["acknowledged"] = True
        return
    if not _AUDIT_ROOTS:
        return
    targets: list[str | None]
    if event == "open":
        if not _opens_for_writing(args[1], args[2]):
            return
        targets = [_resolve(args[0])]
    elif event == "sqlite3.connect":
        targets = [_database_path(args[0])]
    elif event in _WRITE_EVENTS:
        targets = [
            _resolve(
                args[index],
                args[fd_index] if fd_index is not None and fd_index < len(args) else None,
            )
            for index, fd_index in _WRITE_EVENTS[event]
            if index < len(args)
        ]
    else:
        return
    root = _AUDIT_ROOTS[-1]
    for resolved in targets:
        if resolved is None or resolved == os.devnull or _is_inside(resolved, root):
            continue
        _refuse_write(event, resolved)


def install_audit(root: Path | str) -> Callable[[], None]:
    """Refuse writes outside ``root`` in this process; return a function that stops doing so.

    The audit hook is added once, and stays; what the function pops is the root, so a test
    process that entered a sandbox context is not held to it afterwards. An audit hook that is
    already registered can veto the registration without a word, so the new hook is trusted only
    once it has seen a private probe event: if it has not, nothing is installed, the installed
    flag stays unset, and the function returned does nothing.
    """
    if not _AUDIT_STATE["hook"]:
        _AUDIT_STATE["acknowledged"] = False
        try:
            sys.addaudithook(_audit)
            sys.audit(_PROBE_EVENT)
        except Exception:  # noqa: BLE001, S110 - a refused registration is the same as a silent one
            pass
        _AUDIT_STATE["hook"] = _AUDIT_STATE["acknowledged"]
    if not _AUDIT_STATE["hook"]:
        return lambda: None
    resolved = os.path.realpath(root)
    _AUDIT_ROOTS.append(resolved)

    def stop() -> None:
        _AUDIT_ROOTS.pop()

    return stop


def audit_active() -> bool:
    """Whether the write guard is acknowledged as installed and has a root to hold writes to."""
    return bool(_AUDIT_STATE["hook"] and _AUDIT_ROOTS)


def require_installed() -> None:
    """End the process with status 97 unless both guards are installed, when a guard is required.

    A launcher that requires the guard (``DOCS_TEST_GUARD_REQUIRED=1``) calls this inside the
    interpreter that runs its payload, before the payload: the network guard and the write
    guard must report themselves installed, whatever the startup file did or did not do.
    """
    if os.environ.get(REQUIRED_ENV) != "1":
        return
    missing = [
        name
        for name, installed in (("network guard", is_installed()), ("write guard", audit_active()))
        if not installed
    ]
    if missing:
        sys.stderr.write(
            f"documentation test guard: not installed: {', '.join(missing)}; "
            "the process does not run without it\n"
        )
        sys.stderr.flush()
        os._exit(97)
