"""Build and run synthetic blocks for the controls.

A control builds a sandbox and a block that must fail, runs it through the same functions the
real blocks use, and asserts the failure it expects. The block may be allowed one more
command word (the sandbox ``python``, or ``sleep``) for that control only.
"""

from __future__ import annotations

import os
import shlex
import shutil
import socket
from typing import TYPE_CHECKING

import pytest

from tests.docs import _network_guard
from tests.docs._docs_checks import BlockSpec, Effect, recorders_for
from tests.docs._docs_lines import (
    SYNTHETIC_COMMANDS,
    BlockRun,
    PreparedLine,
    prepare_lines,
    run_lines,
)
from tests.docs._docs_sandbox import Sandbox, make_sandbox, write_launchers
from tests.docs._docs_template import populate_sandbox
from tests.docs._network_guard import (
    AUDIT_MESSAGE,
    GUARD_MESSAGE,
    GuardedNetworkError,
    GuardedWriteError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from tests.docs._docs_lines import Recorder
    from tests.docs._network_guard import RecordingTransport

#: What a control that runs the sandbox ``python`` may start a segment with: the synthetic words
#: (``cd``, ``printf``, ``test``, ``true``, ``false``) and ``python`` besides the documented ones.
WITH_PYTHON = SYNTHETIC_COMMANDS | {"python"}


def synthetic_sandbox(
    path: Path,
    *,
    template: Path | None = None,
    mapped: Mapping[str, str] | None = None,
    extra_python_path: Sequence[Path] = (),
    **launcher_options: bool,
) -> Sandbox:
    """Create a sandbox with launchers, filled from the template when one is given."""
    sandbox = make_sandbox(path, mapped)
    write_launchers(sandbox, extra_python_path=extra_python_path, **launcher_options)
    if template is not None:
        populate_sandbox(template, sandbox)
    return sandbox


def run_synthetic(
    sandbox: Sandbox,
    texts: Sequence[str],
    *,
    allowed: frozenset[str] = WITH_PYTHON,
    label: str = "synthetic.md:1",
    timeout: float = 60.0,
    recorders: Sequence[Recorder] = (),
    extra_env: Mapping[str, str] | None = None,
) -> BlockRun:
    """Prepare and run a synthetic block; a refused line raises before anything runs."""
    prepared = prepare_lines(texts, sandbox, label=label, allowed_commands=allowed)
    return run_lines(
        sandbox, prepared, label=label, recorders=recorders, timeout=timeout, extra_env=extra_env
    )


def run_unchecked(
    sandbox: Sandbox,
    texts: Sequence[str],
    *,
    label: str = "synthetic.md:1",
    timeout: float = 60.0,
) -> BlockRun:
    """Run lines exactly as written, with no static check, to exercise the runtime net.

    A form the grammar refuses can still reach a shell if the grammar is ever widened, or
    wrongly, so the write guard and the check after ``cd`` are tested on forms that do not
    pass it. Never used for a documented line.
    """
    prepared = [PreparedLine(text, text, stops_on_failure=text.startswith("cd ")) for text in texts]
    return run_lines(sandbox, prepared, label=label, timeout=timeout)


def run_with_effects(
    sandbox: Sandbox,
    texts: Sequence[str],
    effects: Sequence[Effect],
    label: str = "synthetic.md:1",
) -> tuple[BlockRun, BlockSpec]:
    """Run lines with the recorders their effects need; return the run and a spec holding them."""
    spec = BlockSpec("synthetic.md", "", "", effects=tuple(effects))
    prepared = prepare_lines(texts, sandbox, label=label)
    run = run_lines(
        sandbox, prepared, label=label, recorders=recorders_for(spec, texts, label), timeout=90.0
    )
    return run, spec


def install_cli_standin(sandbox: Sandbox, body: str) -> None:
    """Replace the ``engrava`` launcher by a shell script; ``"$REAL"`` runs the real one."""
    launcher = sandbox.bin_dir / "engrava"
    real = sandbox.bin_dir / "engrava-real"
    shutil.move(launcher, real)
    launcher.write_text(f"#!/bin/sh\nREAL={shlex.quote(str(real))}\n{body}\n", encoding="utf-8")
    launcher.chmod(0o755)


#: Every socket entry point the guard covers, as :func:`probe_guard_refusals` names them.
GUARDED_ENTRY_POINTS = frozenset(
    {
        "connect",
        "connect_ex",
        "create_connection",
        "sendto",
        "sendmsg",
        "getaddrinfo",
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "getnameinfo",
    }
)

#: A documentation-range address and a name that no resolver answers, for the refusal probes.
_PROBE_ADDRESS = ("192.0.2.1", 80)
_PROBE_NAME = "name.invalid"
_PROBE_TIMEOUT = 0.2


def _refused(action: Callable[[], object]) -> bool:
    """Whether ``action`` was turned away by the guard (any other outcome is a failure)."""
    try:
        action()
    except GuardedNetworkError:
        return True
    except Exception:  # noqa: BLE001 - any other outcome means the guard did not refuse it
        return False
    return False


def probe_guard_refusals() -> dict[str, bool]:
    """Try every guarded socket entry point once; say which the guard refused.

    ``connect``, ``connect_ex`` and ``create_connection`` go to a documentation-range
    address; ``sendto`` and ``sendmsg`` send a datagram to one; the name lookups
    (``getaddrinfo``, ``gethostbyname``, ``gethostbyname_ex``, ``gethostbyaddr`` and
    ``getnameinfo``) ask for a name or address that is not local. Nothing is sent when the guard
    works, and a recording transport underneath it would record an attempt if it did not.

    A process with no guard at all is not probed: every entry point is reported as not refused
    without touching the network, because a connection to a documentation address never
    answers. The connecting calls also carry a short timeout, so a partly guarded process fails
    quickly instead of waiting.
    """
    if not _network_guard.is_installed():
        return dict.fromkeys(GUARDED_ENTRY_POINTS, False)
    results: dict[str, bool] = {}
    with socket.socket() as sock:
        sock.settimeout(_PROBE_TIMEOUT)
        results["connect"] = _refused(lambda: sock.connect(_PROBE_ADDRESS))
        results["connect_ex"] = _refused(lambda: sock.connect_ex(_PROBE_ADDRESS))
    results["create_connection"] = _refused(
        lambda: socket.create_connection(_PROBE_ADDRESS, timeout=_PROBE_TIMEOUT)
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram:
        datagram.settimeout(_PROBE_TIMEOUT)
        results["sendto"] = _refused(lambda: datagram.sendto(b"x", ("192.0.2.1", 53)))
        results["sendmsg"] = _refused(lambda: datagram.sendmsg([b"x"], [], 0, ("192.0.2.1", 53)))
    results["getaddrinfo"] = _refused(lambda: socket.getaddrinfo(_PROBE_NAME, 80))
    results["gethostbyname"] = _refused(lambda: socket.gethostbyname(_PROBE_NAME))
    results["gethostbyname_ex"] = _refused(lambda: socket.gethostbyname_ex(_PROBE_NAME))
    results["gethostbyaddr"] = _refused(lambda: socket.gethostbyaddr("192.0.2.1"))
    results["getnameinfo"] = _refused(lambda: socket.getnameinfo(("192.0.2.1", 80), 0))
    return results


def assert_guard_refuses_all_three_calls(transport: RecordingTransport) -> None:
    """Every socket entry point raises the guard's error; the transport under it sees nothing.

    The probe of :func:`probe_guard_refusals` must find every entry point refused (the three
    connection calls, the two datagram calls and the name lookups), and the recording transport
    underneath the guard must show no attempt.
    """
    refused = probe_guard_refusals()
    assert all(refused.values()), (
        f"the guard did not refuse: {sorted(k for k, v in refused.items() if not v)}"
    )
    assert transport.attempts == []


def assert_autouse_guard_is_active() -> None:
    """The process is guarded, and its environment clean, without the test asking for it.

    A test calls this without requesting the module's fixture, so it fails if that fixture
    stops being ``autouse``. An unguarded process is stopped by the first assertion, which asks
    whether the guard is installed, before any socket is created. The probe then connects to a
    documentation address, and the guard must turn it down with its own error; the write guard
    must refuse to open a file outside the pytest temporary directory for update.
    """
    assert _network_guard.is_installed(), "the network guard is not installed"
    assert _network_guard.audit_active(), "the write guard is not installed"
    assert os.environ.get("ENGRAVA_DISABLE_EXTENSIONS") == "1"
    assert [
        name
        for name in os.environ
        if name.startswith("ENGRAVA_") and name != "ENGRAVA_DISABLE_EXTENSIONS"
    ] == []
    with socket.socket() as sock:
        sock.settimeout(0.2)
        with pytest.raises(GuardedNetworkError, match=GUARD_MESSAGE):
            sock.connect(("192.0.2.1", 80))
    # Opening this very file for update changes nothing if it were allowed; the write guard
    # refuses it, because the file is outside the pytest temporary directory.
    with (
        pytest.raises(GuardedWriteError, match=AUDIT_MESSAGE),
        open(  # noqa: PTH123
            __file__, "r+", encoding="utf-8"
        ),
    ):
        pass
