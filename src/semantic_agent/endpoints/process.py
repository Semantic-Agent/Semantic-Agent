"""Detached local server processes, tracked by a pid file.

A managed server has to outlive the command that starts it, so a later
command can only find it again through a pid recorded on disk. Pids are reused
by the operating system, so a recorded pid is trusted only while the process
behind it still carries the expected marker on its command line.

POSIX only: relies on ``posix_spawn``, signals and ``ps``.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_POLL_INTERVAL_S = 0.05


@dataclass(frozen=True, slots=True)
class ManagedProcess:
    """One detached server process identified by a pid file and a command-line marker.

    Attributes:
        pid_file: Where the pid of the running server is recorded.
        log_file: Receives the server's standard output and error.
        marker: Text unique to this server's command line (for example its
            data directory), used to tell it apart from an unrelated process
            that has since been given the same pid.
    """

    pid_file: Path
    log_file: Path
    marker: str

    def pid(self) -> int | None:
        """Return the pid of the running server, or ``None`` if it is not running.

        A pid file left behind by a server that has exited is removed.
        """

        try:
            pid = int(self.pid_file.read_text(encoding="ascii").strip())
        except (FileNotFoundError, ValueError):
            return None
        if _is_alive(pid) and self.marker in _command_line(pid):
            return pid
        self.pid_file.unlink(missing_ok=True)
        return None

    def spawn(self, command: Sequence[str | Path]) -> int:
        """Start ``command`` in its own session, logging to ``log_file``, and record its pid."""

        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        arguments = [str(part) for part in command]
        pid = os.posix_spawn(
            arguments[0],
            arguments,
            os.environ,
            file_actions=[
                (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
                (
                    os.POSIX_SPAWN_OPEN,
                    1,
                    str(self.log_file),
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    0o644,
                ),
                (os.POSIX_SPAWN_DUP2, 1, 2),
            ],
            setsid=True,
        )
        self.pid_file.write_text(f"{pid}\n", encoding="ascii")
        return pid

    def terminate(self, *, timeout_s: float = 10.0) -> None:
        """Stop the server if it is running: ask politely, then force after ``timeout_s``."""

        pid = self.pid()
        if pid is None:
            return
        _signal(pid, signal.SIGTERM)
        if not _wait_until_gone(pid, timeout_s):
            _signal(pid, signal.SIGKILL)
            _wait_until_gone(pid, timeout_s)
        self.pid_file.unlink(missing_ok=True)

    def log_tail(self, lines: int = 20) -> str:
        """Return the last ``lines`` lines the server wrote, for error reports."""

        try:
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return ""
        return "\n".join(text.splitlines()[-lines:])


def _is_alive(pid: int) -> bool:
    """Report whether ``pid`` is a live process, reaping it if it is our exited child."""

    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass  # started by an earlier command, so not ours to reap
    else:
        if reaped == pid:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, but belongs to another user
    return True


def _command_line(pid: int) -> str:
    """Return the command line of ``pid``, or an empty string if it cannot be read."""

    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        pass  # no procfs (macOS, BSD) or the process is gone; fall back to ps
    else:
        return raw.replace(b"\0", b" ").decode(errors="replace").strip()
    try:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip()


def _signal(pid: int, signum: signal.Signals) -> None:
    # The process may exit between the liveness check and the signal.
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signum)


def _wait_until_gone(pid: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while _is_alive(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_INTERVAL_S)
    return True
