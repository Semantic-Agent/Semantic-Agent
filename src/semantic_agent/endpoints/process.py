"""Start a server program in the background, find it again later, and stop it.

The problem this file solves
----------------------------
``semantic-agent endpoint up`` starts a database server and then *exits*, but
the server must keep running. Minutes later, ``semantic-agent endpoint down``
is a brand-new program that has to find that same server and stop it.

How we find the server again
----------------------------
Every running program has a number, its "process id" (pid). When we start
the server we write its pid into a small text file, the "pid file". Later
commands read the number back from that file.

Why the pid alone is not enough
-------------------------------
The operating system re-uses pids. If our server stopped (a crash, a reboot)
and the pid file was left behind, the same number may now belong to a
completely different program, perhaps your editor. Stopping "pid 1234"
blindly could kill the wrong program.

So before trusting a pid we look at the command line of the process that has
it. Our server was started with the path of its own data folder on its
command line, and no other program has that. We call this text the
"marker". The server counts as running only if a process with the recorded
pid exists AND its command line contains the marker.

A program that has only just started
------------------------------------
For a very short moment after a program is started, the operating system
shows an empty command line for it: the process is there, but what it was
started with is not filled in yet. ``endpoint up`` looks at the server
straight after starting it, so it can meet that moment. An empty command
line of a process that exists is therefore read again a little later
(``_command_line_once_shown``), before we decide that it is not our server.

Not losing the pid file while the server runs
---------------------------------------------
The pid file is our only handle on a running server. So:

* a server whose pid cannot be written down is stopped again at once;
* a pid file that is out of date is removed only if it still holds what we
  read from it: another program may have started the server anew meanwhile
  and written the new pid;
* after a stop, the pid file is kept if the server is, against all
  expectation, still there.

Finding a server whose pid file is lost
---------------------------------------
The pid file is in the cache, and can still get lost while the server runs:
somebody tidies the cache up, or a program that syncs folders removes the
file. The server is then still there, holding its port. ``find_again`` looks
for it among the running processes and writes the pid file anew.

Here there is no recorded pid to start from, so the marker alone would be
far too little: an editor that has a file of the data folder open carries
the marker too. ``find_again`` therefore takes a process for our server only
if it was plainly started the way ``start`` starts one; its docstring lists
what must hold. Anything less certain is left alone.

Leaving the server running
--------------------------
The server is started with ``subprocess.Popen``, which gives back an object
that stands for the new process. ``Popen`` is made for helper programs that
one waits for: when such an object is thrown away while its program still
runs, Python gives a warning. We leave the server running on purpose, so we
keep the object for as long as this Python program runs
(``_started_by_this_program``).

This file works on Linux and macOS. It does not work on Windows.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from semantic_agent.debug import DETAIL

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs. `Sequence` means "a list or a tuple".
if TYPE_CHECKING:
    from collections.abc import Sequence

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# While waiting for the server to stop, check this often (in seconds).
_CHECK_EVERY_S = 0.05

# How long to wait, at most, for a just-started program to show its command
# line (in seconds). It normally appears within a few thousandths of a second.
_COMMAND_LINE_WAIT_S = 0.5

# The servers that this very Python program has started, by pid (see "Leaving
# the server running" at the top of the file). A server leaves this list once
# it has finished and we have asked how it ended (`_collect_if_our_child`).
#
# What is still in the list when the program ends is a server left running
# on purpose. Python says nothing about it then, unless it was asked to show
# every warning (`python -X dev` or `python -W error`).
_started_by_this_program: dict[int, subprocess.Popen[bytes]] = {}


@dataclass(frozen=True)
class ManagedProcess:
    """One background server, known by its pid file and its marker."""

    pid_file: Path  # small text file holding the server's pid
    log_file: Path  # everything the server prints goes into this file
    marker: str  # text found only on our server's command line (see top of file)

    def running_pid(self) -> int | None:
        """Return the pid of our server if it is running, otherwise ``None``."""

        # Step 1: read the pid from the pid file.
        try:
            text = self.pid_file.read_text(encoding="ascii")
            pid = int(text.strip())
        except FileNotFoundError:
            log.log(DETAIL, "there is no pid file %s: no server of ours is running", self.pid_file)
            return None  # no pid file: the server was never started, or was stopped
        except ValueError:
            log.debug("the pid file %s holds no number: taken as 'not running'", self.pid_file)
            return None  # the file does not contain a number: treat as not running

        # Step 2: is the process with this pid really our server? A server
        # that has only just started may not show its command line yet, so
        # we use the reader that waits a moment for it.
        if self.marker in _command_line_once_shown(pid):
            log.log(DETAIL, "the pid file %s names pid %d: it is our server", self.pid_file, pid)
            return pid

        # Step 3: it is not. Either the server has exited, or the pid now
        # belongs to another program. In both cases the pid file is out of
        # date, so remove it. We never touch the other program.
        _collect_if_our_child(pid)
        log.debug(
            "the pid file %s names pid %d, which is not our server (any more): the file is removed",
            self.pid_file,
            pid,
        )
        self._remove_pid_file_if_it_still_holds(text)
        return None

    def _remove_pid_file_if_it_still_holds(self, text: str) -> None:
        """Remove the pid file, unless it has been written anew since we read ``text`` from it.

        While we looked at the pid, another program may have started the
        server anew and written the new pid into the file. That record is
        the only handle on the new server, and must stay.
        """

        try:
            if self.pid_file.read_text(encoding="ascii") == text:
                self.pid_file.unlink(missing_ok=True)  # missing_ok: no error if already gone
        except FileNotFoundError:
            pass  # removed already

    def command_line(self) -> str:
        """Return the command line our server was started with, or "" if it is not running.

        Example result: ``"/usr/bin/oxigraph serve --location /data/store"``.
        """

        pid = self.running_pid()
        if pid is None:
            return ""
        return _command_line(pid)

    def find_again(self, command: Sequence[str | Path]) -> int | None:
        """Look for our server among the running processes, and write its pid file anew.

        This is for a server whose pid file was lost (see the top of the
        file). ``command`` is the command that ``start`` was given.

        A process is taken for our server only if all of this holds:

        * it belongs to the user who runs this program;
        * its program has the same file name as the one in ``command``, and
          its arguments are those of ``command``, each one exactly;
        * it leads a session of its own. ``start`` starts every server so; a
          program that somebody typed into a terminal does not;
        * it is the only process of which all this holds.

        Returns:
            The pid of the server, now in the pid file again, or ``None`` if
            no process is certain to be our server. On a system without
            /proc (macOS) nothing is looked for, and the answer is ``None``.
        """

        wanted = [str(part) for part in command]

        found = []
        for pid in _pids_of_this_user():
            arguments = _arguments(pid)
            if arguments is None:
                continue  # the process has ended, or shows no arguments
            same_program = Path(arguments[0]).name == Path(wanted[0]).name
            if same_program and arguments[1:] == wanted[1:] and _leads_its_own_session(pid):
                found.append(pid)

        if len(found) != 1:
            log.debug(
                "looked for a server of ours without a pid file: %d process(es) fit, so none "
                "is taken",
                len(found),
            )
            return None

        pid = found[0]
        try:
            self.pid_file.parent.mkdir(parents=True, exist_ok=True)
            self.pid_file.write_text(f"{pid}\n", encoding="ascii")
        except OSError as error:
            # Without a pid file we have no handle on it: it is not taken.
            log.debug("found our server as pid %d, but cannot write its pid file: %s", pid, error)
            return None
        log.debug(
            "found our server again as pid %d: its pid file %s was lost and is written anew",
            pid,
            self.pid_file,
        )
        return pid

    def start(self, command: Sequence[str | Path]) -> int:
        """Run ``command`` in the background, write the pid file, return the pid.

        ``command`` is the program followed by its arguments, for example
        ``["/usr/bin/oxigraph", "serve", "--bind", "127.0.0.1:7878"]``.
        """

        # Make sure the folders for our two files exist.
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        # The operating system wants every part of the command as text.
        arguments = [str(part) for part in command]

        # Every program has three standard "streams":
        #   input         (normally the keyboard)
        #   normal output (normally the screen)
        #   error output  (normally the screen)
        # A background server must not use our keyboard and screen. So it gets
        # no input, and everything it prints goes into the log file.
        #
        # "wb" opens the log file for writing, creates it if it is missing and
        # empties it first. The server gets its own connection to the file, so
        # we can close ours as soon as the server has been started.
        with self.log_file.open("wb") as server_log:
            # Start the program. `Popen` returns at once with an object that
            # stands for the new process; it does not wait for the program
            # to finish.
            #
            # `start_new_session=True` puts the server in its own "session",
            # detached from the terminal. Without it, closing the terminal
            # window (or pressing Ctrl+C) would stop the server too.
            process = subprocess.Popen(
                arguments,  # the program to run, followed by its arguments
                stdin=subprocess.DEVNULL,  # no input
                stdout=server_log,  # normal output goes to the log file
                stderr=subprocess.STDOUT,  # errors go to the same place as the output
                start_new_session=True,
            )

        # Keep the object, so that Python does not warn that the server is
        # left running (see the top of the file).
        _started_by_this_program[process.pid] = process

        # Remember the pid for later commands.
        try:
            self.pid_file.write_text(f"{process.pid}\n", encoding="ascii")
        except OSError:
            # The pid could not be written down (the disk is full, say).
            # Without it no later command could find the server, so it is
            # not left running: stop it, and pass the error on.
            process.terminate()  # the polite request, as in `stop`
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()  # it ignored the request: stop it at once
                process.wait()
            del _started_by_this_program[process.pid]
            raise
        log.log(
            DETAIL,
            "started the server as pid %d: %s\nits pid is kept in %s\nwhat it prints goes to %s",
            process.pid,
            " ".join(arguments),
            self.pid_file,
            self.log_file,
        )
        return process.pid

    def stop(self, *, timeout_s: float = 10.0) -> None:
        """Stop the server if it is running. Does nothing if it is not."""

        pid = self.running_pid()
        if pid is None:
            log.log(DETAIL, "no server of ours is running (%s): nothing to stop", self.pid_file)
            return

        # First ask politely. SIGTERM means "please finish your work and
        # exit"; the server can still save its data and close its files.
        asked_at = time.monotonic()
        _send_signal(pid, signal.SIGTERM)
        stopped = _wait_until_gone(pid, timeout_s)

        if stopped:
            log.debug(
                "asked the server (pid %d) to stop; it was gone after %.2f s",
                pid,
                time.monotonic() - asked_at,
            )
        else:
            # It ignored the request for too long. SIGKILL stops a process
            # immediately; the process cannot refuse it.
            log.debug(
                "asked the server (pid %d) to stop; it was still there after %g s, so it is "
                "stopped at once (SIGKILL)",
                pid,
                timeout_s,
            )
            _send_signal(pid, signal.SIGKILL)
            _wait_until_gone(pid, timeout_s)

        # Look once more. The server is gone, so this finds the pid file out
        # of date and removes it. Should the server still be there, the pid
        # file stays: it is what a later command finds and stops it by.
        self.running_pid()

    def last_log_lines(self, count: int = 20) -> str:
        """Return the last lines the server printed, to show in error messages."""

        try:
            # errors="replace": if the log contains bytes that are not valid
            # text, show a placeholder character instead of failing.
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return ""
        lines = text.splitlines()
        return "\n".join(lines[-count:])


def _wait_until_gone(pid: int, timeout_s: float) -> bool:
    """Wait up to ``timeout_s`` seconds for process ``pid`` to disappear.

    Returns True once the process no longer exists, False if we gave up.

    We wait until the process is *completely* gone, not merely shutting down.
    Only then has it released its network port, so that a new server can be
    started on the same port straight away.
    """

    # time.monotonic() is a clock that only goes forward, which makes it
    # the right clock for measuring how long we have waited.
    give_up_at = time.monotonic() + timeout_s

    while _process_exists(pid):
        if time.monotonic() >= give_up_at:
            return False
        time.sleep(_CHECK_EVERY_S)
    return True


def _process_exists(pid: int) -> bool:
    """Return True if a process with this pid exists right now."""

    # If the process has finished and we started it ourselves, remove its
    # leftover record first (see `_collect_if_our_child`). Otherwise the
    # check below would still find that record and say "exists".
    _collect_if_our_child(pid)

    # Signal number 0 is special: nothing is sent, the operating system only
    # checks whether we *could* send a signal to this pid.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False  # there is no process with this pid
    except PermissionError:
        return True  # it exists, but belongs to another user
    return True


def _command_line_once_shown(pid: int) -> str:
    """Return the command line of process ``pid``, waiting a moment if it is not shown yet.

    An empty command line can mean three things:

    * there is no process with this pid;
    * the process has finished, and only its leftover record remains;
    * the process has only just started (see the top of this file).

    Only the last one is worth waiting for. So we go on reading while the
    process exists, and give up after ``_COMMAND_LINE_WAIT_S`` seconds.

    Returns "" if no command line appeared.
    """

    started = time.monotonic()
    give_up_at = started + _COMMAND_LINE_WAIT_S
    was_empty = False  # for the debug log: did we meet that moment?

    while True:
        command_line = _command_line(pid)
        if command_line:
            if was_empty:
                log.log(
                    DETAIL,
                    "the command line of pid %d was empty at first; it showed after %.2f s",
                    pid,
                    time.monotonic() - started,
                )
            return command_line

        # Empty. If the process is gone, or we have waited long enough,
        # there is nothing more to wait for.
        if not _process_exists(pid):
            return ""
        if time.monotonic() >= give_up_at:
            log.debug(
                "pid %d exists, but showed no command line within %g s",
                pid,
                _COMMAND_LINE_WAIT_S,
            )
            return ""
        was_empty = True
        time.sleep(_CHECK_EVERY_S)


def _command_line(pid: int) -> str:
    """Return the command line of process ``pid``, or "" if there is none.

    Example result: ``"/usr/bin/oxigraph serve --location /data/store"``.
    """

    # Linux offers a quick way. If it gives no answer (we are on macOS, or no
    # process has this pid), ask the `ps` program, which works everywhere.
    command_line = _command_line_from_proc(pid)
    if command_line is None:
        command_line = _command_line_from_ps(pid)
    return command_line


def _command_line_from_proc(pid: int) -> str | None:
    """Read a command line the Linux way. Returns None if that is not possible.

    On Linux, the system offers a file with the command line of every
    process: /proc/<pid>/cmdline.
    """

    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None  # no /proc folder (macOS), or no process with this pid

    # In that file the arguments are separated by zero bytes, not spaces.
    return raw.replace(b"\0", b" ").decode(errors="replace").strip()


def _arguments(pid: int) -> list[str] | None:
    """Return the arguments process ``pid`` was started with, or None if they cannot be read.

    The first one is the program itself. Unlike ``_command_line``, this
    gives each argument on its own, exactly as it was: in /proc/<pid>/cmdline
    they are separated by zero bytes. (In the text that ``ps`` prints they
    are separated by spaces, and a path may hold a space itself.) So this
    works on Linux only.
    """

    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None  # no /proc folder (macOS), or no process with this pid
    if not raw:
        return None  # a process that has finished, or one of the system's own
    # `os.fsdecode` turns bytes into text the way Python does for file names.
    return [os.fsdecode(part) for part in raw.rstrip(b"\0").split(b"\0")]


def _pids_of_this_user() -> list[int]:
    """Return the pids of the running processes of the user who runs this program.

    On Linux every process has a folder /proc/<pid>, owned by its user. On a
    system without /proc the list is empty.
    """

    pids = []
    try:
        folders = list(Path("/proc").iterdir())
    except OSError:
        return []  # no /proc folder (macOS)
    for folder in folders:
        if not folder.name.isdigit():
            continue  # /proc holds other things as well
        try:
            if folder.stat().st_uid == os.getuid():
                pids.append(int(folder.name))
        except OSError:
            continue  # the process ended while we were looking
    return pids


def _leads_its_own_session(pid: int) -> bool:
    """Return True if process ``pid`` is the first process of its session.

    A session carries the pid of its first process (see ``start``, which
    puts every server into a session of its own).
    """

    try:
        return os.getsid(pid) == pid
    except OSError:
        return False  # the process has ended, or belongs to another user


def _command_line_from_ps(pid: int) -> str:
    """Read a command line with the standard ``ps`` program.

    Returns "" if there is no such process or ``ps`` is not installed.
    """

    # The options mean:
    #   -p PID       only this process
    #   -o command=  print only the command line, without a header line
    #   -ww          do not cut long lines short
    try:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "command="],
            capture_output=True,  # collect what ps prints instead of showing it
            text=True,  # give us text, not raw bytes
            check=False,  # ps exits with an error when the pid does not exist; that is fine
        )
    except OSError:
        return ""  # the ps program itself is not available
    return result.stdout.strip()


def _send_signal(pid: int, signal_number: signal.Signals) -> None:
    """Send a signal to process ``pid``.

    Despite its name, `os.kill` sends any signal; it does not necessarily kill.
    """

    try:
        os.kill(pid, signal_number)
    except ProcessLookupError:
        # The process exited in the split second since we last checked.
        # That is what we wanted anyway.
        pass


def _collect_if_our_child(pid: int) -> None:
    """Tidy up after a finished process that this Python program started itself.

    When a process ends, the operating system keeps a tiny record of it (a
    "zombie") until the program that started it asks how it ended. This
    function asks, which removes the record.

    It only matters when one Python program both starts and stops the server,
    as the tests do. On the command line, ``endpoint up`` has long exited by
    the time the server stops, and the operating system tidies up by itself.
    """

    process = _started_by_this_program.get(pid)
    if process is None:
        # The process was not started by this Python program (or is already
        # tidied up), so there is nothing for us to do.
        return

    # `poll` does not wait: it answers None at once if the process is still
    # running. Any other answer means it has finished, and the record is gone.
    if process.poll() is not None:
        del _started_by_this_program[pid]
