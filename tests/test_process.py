"""Tests for starting, finding and stopping a background process.

These tests do not need Oxigraph. As a stand-in for a server they start a
tiny Python program that just sleeps. The "marker" (see ``process.py``) is a
made-up word passed to that program as an extra argument, so that it shows up
on the program's command line.
"""

import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from semantic_agent.endpoints import process as process_module
from semantic_agent.endpoints.process import ManagedProcess

MARKER = "semantic-agent-test-marker"

# A stand-in server: says "ready", then sleeps until it is stopped.
SLEEPER = "print('ready', flush=True); import time; time.sleep(60)"

# The same, but it ignores the polite request to stop (SIGTERM).
STUBBORN_SLEEPER = (
    "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print('ready', flush=True); import time; time.sleep(60)"
)


@pytest.fixture
def background(tmp_path: Path) -> Iterator[ManagedProcess]:
    """A ManagedProcess with its files in a temporary folder; stopped after the test."""

    managed = ManagedProcess(
        pid_file=tmp_path / "state" / "server.pid",
        log_file=tmp_path / "state" / "server.log",
        marker=MARKER,
    )
    yield managed
    managed.stop(timeout_s=2)


def start_and_wait_until_ready(managed: ManagedProcess, program_text: str) -> int:
    """Start the stand-in server and wait until it has printed "ready"."""

    pid = managed.start([sys.executable, "-c", program_text, MARKER])

    give_up_at = time.monotonic() + 10
    while "ready" not in managed.last_log_lines():
        assert time.monotonic() < give_up_at, "the stand-in server did not start"
        time.sleep(0.02)
    return pid


def test_process_that_was_never_started_is_not_running(background: ManagedProcess) -> None:
    assert background.running_pid() is None
    assert background.last_log_lines() == ""
    background.stop()  # stopping it anyway is harmless


def test_started_process_is_found_again_and_can_be_stopped(background: ManagedProcess) -> None:
    pid = start_and_wait_until_ready(background, SLEEPER)

    assert background.running_pid() == pid
    assert background.pid_file.read_text(encoding="ascii").strip() == str(pid)
    assert background.last_log_lines() == "ready"  # its output went to the log file

    background.stop()

    assert background.running_pid() is None
    assert not background.pid_file.exists()


def test_started_process_is_detached_from_the_terminal(background: ManagedProcess) -> None:
    pid = start_and_wait_until_ready(background, SLEEPER)

    # Every process belongs to a "session"; a terminal window and the programs
    # started in it share one, and closing the window stops them all. The
    # server is in a session of its own, which carries the server's own pid.
    assert os.getsid(pid) == pid
    assert os.getsid(pid) != os.getsid(0)  # 0 means: this test run


def test_stopped_process_is_no_longer_kept(background: ManagedProcess) -> None:
    # While a server runs, the object that stands for it is kept, so that
    # Python does not warn about a program left running (see `process.py`).
    pid = start_and_wait_until_ready(background, SLEEPER)
    assert pid in process_module._started_by_this_program

    background.stop()

    assert pid not in process_module._started_by_this_program


def test_process_with_the_same_pid_but_another_command_line_is_not_ours(
    background: ManagedProcess,
) -> None:
    # The pid file points at a live process (this test run), but its command
    # line does not contain the marker.
    background.pid_file.parent.mkdir(parents=True)
    background.pid_file.write_text(f"{os.getpid()}\n", encoding="ascii")

    assert background.running_pid() is None
    assert not background.pid_file.exists()  # the outdated pid file was removed


def test_server_whose_command_line_is_not_shown_yet_is_still_ours(
    background: ManagedProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # For a moment after a program starts, the operating system shows an
    # empty command line for it. Here the first reading is made empty on
    # purpose, so the test does not depend on meeting that moment by chance.
    pid = start_and_wait_until_ready(background, SLEEPER)
    real_command_line = process_module._command_line
    readings: list[str] = []

    def empty_the_first_time(asked_pid: int) -> str:
        readings.append("" if not readings else real_command_line(asked_pid))
        return readings[-1]

    monkeypatch.setattr(process_module, "_command_line", empty_the_first_time)

    # The server is found, and the pid file that leads to it is kept.
    assert background.running_pid() == pid
    assert background.pid_file.exists()
    assert readings[0] == "" and MARKER in readings[1]


def test_process_that_never_shows_a_command_line_is_not_ours(
    background: ManagedProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The pid file points at a live process whose command line stays empty.
    # After a short wait it counts as not ours, and it is left alone.
    background.pid_file.parent.mkdir(parents=True)
    background.pid_file.write_text(f"{os.getpid()}\n", encoding="ascii")
    monkeypatch.setattr(process_module, "_command_line", lambda _pid: "")
    monkeypatch.setattr(process_module, "_COMMAND_LINE_WAIT_S", 0.1)

    assert background.running_pid() is None
    assert not background.pid_file.exists()


def test_process_that_ignores_the_polite_request_is_stopped_by_force(
    background: ManagedProcess,
) -> None:
    start_and_wait_until_ready(background, STUBBORN_SLEEPER)

    # Give it only a short time to obey before force is used.
    background.stop(timeout_s=0.3)

    assert background.running_pid() is None


# ----- the pid file is the handle on the server: it is not lost while the server runs ----


def test_server_whose_pid_cannot_be_recorded_is_not_left_running(
    background: ManagedProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    def disk_is_full(_path: Path, *_arguments: object, **_named: object) -> int:
        raise OSError("No space left on device")

    monkeypatch.setattr(Path, "write_text", disk_is_full)  # the pid file cannot be written

    with pytest.raises(OSError, match="No space left"):
        background.start([sys.executable, "-c", SLEEPER, MARKER])

    # No later command could find the server without its pid file, so it was
    # stopped again: this program has started nothing that still runs.
    still_running = [
        server
        for server in process_module._started_by_this_program.values()
        if server.poll() is None
    ]
    assert still_running == []


def test_outdated_pid_is_not_removed_once_a_newer_server_is_recorded(
    background: ManagedProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The pid file names a server that has stopped. While we look at that
    # pid, another program starts the server anew and records the new pid.
    # (The pid of this test run stands in for the new server's.)
    no_such_pid = 2**31 - 1
    background.pid_file.parent.mkdir(parents=True)
    background.pid_file.write_text(f"{no_such_pid}\n", encoding="ascii")
    look_at = process_module._command_line_once_shown

    def a_newer_server_is_recorded_meanwhile(pid: int) -> str:
        background.pid_file.write_text(f"{os.getpid()}\n", encoding="ascii")
        return look_at(pid)

    with monkeypatch.context() as patched:
        patched.setattr(
            process_module, "_command_line_once_shown", a_newer_server_is_recorded_meanwhile
        )
        assert background.running_pid() is None  # the pid we looked at is not running

    # The record of the newer server was not taken for the outdated one.
    assert background.pid_file.read_text(encoding="ascii") == f"{os.getpid()}\n"


def test_server_that_could_not_be_stopped_keeps_its_pid_file(
    background: ManagedProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = start_and_wait_until_ready(background, SLEEPER)

    # Neither the polite request nor the forced stop reaches the server.
    with monkeypatch.context() as patched:
        patched.setattr(process_module, "_send_signal", lambda _pid, _signal: None)
        background.stop(timeout_s=0.1)

    # It still runs, so the pid file that leads to it is kept.
    assert background.running_pid() == pid


def test_last_log_lines_returns_only_the_end_of_the_log(background: ManagedProcess) -> None:
    background.log_file.parent.mkdir(parents=True)
    background.log_file.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    assert background.last_log_lines(count=2) == "three\nfour"


def test_both_ways_of_reading_a_command_line_agree(background: ManagedProcess) -> None:
    pid = start_and_wait_until_ready(background, SLEEPER)

    # `ps` exists on Linux and macOS alike.
    from_ps = process_module._command_line_from_ps(pid)
    assert MARKER in from_ps

    # The /proc way only exists on Linux; there it must give the same answer.
    from_proc = process_module._command_line_from_proc(pid)
    if from_proc is not None:
        assert from_proc == from_ps


def test_command_line_of_a_pid_that_does_not_exist_is_empty() -> None:
    # Pid numbers have an upper limit far below this one, so no process has it.
    no_such_pid = 2**31 - 1

    assert process_module._command_line(no_such_pid) == ""
