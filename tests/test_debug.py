"""Tests for the debug mode: the switch, the log file, and where an error came from.

Switched on with ``--debug`` (or the variable ``SEMANTIC_AGENT_DEBUG``), a
command writes what it does into a log file and, dimmed, onto the error
stream. These tests run commands the way a person would type them, and then
read the log file and what was printed.

``result.stdout`` is what a command prints as its result, ``result.stderr``
what it prints on the error stream, and ``result.output`` both together.
"""

from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent import __version__, debug
from semantic_agent.cli import app
from semantic_agent.workspace import write_manifest

runner = CliRunner()


def _new_project(folder: Path) -> Path:
    """Make ``folder`` a project and return it."""

    created = runner.invoke(app, ["init", "--project", str(folder)])
    assert created.exit_code == 0
    return folder


def _logs_of(project: Path) -> list[Path]:
    """Return the debug logs of a project, oldest first."""

    return sorted((project / ".semantic-space" / "cache" / "logs").glob("*.log"))


# ---------------------------------------------------------------------------
# The switch and the log file
# ---------------------------------------------------------------------------


def test_with_debug_a_command_writes_its_first_and_last_line_into_a_log(tmp_path: Path) -> None:
    project = _new_project(tmp_path)

    result = runner.invoke(app, ["--debug", "status", "--project", str(project)])

    assert result.exit_code == 0
    [log_file] = _logs_of(project)
    assert log_file.name.endswith("_status.log")
    lines = log_file.read_text(encoding="utf-8").splitlines()
    # The first line: the tool, its version, the Python, and the command as typed.
    assert f"command    semantic-agent {__version__} · Python " in lines[0]
    assert lines[0].endswith(f"· status --project {project}")
    assert any(line.endswith(f"command    project: {project}") for line in lines)
    assert "ended with exit status 0 after " in lines[-1]


def test_the_screen_shows_the_same_lines_and_says_where_the_log_is(tmp_path: Path) -> None:
    project = _new_project(tmp_path)

    result = runner.invoke(app, ["--debug", "status", "--project", str(project)])

    [log_file] = _logs_of(project)
    assert f"debug log: {log_file}" in result.stderr
    for line in log_file.read_text(encoding="utf-8").splitlines():
        assert line in result.stderr
    # The lines are on the error stream only: the command's result stays clean.
    assert "ended with exit status" not in result.stdout
    assert "debug log:" not in result.stdout


def test_without_debug_no_log_is_made_and_the_result_is_the_same(tmp_path: Path) -> None:
    project = _new_project(tmp_path)

    plain = runner.invoke(app, ["status", "--project", str(project)])

    assert plain.exit_code == 0
    assert plain.stderr == ""
    assert not (project / ".semantic-space" / "cache" / "logs").exists()

    with_debug = runner.invoke(app, ["--debug", "status", "--project", str(project)])
    assert with_debug.stdout == plain.stdout


def test_the_variable_switches_the_mode_on_for_every_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _new_project(tmp_path)
    monkeypatch.setenv(debug.DEBUG_VARIABLE, "1")

    runner.invoke(app, ["status", "--project", str(project)])
    runner.invoke(app, ["block", "list", "--project", str(project)])

    # A name is the moment the command began, then the command: the part
    # after the 19 characters of the moment says which command it was.
    commands = sorted(log_file.name[20:] for log_file in _logs_of(project))
    assert commands == ["block-list.log", "status.log"]


def test_a_log_is_named_after_the_whole_command(tmp_path: Path) -> None:
    project = _new_project(tmp_path)

    runner.invoke(app, ["--debug", "block", "list", "--project", str(project)])

    [log_file] = _logs_of(project)
    assert log_file.name.endswith("_block-list.log")
    first_line = log_file.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.endswith(f"· block list --project {project}")


def test_outside_a_project_the_log_goes_to_the_system_workspace(
    tmp_path: Path, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # an empty folder: not a project

    result = runner.invoke(app, ["--debug", "status"])

    assert result.exit_code == 1
    [log_file] = sorted((system_home / "logs").glob("*.log"))
    assert f"debug log: {log_file}" in result.stderr
    assert "ended with exit status 1 after " in log_file.read_text(encoding="utf-8")


def test_in_a_chat_the_lines_go_to_the_file_only(tmp_path: Path) -> None:
    project = _new_project(tmp_path)

    # Only a "/" line is typed, so nothing is sent to a model.
    result = runner.invoke(
        app, ["--debug", "chat", "--plain", "--project", str(project)], input="/quit\n"
    )

    [log_file] = _logs_of(project)
    assert "ended with exit status" in log_file.read_text(encoding="utf-8")
    # The chat's display is not torn by debug lines...
    assert "ended with exit status" not in result.output
    assert "· chat --plain" not in result.output
    # ...but the person is told which file to follow from a second terminal.
    assert f"debug log: {log_file}" in result.stderr


# ---------------------------------------------------------------------------
# Where an error came from
# ---------------------------------------------------------------------------


def test_an_error_shows_where_it_came_from_only_in_debug_mode(
    tmp_path: Path, system_home: Path
) -> None:
    # A manifest with a mistake: port 80 is not allowed.
    write_manifest(tmp_path, '[endpoints.main]\nkind = "managed"\nport = 80\n')

    plain = runner.invoke(app, ["status", "--project", str(tmp_path)])
    with_debug = runner.invoke(app, ["--debug", "status", "--project", str(tmp_path)])

    # Without the mode: the one line, as always.
    assert plain.exit_code == 1
    assert "Error:" in plain.stderr
    assert "Traceback" not in plain.output

    # With it: the same line, and below it the traceback of the error.
    assert with_debug.exit_code == 1
    assert plain.stderr in with_debug.stderr
    assert "Traceback (most recent call last)" in with_debug.stderr
    assert "ManifestError" in with_debug.stderr

    # The log has it too. The project could not be loaded, so the log is in
    # the system workspace.
    [log_file] = sorted((system_home / "logs").glob("*.log"))
    text = log_file.read_text(encoding="utf-8")
    assert "Error: " in text
    assert "ManifestError" in text
    assert "ended with exit status 1" in text


def test_an_error_raised_directly_shows_the_calls_that_led_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # not a project: `load_workspace` stops by itself

    result = runner.invoke(app, ["--debug", "status"])

    assert result.exit_code == 1
    assert "is not inside a project" in result.stderr
    assert "Reached by these calls" in result.stderr
    assert "in load_workspace" in result.stderr
    # Only the tool's own files are named, not those of the libraries.
    assert "typer" not in result.stderr.split("Reached by these calls")[1]


def test_a_wrong_command_line_is_logged_with_its_exit_status(
    tmp_path: Path, system_home: Path
) -> None:
    result = runner.invoke(app, ["--debug", "status", "--no-such-option"])

    assert result.exit_code == 2
    [log_file] = sorted((system_home / "logs").glob("*.log"))
    assert "ended with exit status 2 after " in log_file.read_text(encoding="utf-8")


def test_a_bug_is_written_into_the_log_with_its_traceback(system_home: Path) -> None:
    debug.start(["check"], "check", on_screen=False)

    # An error that is not meant for the user stops the command.
    try:
        raise TypeError("a mistake in the code")
    except TypeError:
        debug.end()  # as Typer calls it: while the error is still in flight

    [log_file] = sorted((system_home / "logs").glob("*.log"))
    text = log_file.read_text(encoding="utf-8")
    assert "stopped by an error that is a bug in the tool" in text
    assert "TypeError: a mistake in the code" in text
    assert not debug.is_on()


# ---------------------------------------------------------------------------
# Keeping the logs in order
# ---------------------------------------------------------------------------


def test_only_the_newest_fifty_logs_are_kept(tmp_path: Path) -> None:
    project = _new_project(tmp_path)
    logs_dir = project / ".semantic-space" / "cache" / "logs"
    logs_dir.mkdir(parents=True)
    for number in range(60):
        (logs_dir / f"2020-01-01_00-00-{number:02d}_status.log").write_text("", encoding="utf-8")

    runner.invoke(app, ["--debug", "status", "--project", str(project)])

    names = [log_file.name for log_file in _logs_of(project)]
    assert len(names) == debug.KEPT_LOGS
    # The eleven oldest are gone; the new one is there.
    assert names[0] == "2020-01-01_00-00-11_status.log"
    assert not names[-1].startswith("2020-")


def test_two_commands_begun_in_the_same_second_get_a_file_each(tmp_path: Path) -> None:
    moment = datetime(2026, 11, 19, 4, 41, 58)

    first = debug._new_log_path(tmp_path, moment, "check")
    first.write_text("", encoding="utf-8")
    second = debug._new_log_path(tmp_path, moment, "check")

    assert first.name == "2026-11-19_04-41-58_check.log"
    assert second.name == "2026-11-19_04-41-58_check_2.log"


def test_a_log_that_cannot_be_written_does_not_stop_the_command(tmp_path: Path) -> None:
    project = _new_project(tmp_path)
    # A file stands where the folder for the logs should be.
    cache_dir = project / ".semantic-space" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "logs").write_text("in the way", encoding="utf-8")

    result = runner.invoke(app, ["--debug", "status", "--project", str(project)])

    assert result.exit_code == 0
    assert "The debug log could not be written into" in result.stderr
    assert "Project:" in result.stdout  # the command did its work all the same


def test_a_secret_in_the_shell_never_appears_in_a_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _new_project(tmp_path)
    made_up_key = "sk-made-up-0123456789abcdef"
    monkeypatch.setenv("ANTHROPIC_API_KEY", made_up_key)

    result = runner.invoke(app, ["--debug", "config", "--project", str(project)])

    [log_file] = _logs_of(project)
    assert made_up_key not in log_file.read_text(encoding="utf-8")
    assert made_up_key not in result.output
