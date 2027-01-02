"""Tests for the debug mode: the switch, the log file, and where an error came from.

Switched on with ``--debug`` (or the variable ``SEMANTIC_AGENT_DEBUG``), a
command writes what it does into a log file and, dimmed, onto the error
stream. These tests run commands the way a person would type them, and then
read the log file and what was printed.

``result.stdout`` is what a command prints as its result, ``result.stderr``
what it prints on the error stream, and ``result.output`` both together.
"""

import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent import __version__, debug, lock
from semantic_agent.agents import AGENTS, FINISH, ProviderError, Reply, ToolAnswer, ToolSpec
from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver, EndpointError, driver_for
from semantic_agent.endpoints.process import ManagedProcess
from semantic_agent.lock import LockError, project_lock
from semantic_agent.ontology.snapshot import forget_snapshots
from semantic_agent.settings import ModelConfig
from semantic_agent.tools import default_registry
from semantic_agent.workspace import Workspace, space_dir, write_manifest
from standin import StandIn, claude_stream, openai_answer, responses_answer

runner = CliRunner()


def _new_project(folder: Path) -> Path:
    """Make ``folder`` a project and return it."""

    created = runner.invoke(app, ["init", "--project", str(folder)])
    assert created.exit_code == 0
    return folder


def _logs_of(project: Path) -> list[Path]:
    """Return the debug logs of a project, oldest first."""

    return sorted((project / ".semantic-space" / "cache" / "logs").glob("*.log"))


def _newest_log(folder: Path) -> str:
    """Return the text of the newest debug log in the folder ``folder``.

    The newest is the file written last. (The names would not do: two
    commands begun in the same second sort by the command's name.)
    """

    logs = sorted(folder.glob("*.log"), key=lambda log_file: log_file.stat().st_mtime_ns)
    return logs[-1].read_text(encoding="utf-8")


# A small ontology, for the tests that need one in a project.
LIBRARY = (
    "@prefix : <http://example.org/lib#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    ":Book a owl:Class .\n"
)

# What "another program" runs in the tests of the lock: take the lock of the
# workspace named on its command line, say so, and hold it until its input
# is closed.
HOLD_THE_LOCK = """
import sys
from pathlib import Path
from semantic_agent.lock import project_lock

with project_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    sys.stdin.read()
"""


def _another_program_with_the_lock(space: Path) -> subprocess.Popen[str]:
    """Start another program that holds the lock of the workspace ``space``."""

    program = subprocess.Popen(
        [sys.executable, "-c", HOLD_THE_LOCK, str(space)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert program.stdout is not None
    assert program.stdout.readline().strip() == "locked"  # wait until it has the lock
    return program


def _let_go(program: subprocess.Popen[str]) -> None:
    """Make the other program give the lock back, and wait until it has ended.

    This is the one place that stops the other program. A test calls it in a
    ``finally``, so that the program is stopped and its pipes are closed
    even when the test fails half-way; a program left running would keep
    the lock, and its open pipes would show as warnings in a later test.
    """

    assert program.stdin is not None
    assert program.stdout is not None
    # The program ends when its input is closed. A test may have closed it
    # already (one does so from a timer).
    if not program.stdin.closed:
        program.stdin.close()
    program.wait(timeout=10)
    program.stdout.close()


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
    assert any(f"command    project: {project}; ontologies: none; " in line for line in lines)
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


def test_a_log_whose_folder_is_taken_away_half_way_does_not_stop_the_command(
    tmp_path: Path, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _new_project(tmp_path)
    logs_dir = project / ".semantic-space" / "cache" / "logs"
    make_the_log = debug.log_into

    def make_the_log_then_take_its_folder_away(cache_dir: Path, *, announce: bool = True) -> None:
        make_the_log(cache_dir, announce=announce)
        # As when the cache folder is deleted while the command runs.
        shutil.rmtree(logs_dir)

    monkeypatch.setattr(debug, "log_into", make_the_log_then_take_its_folder_away)

    result = runner.invoke(app, ["--debug", "status", "--project", str(project)])

    assert result.exit_code == 0, result.output
    assert "Project:" in result.stdout  # the command did its work all the same
    # The person is told once, and the log is not made anew anywhere.
    assert result.stderr.count(f"The debug log {logs_dir}") == 1
    assert not logs_dir.exists()
    assert not (system_home / "logs").exists()
    assert not debug.is_on()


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


# A key pasted into a settings file by mistake. The tests below make sure it
# reaches no log and no screen. (It is short: pydantic quotes a long value
# only in part.)
KEY_IN_A_FILE = "sk-FAKE-0123456789"


@pytest.mark.parametrize(
    "model_table",
    [
        # A field the table does not have: pydantic quotes its value.
        f'[models.local]\nprovider = "openai"\nmodel = "qwen"\napi_key = "{KEY_IN_A_FILE}"\n',
        # A rule over two fields: pydantic quotes the whole table, whose
        # last field holds the key, as the password of an address.
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
        f'base_url = "http://u:{KEY_IN_A_FILE}@h"\n',  # OpenAI itself takes no address
    ],
)
def test_a_value_in_a_settings_file_with_a_mistake_reaches_no_log(
    tmp_path: Path, system_home: Path, model_table: str
) -> None:
    # The mistake is in the system settings file, then in a project's manifest.
    (system_home / "config.toml").write_text(model_table, encoding="utf-8")
    in_the_system_file = runner.invoke(app, ["--debug", "config"])
    (system_home / "config.toml").unlink()
    write_manifest(tmp_path, model_table)
    in_the_manifest = runner.invoke(app, ["--debug", "config", "--project", str(tmp_path)])

    # The table is left out, and both commands say which, without the value...
    for result in (in_the_system_file, in_the_manifest):
        assert result.exit_code == 0, result.output
        assert "Left out: [models.local] in " in result.stdout
        assert KEY_IN_A_FILE not in result.output
    # ...and each log says that it was left out, and holds no value either.
    for folder in (system_home / "logs", tmp_path / ".semantic-space" / "cache" / "logs"):
        text = _newest_log(folder)
        assert "left out, and not to be used: [models.local] in " in text
        assert KEY_IN_A_FILE not in text


def test_a_mistake_outside_a_models_table_still_stops_a_command_and_reaches_no_log(
    tmp_path: Path, system_home: Path
) -> None:
    # A table the file may not hold: pydantic quotes what it holds.
    (system_home / "config.toml").write_text(
        f'[keys]\nopenai = "{KEY_IN_A_FILE}"\n', encoding="utf-8"
    )

    result = runner.invoke(app, ["--debug", "config"])

    # The command says where the mistake is, and where the error came from...
    assert result.exit_code == 1
    assert "keys" in result.stderr and "Traceback" in result.stderr
    assert KEY_IN_A_FILE not in result.output
    # ...and the log does not hold the value.
    assert KEY_IN_A_FILE not in _newest_log(system_home / "logs")


def test_a_bug_with_a_value_of_a_settings_file_is_logged_without_the_value(
    system_home: Path,
) -> None:
    debug.start(["config"], "config", on_screen=False)

    # A bug: an error of pydantic, about a value from a file, that nothing catches.
    try:
        ModelConfig.model_validate({"provider": "openai", "model": "x", "api_key": KEY_IN_A_FILE})
    except ValidationError:
        debug.end()  # as Typer calls it: while the error is still in flight

    [log_file] = sorted((system_home / "logs").glob("*.log"))
    text = log_file.read_text(encoding="utf-8")
    assert "stopped by an error that is a bug in the tool" in text
    assert "api_key" in text  # where the mistake is, is still written
    assert KEY_IN_A_FILE not in text


def test_a_log_file_is_readable_by_its_owner_only(tmp_path: Path) -> None:
    project = _new_project(tmp_path)

    runner.invoke(app, ["--debug", "status", "--project", str(project)])

    [log_file] = _logs_of(project)
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# Step 2: the settings, the project, the lock, state.json
# ---------------------------------------------------------------------------
#
# From here on most tests look at the detailed level (--debug-all), which
# holds every line. What the less detailed level holds of them is tested in
# the last section, "The two levels".


def test_a_line_names_the_part_of_the_tool_that_speaks() -> None:
    assert debug._part_of("semantic_agent.cli_block") == "command"
    assert debug._part_of("semantic_agent.debug") == "command"
    assert debug._part_of("semantic_agent.system") == "settings"
    assert debug._part_of("semantic_agent.settings") == "settings"
    assert debug._part_of("semantic_agent.workspace") == "project"
    assert debug._part_of("semantic_agent.lock") == "lock"
    assert debug._part_of("semantic_agent.blocks.store") == "blocks"
    assert debug._part_of("semantic_agent.endpoints.process") == "endpoint"
    # The folder "agents" speaks as two parts: the connections to the
    # models as "model", the loop and the chat as "agent".
    assert debug._part_of("semantic_agent.agents.anthropic_provider") == "model"
    assert debug._part_of("semantic_agent.agents.providers") == "model"
    assert debug._part_of("semantic_agent.agents.loop") == "agent"
    assert debug._part_of("semantic_agent.agents.chat") == "agent"
    assert debug._part_of("semantic_agent.tools.registry") == "tools"
    assert debug._part_of("semantic_agent.chatgpt_oauth") == "chatgpt"
    assert debug._part_of("semantic_agent.chatgpt_auth") == "chatgpt"


def test_the_log_says_how_the_project_was_found_and_what_it_declares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _new_project(tmp_path).resolve()
    inside = project / "notes" / "2026"
    inside.mkdir(parents=True)
    monkeypatch.chdir(inside)  # the command is run two folders below the project

    runner.invoke(app, ["--debug-all", "status"])

    text = _newest_log(project / ".semantic-space" / "cache" / "logs")
    assert f"project    looked for a project from {inside} upwards: it is {project}" in text
    manifest = project / ".semantic-space" / "config.toml"
    assert f"project    read the manifest {manifest}: ontologies: none; " in text
    assert "endpoints: workspace (port 7878)" in text


def test_the_log_says_what_each_file_sets_and_where_each_setting_comes_from(
    tmp_path: Path, system_home: Path
) -> None:
    (system_home / "config.toml").write_text(
        '[you]\nname = "Ann"\n[agents]\nmodel = "local"\nmax_steps = 40\n',
        encoding="utf-8",
    )
    (system_home / "models.toml").write_text(
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n', encoding="utf-8"
    )
    write_manifest(tmp_path, "[agents]\nmax_steps = 10\n")

    runner.invoke(app, ["--debug-all", "status", "--project", str(tmp_path)])

    text = _newest_log(tmp_path / ".semantic-space" / "cache" / "logs")
    # What each of the two files sets.
    assert (
        f"settings   read the system settings file {system_home / 'config.toml'}: "
        "models: local; [agents] sets max_steps, model; [you] sets name"
    ) in text
    assert "ontologies: none; endpoints: none; [agents] sets max_steps" in text
    # What is in force, and which file each value comes from.
    assert "settings   the settings in force, and where each comes from:" in text
    assert "you.name = Ann  (system)" in text
    assert "agents.model = local  (system)" in text
    assert "agents.max_steps = 10  (project)" in text
    assert "agents.max_seconds = 600  (built in)" in text


def test_the_log_says_when_there_is_no_system_settings_file(
    tmp_path: Path, system_home: Path
) -> None:
    # A project made without 'init', which would write the system's files.
    project = tmp_path
    write_manifest(project, "")

    runner.invoke(app, ["--debug-all", "status", "--project", str(project)])

    text = _newest_log(project / ".semantic-space" / "cache" / "logs")
    missing = system_home / "config.toml"
    assert f"settings   there is no system settings file at {missing}: it sets nothing" in text
    assert "models.claude = claude-opus-5-5, at Anthropic, effort medium  (built in)" in text


def test_the_log_says_when_a_project_stands_by_itself(tmp_path: Path, system_home: Path) -> None:
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    write_manifest(tmp_path, "[system]\nsystem_workspace = false\n")

    runner.invoke(app, ["--debug-all", "status", "--project", str(tmp_path)])

    text = _newest_log(tmp_path / ".semantic-space" / "cache" / "logs")
    assert "this project does not use the system workspace: only its manifest counts" in text
    assert "read the system settings file" not in text
    assert "you.name = not set  (built in)" in text


def test_the_log_follows_an_ontology_into_the_project(tmp_path: Path) -> None:
    project = _new_project(tmp_path)
    (project / "library.ttl").write_text(LIBRARY, encoding="utf-8")

    result = runner.invoke(
        app, ["--debug-all", "add", str(project / "library.ttl"), "--project", str(project)]
    )

    assert result.exit_code == 0
    lines = _newest_log(project / ".semantic-space" / "cache" / "logs").splitlines()
    # The steps of `add`, in the order they happen: the lock around all of them.
    wanted = [
        "lock       took the lock",
        "as the ontology 'library'",
        "base.ttl: the tool's own copy",
        "state      declared 'library' in the manifest",
        "state      'library' now stands at: base ",
        "state.json",
        "lock       gave the lock",
    ]
    position = 0
    for line in lines:
        if position < len(wanted) and wanted[position] in line:
            position += 1
    assert position == len(wanted), f"not found, in this order: {wanted[position:]}"
    assert any("took the lock" in line and line.endswith("at once") for line in lines)


def test_the_log_says_when_a_file_was_written_through_a_link(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path / "project")
    shared = tmp_path / "shared" / "library.ttl"  # a file in another folder
    shared.parent.mkdir()
    shared.write_text("# an earlier export\n", encoding="utf-8")
    link = project / "latest.ttl"
    link.symlink_to(shared)

    through_the_link = _debug(
        project, "export", "library", "--to", str(link), "--force", level="--debug"
    )
    to_a_plain_file = _debug(
        project, "export", "library", "--to", str(project / "plain.ttl"), level="--debug"
    )

    # The name that was given, and the file that was written. Once.
    line = f"ontology   {link} is a link: the file it leads to was written, {shared}"
    assert through_the_link.count(line) == 1
    assert ":Book" in shared.read_text(encoding="utf-8")
    # A file that is no link gets no such line.
    assert "is a link" not in to_a_plain_file


def test_the_log_compares_each_ontology_with_what_was_recorded(tmp_path: Path) -> None:
    project = _new_project(tmp_path)
    (project / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    runner.invoke(app, ["add", str(project / "library.ttl"), "--project", str(project)])
    logs = project / ".semantic-space" / "cache" / "logs"

    # As the tool left it.
    runner.invoke(app, ["--debug-all", "status", "--project", str(project)])
    assert "state      'library' is as recorded: base " in _newest_log(logs)

    # Someone edits the tool's own copy by hand.
    base = project / ".semantic-space" / "ontologies" / "library" / "base.ttl"
    base.write_text(LIBRARY + ":Author a owl:Class .\n", encoding="utf-8")
    result = runner.invoke(app, ["--debug-all", "inspect", "library", "--project", str(project)])

    assert "Warning:" in result.stderr  # what every command says, as before
    text = _newest_log(logs)
    assert "state      'library' is NOT as recorded" in text
    assert "recorded:  base " in text
    assert "the files: base " in text


def test_the_log_says_how_long_a_command_waited_for_the_lock(
    tmp_path: Path, system_home: Path
) -> None:
    space = space_dir(_new_project(tmp_path))
    other = _another_program_with_the_lock(space)
    try:
        debug.start(["a", "step"], "a-step", on_screen=False, detailed=True)

        # The other program lets go a little later (it ends when its input is
        # closed). Until then this one asks for the lock in vain.
        assert other.stdin is not None
        later = threading.Timer(0.3, other.stdin.close)
        later.start()
        with project_lock(space):
            pass
        later.join()
    finally:
        _let_go(other)  # wait until the other program has ended
    debug.end()

    text = _newest_log(system_home / "logs")
    [took] = [line for line in text.splitlines() if "took the lock" in line]
    assert "after waiting 0." in took
    assert took.endswith("s for another program")
    assert "lock       gave the lock" in text


def test_the_log_says_when_a_command_gave_up_on_the_lock(
    tmp_path: Path, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = space_dir(_new_project(tmp_path))
    monkeypatch.setattr(lock, "LOCK_WAIT_SECONDS", 0.2)  # do not wait ten seconds in a test
    other = _another_program_with_the_lock(space)
    try:
        debug.start(["a", "step"], "a-step", on_screen=False)  # the less detailed level

        with pytest.raises(LockError), project_lock(space):
            pass
    finally:
        _let_go(other)
    debug.end()

    text = _newest_log(system_home / "logs")
    assert "lock       gave up on the lock" in text
    assert "another program still holds it" in text
    assert "took the lock" not in text


def test_a_step_inside_a_step_says_that_the_lock_is_held_already(
    tmp_path: Path, system_home: Path
) -> None:
    space = space_dir(_new_project(tmp_path))
    debug.start(["a", "step"], "a-step", on_screen=False, detailed=True)

    with project_lock(space), project_lock(space):
        pass
    debug.end()

    text = _newest_log(system_home / "logs")
    assert text.count("took the lock") == 1
    assert "is held by this program already: going on" in text
    assert text.count("gave the lock") == 1


# ---------------------------------------------------------------------------
# Step 3: ontologies, blocks, proposals, check
# ---------------------------------------------------------------------------

# The same ontology as a file in an OWL-only format (functional syntax),
# which has to be converted before it can be read.
LIBRARY_IN_FUNCTIONAL_SYNTAX = """\
Prefix(:=<http://example.org/lib#>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)
Ontology(<http://example.org/lib>
Declaration(Class(:Book))
)
"""


def _project_with_the_library(folder: Path) -> Path:
    """Make ``folder`` a project that holds the ontology "library", and return it."""

    project = _new_project(folder)
    (project / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    added = runner.invoke(app, ["add", str(project / "library.ttl"), "--project", str(project)])
    assert added.exit_code == 0
    return project


def _debug(project: Path, *words: str, level: str = "--debug-all") -> str:
    """Run a command of the project in debug mode and return the text of its log.

    ``level`` is the option that switches the mode on: ``--debug-all`` for the
    detailed level, ``--debug`` for the less detailed one.
    """

    # At the terminal each command is a program of its own, with no ontology
    # in memory yet. Here they all run in one.
    forget_snapshots()
    result = runner.invoke(app, [level, *words, "--project", str(project)])
    assert result.exit_code == 0, result.output
    return _newest_log(project / ".semantic-space" / "cache" / "logs")


def _in_this_order(text: str, wanted: list[str]) -> None:
    """Make sure each of ``wanted`` is found in a line of ``text``, in this order.

    Two of them may be parts of one line.
    """

    position = 0
    for line in text.splitlines():
        while position < len(wanted) and wanted[position] in line:
            position += 1
    assert position == len(wanted), f"not found, in this order: {wanted[position:]}"


def _only_proposal(project: Path) -> str:
    """Return the id of the one proposal the project holds."""

    [file] = (project / ".semantic-space" / "proposals").glob("p-*.json")
    return file.stem


def _only_block(project: Path) -> str:
    """Return the id of the one block the project holds."""

    [file] = (project / ".semantic-space" / "blocks").glob("b-*.json")
    return file.stem


def _propose_a_new_class(project: Path) -> str:
    """Propose to add the class Author to the library; return the proposal's id."""

    (project / "more.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Author a owl:Class .\n",
        encoding="utf-8",
    )
    made = runner.invoke(
        app, ["propose", "add", "library", str(project / "more.ttl"), "--project", str(project)]
    )
    assert made.exit_code == 0, made.output
    return _only_proposal(project)


def test_the_log_says_what_was_read_of_an_ontology_and_how_long_it_took(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    base = project / ".semantic-space" / "ontologies" / "library" / "base.ttl"

    text = _debug(project, "inspect", "library")

    assert (
        f"ontology   read {base}: 1 statements in the file, 0 taken out by the removed "
        "list, 0 more from the overlay; 1 in all; fingerprint "
    ) in text
    assert (
        "ontology   made the records of 1 statements: 1 classes, 0 properties, 0 individuals"
        in text
    )
    assert "ontology   built the Python classes for the 1 classes of" in text
    # Each of these steps says how long it took.
    for line in text.splitlines():
        if "ontology   " in line:
            assert line.endswith(" s)")


def test_the_log_says_when_a_file_had_to_be_converted(tmp_path: Path) -> None:
    project = _new_project(tmp_path)
    (project / "library.ofn").write_text(LIBRARY_IN_FUNCTIONAL_SYNTAX, encoding="utf-8")
    runner.invoke(app, ["add", str(project / "library.ofn"), "--project", str(project)])
    base = project / ".semantic-space" / "ontologies" / "library" / "base.ofn"

    text = _debug(project, "inspect", "library")

    assert f"ontology   converted {base} from ofn to RDF: " in text


def test_the_log_follows_a_block_being_taken_listed_and_verified(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    first = _debug(project, "block", "get", "library", "--about", "Book")
    block = _only_block(project)
    again = _debug(project, "block", "get", "library", "--about", "Book")
    listed = _debug(project, "block", "list")
    verified = _debug(project, "block", "verify", block, "--by", "ann")

    _in_this_order(
        first,
        [
            "blocks     took everything about <http://example.org/lib#Book> from 'library': "
            "1 statement(s), version ",
            f"this is a new block, {block}",
            f"blocks     wrote the block {block} to ",
        ],
    )
    assert f"the block {block} holds that version already" in again
    assert "wrote the block" not in again  # nothing new, so nothing is written
    # A list reads every block and says so once, not once per block.
    assert "blocks     read all 1 block file(s) in " in listed
    assert "read the block" not in listed
    _in_this_order(
        verified,
        [
            "lock       took the lock",
            f"blocks     read the block {block}: 1 version(s)",
            f"blocks     marking the block {block}@",
            "as verified by ann",
            f"blocks     wrote the block {block} to ",
            "lock       gave the lock",
        ],
    )


def test_the_log_follows_a_note_being_written_down(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    text = _debug(project, "block", "write", "--text", "Books are counted by title.")

    assert "blocks     writing down a new block b-" in text
    assert ": text, about 0 thing(s), resting on 0 block(s)" in text
    assert "blocks     wrote the block b-" in text


def test_the_log_follows_a_proposal_from_made_to_accepted(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    (project / "more.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Author a owl:Class .\n",
        encoding="utf-8",
    )

    made = _debug(project, "propose", "add", "library", str(project / "more.ttl"))
    proposal = _only_proposal(project)
    accepted = _debug(project, "proposal", "accept", proposal, "--by", "ann")

    _in_this_order(
        made,
        [
            f"proposals  made the proposal {proposal}: 'add' on the ontology 'library'; "
            "takes out 0 thing(s), puts in 1 statement(s); made from no block",
            f"proposals  wrote the proposal {proposal} to ",
        ],
    )
    # Accepting, step by step, with the lock around all of it.
    _in_this_order(
        accepted,
        [
            "lock       took the lock",
            f"proposals  read the proposal {proposal}: 'add' on the ontology 'library', proposed",
            "ontology   tried a change on a copy of the ontology: 0 thing(s) taken out, "
            "1 statement(s) put in",
            f"proposals  the proposal {proposal} still fits",
            "ontology   wrote the overlay ",
            "reads back as intended; its fingerprint is now ",
            f"proposals  accepting {proposal}: the ontology 'library' goes from fingerprint ",
            f"proposals  wrote the proposal {proposal} to ",
            "proposals  added a line to the change log ",
            f"{proposal} accepted by ann",
            "state      'library' now stands at: base ",
            "1 accepted change(s)",
            "lock       gave the lock",
        ],
    )


def test_the_log_says_when_a_proposal_is_rejected(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    proposal = _propose_a_new_class(project)

    text = _debug(project, "proposal", "reject", proposal)

    assert f"proposals  rejecting {proposal}: the ontology 'library' is not touched" in text
    assert "rejected by" in text  # the line added to the change log
    assert "wrote the overlay" not in text


def test_the_log_shows_a_removal_going_to_the_removed_list(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    runner.invoke(app, ["block", "get", "library", "--about", "Book", "--project", str(project)])
    block = _only_block(project)
    runner.invoke(app, ["propose", "remove", block, "--project", str(project)])
    proposal = _only_proposal(project)
    removed = project / ".semantic-space" / "ontologies" / "library" / "removed.json"

    accepted = _debug(project, "proposal", "accept", proposal)
    afterwards = _debug(project, "inspect", "library")

    assert f"proposals  the block {block} still says what its version " in accepted
    assert f"ontology   wrote the removed list {removed}: 1 entries" in accepted
    # From now on a reading takes that statement out.
    assert f"ontology   read the removed list {removed}: 1 entries" in afterwards
    assert "1 statements in the file, 1 taken out by the removed list" in afterwards


def test_the_log_says_what_check_compares(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    proposal = _propose_a_new_class(project)
    runner.invoke(app, ["proposal", "accept", proposal, "--project", str(project)])

    text = _debug(project, "check")

    _in_this_order(
        text,
        [
            "check      'library': carried its 1 accepted proposal(s) out again, from the file "
            "alone: they give a removed list of 0 entries and an overlay of 1 statements; "
            "0 gave trouble",
            "check      'library': the removed list holds 0 entries, 0 of them unexplained, and "
            "lacks 0; the overlay holds 1 statements, which are the ones the accepted "
            "proposals give",
            "check      'library': state.json recorded base ",
            "check      checked 'library': 3 finding(s), 0 of them a problem",
        ],
    )


def test_the_log_says_what_check_found_wrong(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    proposal = _propose_a_new_class(project)
    runner.invoke(app, ["proposal", "accept", proposal, "--project", str(project)])
    # Someone adds a statement to the overlay by hand.
    overlay = project / ".semantic-space" / "ontologies" / "library" / "accepted.ttl"
    overlay.write_text(
        overlay.read_text(encoding="utf-8") + "<http://example.org/lib#Shelf> a owl:Class .\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["--debug-all", "check", "--project", str(project)])

    assert result.exit_code == 1  # `check` found problems, as it does without the mode
    text = _newest_log(project / ".semantic-space" / "cache" / "logs")
    assert (
        "the overlay holds 2 statements, which are not the ones the accepted proposals give"
    ) in text
    assert "check      checked 'library': " in text
    assert "0 of them a problem" not in text
    assert "ended with exit status 1" in text


# ---------------------------------------------------------------------------
# Step 4: the endpoint and the memory
# ---------------------------------------------------------------------------
#
# The fixtures ``driver``, ``endpoint_workspace``, ``free_port`` and
# ``oxigraph_installed`` come from ``conftest.py``. The tests that start a
# real server are skipped on a machine without Oxigraph.


@pytest.mark.usefixtures("oxigraph_installed")
def test_the_log_follows_the_server_being_started_asked_and_stopped(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    project = endpoint_workspace.root
    address = driver.status().sparql_url  # e.g. http://127.0.0.1:41231/query
    store_address = address.removesuffix("/query") + "/store"

    up = _debug(project, "endpoint", "up")
    status = _debug(project, "endpoint", "status")
    down = _debug(project, "endpoint", "down")

    _in_this_order(
        up,
        [
            "endpoint   the oxigraph program is ",
            "endpoint   started the server as pid ",
            " serve --location ",
            "its pid is kept in ",
            "what it prints goes to ",
            f"endpoint   the server of the endpoint 'main' answers at {address}, ",
            f"endpoint   the endpoint 'main' is running at {address} (pid ",
            # Each request to the server: what was asked, the status, the time.
            f"endpoint   PUT {store_address}?graph=urn%3Asemantic-agent%3Avocabulary: status 20",
            "endpoint   query:",
            "SELECT (COUNT(*) AS ?n) WHERE { GRAPH <urn:semantic-agent:vocabulary>",
            f"endpoint   POST {address}: status 200, ",
            "endpoint   the answer:",
            "into the graph <urn:semantic-agent:vocabulary>, in place of what was there: "
            "it now holds ",
            "memory     the files say: 0 verified block version(s) and 0 decided proposal(s), "
            "which call for 0 memory graph(s)",
            "memory     the endpoint holds 0 memory graph(s)",
            "memory     the memory graphs are as the files say: none added, none removed",
            "memory     the records graph is written anew: 0 statements; the memory is up to date",
        ],
    )
    assert f"endpoint   the endpoint 'main' is running at {address} (pid " in status
    _in_this_order(
        down,
        [
            "endpoint   asked the server (pid ",
            "to stop; it was gone after ",
            "endpoint   the endpoint 'main' is not running",
        ],
    )
    # No proxy is set in the shell, so the log has no word about one.
    assert "go straight to this machine" not in up


@pytest.mark.usefixtures("oxigraph_installed", "driver")  # `driver` stops the server afterwards
@pytest.mark.parametrize("variable", ["http_proxy", "HTTP_PROXY"])
def test_the_log_says_once_that_a_proxy_is_left_aside_for_the_endpoint(
    endpoint_workspace: Workspace, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    # Nobody listens at port 9. The address of a proxy can hold a password.
    monkeypatch.setenv(variable, "http://proxy-user:the-password@127.0.0.1:9")
    project = endpoint_workspace.root

    up = _debug(project, "endpoint", "up", level="--debug")
    down = _debug(project, "endpoint", "down")  # the detailed level

    # Once, though `endpoint up` sends several requests. The line names the
    # variable as it is written in the shell.
    line = (
        "endpoint   requests to the endpoint go straight to this machine: "
        f"the proxy set with {variable} is not used for them"
    )
    assert up.count(line) == 1
    # Nothing of the proxy's address is in either log. (The endpoint's own
    # address is there, and begins with the same numbers: so the user's name
    # and the password are looked for.)
    for log_text in (up, down):
        assert "proxy-user" not in log_text
        assert "the-password" not in log_text


@pytest.mark.usefixtures("oxigraph_installed")
def test_the_log_shows_what_goes_into_the_endpoint_and_what_comes_out(
    tmp_path: Path, free_port: int
) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n'
        f'[endpoints.main]\nkind = "managed"\nport = {free_port}\n',
    )
    server = driver_for(Workspace.load(tmp_path), "main")
    try:
        up = _debug(tmp_path, "endpoint", "up")
        runner.invoke(
            app, ["block", "get", "library", "--about", "Book", "--project", str(tmp_path)]
        )
        block = _only_block(tmp_path)
        verified = _debug(tmp_path, "block", "verify", block)
        asked = _debug(tmp_path, "memory", "query", "ASK { GRAPH ?g { ?block sa:title ?title } }")
        unverified = _debug(tmp_path, "block", "unverify", block)
    finally:
        server.stop()  # whatever happened: no server is left running

    # The ontology goes into a graph of its own.
    assert (
        "memory     loaded the ontology 'library' as it is now into "
        "<urn:semantic-agent:ontology:library>: 1 triples"
    ) in up
    # Verifying a block puts its statements into the memory...
    _in_this_order(
        verified,
        [
            "memory     the files say: 1 verified block version(s) and 0 decided proposal(s), "
            "which call for 1 memory graph(s)",
            "memory     the endpoint holds 0 memory graph(s)",
            "memory     added the 1 memory graph(s) that were missing:",
            f"urn:semantic-agent:memory:block:{block}@",
        ],
    )
    # ...where a query finds them. The query is shown as it was written.
    _in_this_order(
        asked,
        [
            "memory     asking the memory, a ASK query: "
            "ASK { GRAPH ?g { ?block sa:title ?title } }",
            # The endpoint is sent the query with the known prefixes in front,
            # and its answer is in the log as it came.
            "endpoint   query:",
            "PREFIX sa: <urn:semantic-agent:term:>",
            "ASK { GRAPH ?g { ?block sa:title ?title } }",
            "endpoint   the answer:",
            '"boolean":true',
            "memory     the answer: yes",
        ],
    )
    # Taking the mark off takes them out again.
    _in_this_order(
        unverified,
        [
            "endpoint   removed the graph <urn:semantic-agent:memory:block:",
            "memory     removed the 1 memory graph(s) that no file stands for:",
            f"urn:semantic-agent:memory:block:{block}@",
        ],
    )


@pytest.mark.usefixtures("oxigraph_installed")
def test_the_log_holds_what_the_server_says_when_it_refuses(
    driver: EndpointDriver, tmp_path: Path, system_home: Path
) -> None:
    broken = tmp_path / "broken.ttl"
    broken.write_text("this is not Turtle", encoding="utf-8")
    driver.start()
    debug.start(["a", "step"], "a-step", on_screen=False, detailed=True)

    with pytest.raises(EndpointError):
        driver.load("urn:example:graph", broken)
    debug.end()

    text = _newest_log(system_home / "logs")
    _in_this_order(
        text,
        [
            "endpoint   PUT ",
            "/store?graph=urn%3Aexample%3Agraph: status 400",
            "the server says: ",
        ],
    )


def test_the_log_says_when_a_pid_file_is_out_of_date(tmp_path: Path, system_home: Path) -> None:
    # A pid file left behind: its number now belongs to another program (this test).
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="ascii")
    server = ManagedProcess(
        pid_file=pid_file, log_file=tmp_path / "server.log", marker="/a/store/of/ours"
    )
    debug.start(["a", "step"], "a-step", on_screen=False, detailed=True)

    assert server.running_pid() is None
    debug.end()

    text = _newest_log(system_home / "logs")
    assert (
        f"endpoint   the pid file {pid_file} names pid {os.getpid()}, which is not our "
        "server (any more): the file is removed"
    ) in text
    assert not pid_file.exists()


def test_a_long_text_is_written_on_one_line_and_cut_short() -> None:
    query = "SELECT ?s\n  WHERE {\n    ?s ?p ?o\n  }"
    assert debug.in_one_line(query) == "SELECT ?s WHERE { ?s ?p ?o }"

    long_query = "SELECT * WHERE { " + "?s ?p ?o . " * 100 + "}"
    shown = debug.in_one_line(long_query)
    assert len(shown) < 350
    assert shown.endswith(f"... ({len(' '.join(long_query.split()))} characters in all)")


# ---------------------------------------------------------------------------
# Step 5: tools, the agent loop, the models
# ---------------------------------------------------------------------------
#
# No test asks a real model. A model is played by the stand-in server of
# ``standin.py``, which the real libraries talk to over HTTP, or by a
# scripted model whose replies are fixed in advance.

# A key nobody has: the tests make sure it never reaches a log.
MADE_UP_KEY = "sk-made-up-0123456789abcdef"

# What the person in the chat tests types first.
QUESTION = "Which classes are there?"


@pytest.fixture
def server() -> Iterator[StandIn]:
    """A stand-in for a model service, on this machine."""

    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


def _project_with_a_model(folder: Path, server: StandIn) -> Path:
    """Make a project with the library and one model, reached at the stand-in server."""

    (folder / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    write_manifest(
        folder,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        folder,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\napi_key_env = "TEST_KEY"\n',
    )
    return folder


def _a_chat_with_one_tool_call(
    project: Path, server: StandIn, level: str, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Have a short chat in debug mode and return the text of its log.

    The person asks one question; the model searches once, then answers.
    """

    monkeypatch.setenv("TEST_KEY", MADE_UP_KEY)
    search = json.dumps({"ontology": "library", "text": "book"})
    server.answer_json(openai_answer(None, [("c1", "search_entities", search)]))
    server.answer_json(openai_answer("There is one class, Book."))

    result = runner.invoke(
        app, [level, "chat", "--plain", "--project", str(project)], input=f"{QUESTION}\n/quit\n"
    )

    assert result.exit_code == 0, result.output
    assert "There is one class, Book." in result.output
    return _newest_log(project / ".semantic-space" / "cache" / "logs")


def test_the_log_says_that_a_proxy_is_left_aside_for_a_model_on_this_machine(
    tmp_path: Path, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project_with_a_model(tmp_path, server)
    monkeypatch.setenv("TEST_KEY", MADE_UP_KEY)
    # Nobody listens at port 9. The address of a proxy can hold a password.
    monkeypatch.setenv("all_proxy", "http://proxy-user:the-password@127.0.0.1:9")
    server.answer_json(openai_answer("There is one class, Book."))

    text = _debug(project, "-p", QUESTION, level="--debug")

    # The stand-in, on this machine, was asked: the proxy was left aside.
    assert len(server.requests) == 1
    line = (
        f"the model at {server.url}/v1 is on this machine: it is reached straight, "
        "and the proxy set in the shell is not used for it"
    )
    assert text.count(line) == 1
    # Nothing of the proxy's address is in the log.
    assert "proxy-user" not in text
    assert "the-password" not in text


def test_without_a_proxy_the_log_has_no_word_about_one(
    tmp_path: Path, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project_with_a_model(tmp_path, server)
    monkeypatch.setenv("TEST_KEY", MADE_UP_KEY)
    server.answer_json(openai_answer("There is one class, Book."))

    text = _debug(project, "-p", QUESTION)  # the detailed level

    assert "is on this machine" not in text


def test_the_log_of_a_tool_run_by_hand_has_two_levels(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    arguments = '{"ontology": "library", "text": "book"}'

    short = _debug(project, "tool", "run", "search_entities", "--args", arguments, level="--debug")
    detailed = _debug(project, "tool", "run", "search_entities", "--args", arguments)

    # The less detailed level: the tool, its arguments, and how it went.
    line = (
        'tools      search_entities {"ontology": "library", "text": "book"}: answered 1 line(s) ('
    )
    assert line in short
    assert "search_entities answered:" not in short
    # The detailed level: the answer in full as well.
    assert line in detailed
    _in_this_order(detailed, ["tools      search_entities answered:", "class  Book  <"])


def test_the_log_says_why_a_tool_could_not_do_what_was_asked(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    # The tool needs to be told what to search for.
    runner.invoke(
        app,
        ["--debug", "tool", "run", "search_entities", "--args", "{}", "--project", str(project)],
    )

    text = _newest_log(project / ".semantic-space" / "cache" / "logs")
    assert (
        "tools      search_entities {}: could not: the arguments of 'search_entities' are not"
        in (text)
    )


def test_the_less_detailed_log_follows_a_chat_step_by_step(
    tmp_path: Path, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project_with_a_model(tmp_path, server)

    text = _a_chat_with_one_tool_call(project, server, "--debug", monkeypatch)

    _in_this_order(
        text,
        [
            f"model      the model: qwen, at {server.url}/v1 (provider 'openai-compatible')",
            "agent      chat r-",
            "begins with the model qwen; the assistant has ",
            f"agent      the person typed a message of {len(QUESTION)} character(s)",
            # What goes over the wire, and what comes back.
            f"model      request to qwen at {server.url}/v1: 2 message(s), ",
            "model      reply 1 from qwen: stopped for 'tools'; 0 character(s) of words, "
            "1 tool call(s); ",
            'tools      search_entities {"ontology": "library", "text": "book"}: answered ',
            f"model      request to qwen at {server.url}/v1: 4 message(s), ",
            "model      reply 2 from qwen: stopped for 'end'; 25 character(s) of words, "
            "0 tool call(s); ",
            "agent      the turn ended: the model answered in words",
            "agent      the person typed a command: /quit",
        ],
    )
    # The conversation itself is not in this log: it is in the run record.
    assert QUESTION not in text
    assert "There is one class, Book." not in text
    assert MADE_UP_KEY not in text
    assert len(text.splitlines()) < 20


def test_the_log_says_that_a_model_at_openai_is_reached_by_the_responses_protocol(
    tmp_path: Path, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The settings name no address: the model is at OpenAI itself. The
    # library is sent to the stand-in by its own environment variable.
    monkeypatch.setenv("OPENAI_BASE_URL", f"{server.url}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", MADE_UP_KEY)
    (tmp_path / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n',
    )
    search = json.dumps({"ontology": "library", "text": "book"})
    server.answer_json(
        responses_answer(None, [("c1", "search_entities", search)], sealed="what-it-thought")
    )
    server.answer_json(responses_answer("There is one class, Book."))

    def chat(level: str) -> str:
        result = runner.invoke(
            app,
            [level, "chat", "--plain", "--project", str(tmp_path)],
            input=f"{QUESTION}\n/quit\n",
        )
        assert result.exit_code == 0, result.output
        assert "There is one class, Book." in result.output
        return _newest_log(tmp_path / ".semantic-space" / "cache" / "logs")

    text = chat("--debug")

    _in_this_order(
        text,
        [
            "model      the model: gpt-thinker, at OpenAI (provider 'openai')",
            "model      the model is at OpenAI itself: the Responses protocol is used",
            "model      request to gpt-thinker at OpenAI: 1 item(s), ",
            "model      reply 1 from gpt-thinker-2026-01-01: stopped for 'tools'; ",
            # Our words, the sealed reasoning, the call, and the answer to it.
            "model      request to gpt-thinker at OpenAI: 4 item(s), ",
            "model      reply 2 from gpt-thinker-2026-01-01: stopped for 'end'; ",
        ],
    )
    # The less detailed log holds neither the conversation nor the sealed
    # reasoning nor the key, and stays short.
    assert QUESTION not in text
    assert "what-it-thought" not in text
    assert MADE_UP_KEY not in text
    assert len(text.splitlines()) < 20

    # The detailed log holds each request and each reply in full.
    server.answer_json(
        responses_answer(None, [("c1", "search_entities", search)], sealed="what-it-thought")
    )
    server.answer_json(responses_answer("There is one class, Book."))

    detailed = chat("--debug-all")

    _in_this_order(
        detailed,
        [
            "model      the request in full:",
            QUESTION,  # the person's words, as they were sent
            '"store": false',
            "model      the reply in full, after ",
            '"encrypted_content": "what-it-thought"',
        ],
    )
    assert MADE_UP_KEY not in detailed


def test_the_log_says_that_a_chat_started_though_its_model_has_no_key(tmp_path: Path) -> None:
    # A model at OpenAI itself, and no OPENAI_API_KEY in the shell.
    (tmp_path / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n',
    )

    result = runner.invoke(
        app, ["--debug", "chat", "--plain", "--project", str(tmp_path)], input="/quit\n"
    )

    assert result.exit_code == 0, result.output
    text = _newest_log(tmp_path / ".semantic-space" / "cache" / "logs")
    assert (
        "agent      the model 'thinker' has no key: OPENAI_API_KEY is not set; the person is told"
    ) in text
    assert len(text.splitlines()) < 20  # the less detailed log stays short


def test_the_detailed_log_holds_each_request_and_reply_in_full(
    tmp_path: Path, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project_with_a_model(tmp_path, server)

    text = _a_chat_with_one_tool_call(project, server, "--debug-all", monkeypatch)

    _in_this_order(
        text,
        [
            "agent      step 1: sending 0 answer(s) to tool calls and ",
            "model      the request in full:",
            QUESTION,  # the person's words, as they were sent
            "model      the reply in full, after ",
            '"name": "search_entities"',  # the tool call, as it came
            "tools      search_entities answered:",
            "class  Book  <",
            "agent      step 2: sending 1 answer(s) to tool calls and 0 character(s) of text",
            "model      the request in full:",
            "model      the reply in full, after ",
            "There is one class, Book.",
            "agent      wrote the record of r-",
        ],
    )
    # Every request to a model carries a key, in a header. It is never written down.
    assert MADE_UP_KEY not in text


def test_the_reply_of_claude_is_written_in_full_too(
    server: StandIn, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLAUDE_KEY", MADE_UP_KEY)
    claude = AnthropicProvider(
        ModelConfig(
            provider="anthropic",
            model="claude-opus-5-5",
            base_url=server.url,
            api_key_env="TEST_CLAUDE_KEY",
        )
    )
    tool = ToolSpec("search_entities", "Find things by name.", {"type": "object"})
    server.answer_stream(claude_stream({"type": "text", "text": "Found it."}))
    debug.start(["a", "step"], "a-step", on_screen=False, detailed=True)

    reply = claude.start("Be useful.", [tool]).send("Find x.")
    debug.end()

    assert reply.text == "Found it."
    text = _newest_log(system_home / "logs")
    _in_this_order(
        text,
        [
            f"model      request to claude-opus-5-5 at {server.url}: 1 message(s), 1 tool(s), ",
            "model      the request in full:",
            '"system": "Be useful."',
            "Find x.",
            "model      the reply in full, after ",
            '"text": "Found it."',  # the library's own object, written as JSON
        ],
    )
    assert MADE_UP_KEY not in text


def test_the_log_follows_a_run_of_an_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project_with_the_library(tmp_path)
    # The command would reach Claude; here it gets a model whose replies are fixed.
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "book"})),
            calls((FINISH, {"answer": "Book.", "terms": ["http://example.org/lib#Book"]})),
        ]
    )
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", lambda _config, *, report: model)

    text = _debug(project, "agent", "run", "explorer", "Which classes are there?", level="--debug")

    _in_this_order(
        text,
        [
            "agent      run r-",
            ": the agent 'explorer' with the model scripted and ",
            "model      reply 1 from scripted: stopped for 'tools'; ",
            'tools      search_entities {"ontology": "library", "text": "book"}: answered ',
            "model      reply 2 from scripted: stopped for 'tools'; ",
            "agent      the turn ended: the model called finish or give_up",
            "agent      run r-",
            "ended after 2 step(s): finished",
        ],
    )


def test_the_log_says_when_the_model_cannot_be_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    # Nothing listens on port 9 of this machine.
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://127.0.0.1:9/v1"\n',
    )

    result = runner.invoke(
        app, ["--debug-all", "chat", "--plain", "--project", str(tmp_path)], input="Hello.\n/quit\n"
    )

    assert "cannot reach http://127.0.0.1:9/v1" in result.output  # what the person is told
    text = _newest_log(tmp_path / ".semantic-space" / "cache" / "logs")
    _in_this_order(
        text,
        [
            "model      request to qwen at http://127.0.0.1:9/v1: ",
            "model      step 1: the model could not be asked: cannot reach http://127.0.0.1:9/v1",
            # At the detailed level: where in the code the error came from.
            # The error of the model's own library comes first, then ours.
            "model      where that came from:",
            "Traceback (most recent call last)",
            "openai.APIConnectionError",
            "The above exception was the direct cause of the following exception",
            "ProviderError",
            "agent      the turn ended: the model could not be asked",
        ],
    )


# What the HTTP library says of a key that ends in a line break: it quotes
# the whole line of the request's head, and so the key. (A made-up key.)
QUOTED_BY_THE_HTTP_LIBRARY = "Illegal header value b'Bearer sk-SECRET-0123456789\\r'"


def refused_by_the_http_library() -> Reply:
    """Stand in for a model's reply: the request could not even be sent."""

    cause = ValueError(QUOTED_BY_THE_HTTP_LIBRARY)
    raise ProviderError("cannot reach the server; is the server running?") from cause


def test_a_traceback_is_written_without_a_head_line_that_the_http_library_quotes() -> None:
    with pytest.raises(ProviderError) as raised:
        refused_by_the_http_library()

    text = debug.traceback_of(raised.value)

    assert "SECRET" not in text
    assert "ValueError: Illegal header value (not written)\n" in text
    assert "ProviderError: cannot reach the server; is the server running?" in text


def test_the_detailed_log_of_a_model_that_cannot_be_asked_holds_no_head_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(debug.DETAIL, logger="semantic_agent")
    (tmp_path / "library.ttl").write_text(LIBRARY, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    shown: list[str] = []
    chat = ChatSession(
        Workspace.load(tmp_path),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=shown.append, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([refused_by_the_http_library]),
    )

    chat.handle("Hello.")

    assert shown[-1] == "Error: cannot reach the server; is the server running?"
    (where,) = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("where that came from:")
    ]
    assert "SECRET" not in where
    assert "Illegal header value (not written)" in where


def test_a_request_is_written_as_json_whatever_it_holds() -> None:
    class FromALibrary:
        """Stands for an object of a model's library, which can write itself as a dictionary."""

        def model_dump(self) -> dict[str, str]:
            return {"type": "text", "text": "é"}

    request = {"model": "qwen", "messages": [FromALibrary(), ToolAnswer("c1", True, "done")]}

    readable = debug.as_json(request)
    packed = debug.as_json(request, packed=True)

    assert '"text": "é"' in readable  # the object as a dictionary; letters as they are
    assert "ToolAnswer(call_id='c1'" in readable  # anything else as its text
    assert "\n" in readable
    assert "\n" not in packed
    assert packed.startswith('{"model":"qwen","messages":[{"type":"text","text":"é"},')


# ---------------------------------------------------------------------------
# Step 7: switching the debug mode from inside a chat
# ---------------------------------------------------------------------------
#
# In these tests the person types only lines that start with "/", so
# nothing is sent to a model.


def _chat(project: Path, typed: str, *before: str) -> str:
    """Have a chat in which the person types ``typed``; return what the chat showed.

    ``before`` are words to put before "chat" on the command line, such as
    ``--debug``.
    """

    result = runner.invoke(
        app, [*before, "chat", "--plain", "--project", str(project)], input=typed
    )
    assert result.exit_code == 0, result.output
    return result.output


def test_a_chat_can_switch_the_debug_mode_on_and_off(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    logs = project / ".semantic-space" / "cache" / "logs"

    shown = _chat(project, "/debug\n/debug on\n/check\n/debug off\n/status\n/debug\n/quit\n")

    [log_file] = _logs_of(project)
    assert log_file.name.endswith("_chat.log")
    # What the person is told: off at first, then on and where the log is, then off again.
    _in_this_order(
        shown,
        [
            "The debug mode is off. /debug on writes down what the chat does; ",
            "The debug mode is on, at the less detailed level (/debug all gives every detail).",
            f"Its log: {log_file}",
            f"Follow it from a second terminal with: tail -f {log_file}",
            f"The debug mode is off. Its log is kept: {log_file}",
            "The debug mode is off. /debug on writes down what the chat does; ",
        ],
    )
    # No debug line reaches the chat's screen.
    assert "the person typed a command" not in shown

    # The log holds what happened between "on" and "off", and nothing after.
    text = _newest_log(logs)
    _in_this_order(
        text,
        [
            "command    semantic-agent ",
            "· chat: /debug on",
            "agent      the debug mode was switched on in chat r-",
            "agent      the person typed a command: /check",
            "check      checked 'library': ",
            "agent      the person typed a command: /debug off",
            "command    the debug mode was switched off in the chat after ",
        ],
    )
    assert "/status" not in text
    assert "ended with exit status" not in text


def test_a_chat_can_raise_and_lower_the_level(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    shown = _chat(project, "/debug on\n/check\n/debug all\n/check\n/debug on\n/check\n/quit\n")

    assert "The debug mode is on, with every detail (/debug on gives the shorter account)." in shown
    text = _newest_log(project / ".semantic-space" / "cache" / "logs")
    first, detailed, last = text.split("the person typed a command: /check")[1:]
    # At the less detailed level a check is one line; with every detail,
    # what it read and compared is there too; and then one line again.
    assert "checked 'library': " in first and "carried its" not in first
    assert "command    from here on: every detail" in first  # the switch, before the second check
    assert "check      'library': carried its 0 accepted proposal(s) out again" in detailed
    assert "command    from here on: the less detailed level" in detailed
    assert "checked 'library': " in last and "carried its" not in last
    # The chat ended with the mode still on: the log ends as a command's does.
    assert "command    ended with exit status 0 after " in text.splitlines()[-1]


def test_debug_all_in_a_chat_starts_at_the_detailed_level(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    _chat(project, "/debug all\n/check\n/quit\n")

    text = _newest_log(project / ".semantic-space" / "cache" / "logs")
    assert text.splitlines()[0].endswith("· every detail · chat: /debug all")
    assert "check      'library': carried its 0 accepted proposal(s) out again" in text


def test_a_chat_started_in_debug_mode_can_switch_it_off(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    shown = _chat(project, "/debug\n/debug off\n/check\n/debug off\n/quit\n", "--debug")

    [log_file] = _logs_of(project)
    _in_this_order(
        shown,
        [
            "The debug mode is on, at the less detailed level",
            f"The debug mode is off. Its log is kept: {log_file}",
            "The debug mode is not on.",
        ],
    )
    text = log_file.read_text(encoding="utf-8")
    assert "the debug mode was switched off in the chat after " in text.splitlines()[-1]
    assert "/check" not in text  # typed after it was switched off


def test_a_chat_without_debug_makes_no_log_and_explains_a_wrong_word(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    shown = _chat(project, "/debug\n/debug loud\n/debug off\n/quit\n")

    assert "Type /debug, /debug on, /debug all or /debug off." in shown
    assert "The debug mode is not on." in shown
    assert not (project / ".semantic-space" / "cache" / "logs").exists()


def test_help_in_a_chat_names_the_debug_commands(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    shown = _chat(project, "/help\n/quit\n")

    for line in (
        "  /debug                 whether the debug mode is on, and where its log is",
        "  /debug on              from now on, write down what the chat does, in a log file",
        "  /debug all             the same, with every detail",
        "  /debug off             stop writing it down; the log is kept",
    ):
        assert line in shown


# ---------------------------------------------------------------------------
# The two levels
# ---------------------------------------------------------------------------
#
# --debug gives a short account of what a command did: the steps that change
# or decide something, what is out of the ordinary, what was slow, and
# errors. --debug-all gives every line.


def _parts(log_text: str) -> list[str]:
    """Return the part of the tool named by each line of a log, in order.

    A line starts with the time (12 characters) and two spaces; then comes
    the part. The following lines of a text of several lines are left out.
    """

    return [line[14:].split()[0] for line in log_text.splitlines() if not line.startswith(" ")]


def test_the_less_detailed_log_of_a_small_command_is_five_lines(
    tmp_path: Path, system_home: Path
) -> None:
    project = _project_with_the_library(tmp_path)

    text = _debug(project, "status", level="--debug")

    lines = text.splitlines()
    assert _parts(text) == ["command", "command", "settings", "tools", "command"]
    assert lines[0].endswith(f"· status --project {project}")
    assert f"project: {project}; ontologies: library; endpoints: workspace (port 7878)" in lines[1]
    # 'init' wrote the project's models file, and the system's two files.
    assert (
        "settings   usual model: claude = claude-opus-5-5, at Anthropic, effort medium "
        f"(project); system settings file: {system_home / 'config.toml'}"
    ) in lines[2]
    # The command does its work by running its tool, which the log names.
    assert "tools      show_status {}: answered 6 line(s)" in lines[3]
    assert "ended with exit status 0" in lines[4]


def test_the_detailed_log_of_the_same_command_holds_every_step(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)

    text = _debug(project, "status", level="--debug-all")

    # Its first line says that it is the detailed one.
    assert text.splitlines()[0].endswith(f"· every detail · status --project {project}")
    # Everything the less detailed log holds...
    assert f"project: {project}; ontologies: library; " in text
    assert "settings   usual model: claude = " in text
    # ...and the steps it leaves out.
    assert "project    read the manifest " in text
    assert "settings   read the system settings file " in text
    assert "settings   the settings in force, and where each comes from:" in text
    assert "state      'library' is as recorded: base " in text
    assert len(text.splitlines()) > 10


def _use_the_port(project: Path, port: int) -> None:
    """Put the endpoint of ``project`` on ``port`` instead of the usual 7878.

    A project made by ``init`` declares an endpoint on port 7878. On the
    developer's machine a real endpoint may be running there. The tool
    then looks whether that server is the project's own, and says so in
    the log: one line more than on a machine where the port is free. A
    test that counts the lines of a log takes a port nobody uses.
    """

    manifest = project / ".semantic-space" / "config.toml"
    text = manifest.read_text(encoding="utf-8")
    assert text.count("port = 7878") == 1
    manifest.write_text(text.replace("port = 7878", f"port = {port}"), encoding="utf-8")


def test_the_less_detailed_log_keeps_the_steps_that_change_something(
    tmp_path: Path, free_port: int
) -> None:
    project = _project_with_the_library(tmp_path)
    _use_the_port(project, free_port)
    proposal = _propose_a_new_class(project)

    text = _debug(project, "proposal", "accept", proposal, level="--debug")

    # What was decided and what was written...
    _in_this_order(
        text,
        [
            "ontology   wrote the overlay ",
            f"proposals  accepting {proposal}: the ontology 'library' goes from fingerprint ",
            "state      'library' now stands at: base ",
        ],
    )
    # ...without the readings, the lock and the checks on the way.
    for detail in (
        "read the proposal",
        "took the lock",
        "gave the lock",
        "ontology   read ",
        "tried a change",
        "still fits",
        "change log",
    ):
        assert detail not in text
    assert len(text.splitlines()) < 10


def test_what_is_out_of_the_ordinary_is_in_the_less_detailed_log(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    # Someone edits the tool's own copy by hand.
    base = project / ".semantic-space" / "ontologies" / "library" / "base.ttl"
    base.write_text(LIBRARY + ":Author a owl:Class .\n", encoding="utf-8")

    text = _debug(project, "inspect", "library", level="--debug")

    assert "state      'library' is NOT as recorded" in text
    assert "recorded:  base " in text


def test_a_step_that_only_reads_is_a_detail_unless_it_was_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert debug.level_for(0.1) == debug.DETAIL
    assert debug.level_for(debug.SLOW_SECONDS) == logging.DEBUG

    project = _project_with_the_library(tmp_path)

    # Reading a small ontology takes no time: the less detailed log passes over it.
    quick = _debug(project, "inspect", "library", level="--debug")
    assert "ontology   read " not in quick

    # With "slow" set to nothing, every reading counts as slow, and is shown
    # with the time it took.
    monkeypatch.setattr(debug, "SLOW_SECONDS", 0.0)
    slow = _debug(project, "inspect", "library", level="--debug")
    assert "ontology   read " in slow
    assert "ontology   made the records of 1 statements" in slow


def test_the_variable_chooses_the_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project_with_the_library(tmp_path)
    logs = project / ".semantic-space" / "cache" / "logs"
    arguments = ["status", "--project", str(project)]

    # 0, or nothing: off.
    for off in ("0", ""):
        monkeypatch.setenv(debug.DEBUG_VARIABLE, off)
        runner.invoke(app, arguments)
    assert not logs.exists()

    # 1: the less detailed level.
    monkeypatch.setenv(debug.DEBUG_VARIABLE, "1")
    runner.invoke(app, arguments)
    assert "every detail" not in _newest_log(logs)

    # 2: the detailed level.
    monkeypatch.setenv(debug.DEBUG_VARIABLE, "2")
    runner.invoke(app, arguments)
    assert "· every detail · status" in _newest_log(logs)

    # An option can raise the level the variable sets, not lower it.
    monkeypatch.setenv(debug.DEBUG_VARIABLE, "1")
    runner.invoke(app, ["--debug-all", *arguments])
    assert "· every detail · status" in _newest_log(logs)
    monkeypatch.setenv(debug.DEBUG_VARIABLE, "2")
    runner.invoke(app, ["--debug", *arguments])
    assert "· every detail · status" in _newest_log(logs)


def test_another_value_of_the_variable_is_refused_with_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _new_project(tmp_path)
    monkeypatch.setenv(debug.DEBUG_VARIABLE, "yes")

    result = runner.invoke(app, ["status", "--project", str(project)])

    assert result.exit_code == 1
    assert f"Error: {debug.DEBUG_VARIABLE} is 'yes'. Set it to 1 for the debug mode, to 2" in (
        result.stderr
    )


def test_a_list_of_blocks_names_each_file_only_at_the_detailed_level(tmp_path: Path) -> None:
    project = _project_with_the_library(tmp_path)
    runner.invoke(app, ["block", "get", "library", "--about", "Book", "--project", str(project)])
    file = project / ".semantic-space" / "blocks" / f"{_only_block(project)}.json"

    short = _debug(project, "block", "list", level="--debug")
    detailed = _debug(project, "block", "list", level="--debug-all")

    assert "blocks" not in _parts(short)  # reading is not a step worth a line
    assert f"blocks     read {file}: 1 version(s)" in detailed
    assert "blocks     read all 1 block file(s) in " in detailed
