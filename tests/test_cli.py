"""Tests for the top-level commands: --version, --help, init and status.

These tests run the command line inside Python, without opening a terminal.
``runner.invoke(app, ["status", "--project", "x"])`` does the same as typing
``semantic-agent status --project x``. The returned ``result`` holds what
the command printed (``result.output``) and its exit code (``result.exit_code``).
"""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
import typer
import typer.rich_utils
from typer.testing import CliRunner

from semantic_agent import __version__
from semantic_agent.cli import app
from semantic_agent.cli_common import project_option
from semantic_agent.workspace import manifest_path, write_manifest

runner = CliRunner()

# The character that every code of a terminal (bold, a colour) starts with.
ESCAPE = "\x1b"


def test_package_version_matches_installed_metadata() -> None:
    assert __version__ == version("semantic-agent")


def test_version_option_prints_version_and_exits_cleanly() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"semantic-agent {__version__}"


# What another program runs: a Typer that shows the local variables in the
# traceback of a bug by default, as older releases may have done; then the
# tool's command line. It prints whether that command line shows them.
TYPER_SHOWING_LOCALS_BY_DEFAULT = """
import typer

typer.Typer.__init__.__kwdefaults__["pretty_exceptions_show_locals"] = True
from semantic_agent.cli import app

print(app.pretty_exceptions_show_locals)
"""


def test_a_bugs_traceback_never_shows_local_variables_whatever_typers_default() -> None:
    # Local variables can hold a token or a sign-in code, so the command
    # line itself says that they are not shown.
    shown = subprocess.run(
        [sys.executable, "-c", TYPER_SHOWING_LOCALS_BY_DEFAULT],
        capture_output=True,
        text=True,
        check=True,
    )

    assert shown.stdout.strip() == "False"


def test_help_describes_the_program() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Usage" in result.output
    assert "--version" in result.output


def test_help_and_errors_of_typer_are_plain_text_in_the_tests() -> None:
    # The fixture `help_without_terminal_codes` (conftest.py) keeps the codes of a
    # terminal out of what typer prints, so that a test can read the words. Each
    # such code starts with the escape character.
    help_text = runner.invoke(app, ["--help"])
    refusal = runner.invoke(app, ["status", "-p", "x"])

    assert ESCAPE not in help_text.output
    assert ESCAPE not in refusal.output
    assert "No such option: -p" in refusal.output


def test_the_switch_the_fixture_sets_is_the_one_typer_goes_by(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On GitHub typer's switch is on (GitHub sets GITHUB_ACTIONS), and the help
    # then holds the codes. Here the switch is turned on by hand. Should a later
    # typer go by something else, this test fails, and says that the fixture
    # no longer does its work.
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", True)

    help_text = runner.invoke(app, ["--help"])

    assert ESCAPE in help_text.output


def test_init_creates_a_manifest_that_status_accepts(tmp_path: Path) -> None:
    created = runner.invoke(app, ["init", "--project", str(tmp_path)])
    assert created.exit_code == 0
    assert manifest_path(tmp_path).is_file()

    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "Ontologies (0):" in result.output
    assert "workspace: managed oxigraph at http://127.0.0.1:7878" in result.output


def test_init_refuses_to_overwrite_an_existing_manifest(tmp_path: Path) -> None:
    runner.invoke(app, ["init", "--project", str(tmp_path)])

    result = runner.invoke(app, ["init", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "already exists" in result.output


# ----- which project a command works on -------------------------------------------------


def test_a_command_finds_the_project_from_a_folder_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(app, ["init", "--project", str(tmp_path)])
    deep = tmp_path / "records" / "2024"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)  # run the next command from there

    result = runner.invoke(app, ["status"])  # no --project

    assert result.exit_code == 0
    assert f"Project:   {tmp_path.resolve()}" in result.output
    assert f"Workspace: {tmp_path.resolve() / '.semantic-space'}" in result.output


def test_outside_any_project_a_command_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 1
    assert f"{tmp_path.resolve()} is not inside a project" in result.output
    assert "semantic-agent init" in result.output
    assert "--project FOLDER" in result.output


def test_init_without_a_folder_makes_the_current_one_a_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    created = runner.invoke(app, ["init"])

    assert created.exit_code == 0
    assert manifest_path(tmp_path).is_file()
    assert runner.invoke(app, ["status"]).exit_code == 0


def test_a_named_folder_must_itself_be_a_project(tmp_path: Path) -> None:
    # Naming a folder means that folder: the folders above it are not searched.
    runner.invoke(app, ["init", "--project", str(tmp_path)])
    inside = tmp_path / "records"
    inside.mkdir()

    result = runner.invoke(app, ["status", "--project", str(inside)])

    assert result.exit_code == 1
    assert "is not a project" in result.output


def test_the_project_is_named_with_project_and_not_with_p(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")

    in_full = runner.invoke(app, ["status", "--project", str(tmp_path)])
    in_short = runner.invoke(app, ["status", "-p", str(tmp_path)])

    assert in_full.exit_code == 0
    # "-p" is not an option of the command: it is told so, as for any
    # option it does not have, and ends with status 2.
    assert in_short.exit_code == 2
    assert "No such option: -p" in in_short.output


def test_no_command_has_p_as_an_option() -> None:
    # "-p" is kept for one thing only: the mode in which the program is
    # given one message and ends. No command may take it for anything else.
    with_p: list[str] = []

    def look_into(command: object, words: tuple[str, ...]) -> None:
        for parameter in getattr(command, "params", []):
            if "-p" in [*parameter.opts, *parameter.secondary_opts]:
                with_p.append(" ".join(words))
        # A group, such as "block", holds commands of its own.
        for name, inner in getattr(command, "commands", {}).items():
            look_into(inner, (*words, name))

    # `get_command` gives the program's commands as Typer has put them
    # together. The program itself, the first of them, is not looked at.
    program: object = typer.main.get_command(app)
    for name, command in getattr(program, "commands", {}).items():
        look_into(command, (name,))

    assert with_p == []
    # (The test did look: the program has commands, and "status" has --project.)
    status = getattr(program, "commands", {})["status"]
    assert [parameter.opts for parameter in status.params] == [["--project"]]


def test_a_suggested_command_names_the_project_only_if_you_did() -> None:
    assert project_option(None) == ""
    assert project_option(Path("/data/coins")) == " --project /data/coins"


def test_status_without_a_manifest_fails_with_a_hint(tmp_path: Path) -> None:
    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "semantic-agent init" in result.output


def test_status_reports_an_invalid_manifest_without_a_traceback(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[endpoints.main]\nkind = "managed"\nport = 80\n')

    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "endpoints.main.port" in result.output
    assert "Traceback" not in result.output


def test_status_fails_when_an_ontology_file_is_missing(tmp_path: Path) -> None:
    (tmp_path / "present.ttl").write_text("", encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.present]\nsource = "present.ttl"\n'
        '[ontologies.absent]\nsource = "absent.ttl"\n',
    )

    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "absent.ttl  [file not found]" in result.output
    assert "present.ttl  [file not found]" not in result.output
    assert "1 ontology file(s) not found" in result.output
    # The error says what to do next, and names the manifest to correct.
    assert "put each file back at the place shown above" in result.output
    assert f"or correct its source in {manifest_path(tmp_path)}" in result.output


def test_status_is_clean_again_once_the_manifest_names_the_file(tmp_path: Path) -> None:
    # The file is called moved.ttl, but the manifest still says absent.ttl.
    (tmp_path / "moved.ttl").write_text("", encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.absent]\nsource = "absent.ttl"\n')
    assert runner.invoke(app, ["status", "--project", str(tmp_path)]).exit_code == 1

    # The second way the error names: correct `source` in the manifest.
    write_manifest(tmp_path, '[ontologies.absent]\nsource = "moved.ttl"\n')
    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "[file not found]" not in result.output
