r"""Tests for what reaches a terminal: control characters are written out as codes.

A terminal obeys some characters instead of showing them: after ESC ``[8m``
it shows nothing of what follows. A note that a model wrote, or a label in
an ontology file, can hold such a character. Every command prints with
``echo`` (``terminal.py``), which writes it out as a code, such as
``\x1b``, where a person reads the line: at a terminal, and in a chat for
a command typed after "/". What is sent into a file or to another program
is left as it is.

The chat's own printing is tested in ``test_chat_terminal.py``.

Most tests here run a command in this program and only say that a person
reads its output (``a_person_reads``); two run it in a real pseudo-terminal.
"""

import io
import logging
import os
import pty
import re
import select
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

import semantic_agent
from semantic_agent import debug, terminal
from semantic_agent.cli import app
from semantic_agent.cli_chat import run_command_in_chat
from semantic_agent.cli_p import _to_nobody
from semantic_agent.terminal import echo, read_by_a_person
from semantic_agent.workspace import write_manifest

runner = CliRunner()

# The code after which a terminal shows nothing, and the same written out.
HIDE = "\x1b[8m"
WRITTEN_OUT = "\\x1b[8m"

# An ontology whose label holds the code, as a file from elsewhere might.
LIBRARY_TTL = (
    "@prefix : <http://example.org/lib#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    ':Book a owl:Class ; rdfs:label "Book\\u001b[8m and a hidden word" .\n'
    ':Novel a owl:Class ; rdfs:subClassOf :Book ; rdfs:label "Novel" .\n'
)
PAMPHLET_TTL = (
    "@prefix : <http://example.org/lib#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    ":Pamphlet a owl:Class .\n"
)


class Terminal(io.StringIO):
    """Stands in for a terminal: keeps what is written to it, and says that it is one."""

    def isatty(self) -> bool:
        return True


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the library, a block and a proposal: each holds the code that hides text.

    The label of the class Book holds it in the ontology file, and the
    notes of the block and of the proposal hold it as a model might write it.
    """

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    (tmp_path / "pamphlet.ttl").write_text(PAMPHLET_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    at = ["--project", str(tmp_path)]
    block_note = f"a note{HIDE} with a hidden end"
    proposal_note = f"adds Pamphlet{HIDE} and more, unseen"
    taken = runner.invoke(
        app, ["block", "get", "library", "--about", "Novel", "--note", block_note, *at]
    )
    proposed = runner.invoke(
        app,
        ["propose", "add", "library", str(tmp_path / "pamphlet.ttl"), "--note", proposal_note, *at],
    )
    assert (taken.exit_code, proposed.exit_code) == (0, 0), taken.output + proposed.output
    return tmp_path


def the_block(project: Path) -> str:
    """The id of the one block of the project."""

    (file,) = (project / ".semantic-space" / "blocks").glob("b-*.json")
    return file.stem


def the_proposal(project: Path) -> str:
    """The id of the one proposal of the project."""

    (file,) = (project / ".semantic-space" / "proposals").glob("p-*.json")
    return file.stem


@pytest.fixture
def a_person_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a command that a test runs in this program print as it does at a terminal.

    A test catches what a command prints, so its output is no terminal.
    This says that a person reads it all the same: for what the commands
    print, and for the debug mode's lines on the screen.
    """

    monkeypatch.setattr(terminal, "read_by_a_person", lambda _stream: True)
    monkeypatch.setattr(debug, "read_by_a_person", lambda _stream: True)


# ----- echo itself ------------------------------------------------------------------------


def test_at_a_terminal_a_control_character_is_written_out_as_a_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = Terminal()
    monkeypatch.setattr(sys, "stdout", screen)

    echo(f"adds Pamphlet{HIDE} and more")
    echo("Accept this\rReject ")  # a carriage return: what follows would write over the line
    echo("a bell\x07, a backspace\x08, and the code that clears the screen\x1b[2J")

    assert screen.getvalue().splitlines() == [
        "adds Pamphlet\\x1b[8m and more",
        "Accept this\\rReject ",
        "a bell\\x07, a backspace\\x08, and the code that clears the screen\\x1b[2J",
    ]


def test_a_text_without_such_a_character_is_printed_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = Terminal()
    monkeypatch.setattr(sys, "stdout", screen)

    echo("Sigrid Undset wrote «Kristin Lavransdatter»:\n\tthree volumes")
    echo()  # an empty line
    # The line end of a file from Windows: a carriage return right before
    # the line break, also the line break that `echo` adds itself.
    echo("one\r\ntwo\r")

    assert screen.getvalue() == (
        "Sigrid Undset wrote «Kristin Lavransdatter»:\n\tthree volumes\n\none\r\ntwo\r\n"
    )


def test_what_is_sent_into_a_file_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    file = io.StringIO()  # no terminal: a file, or another program
    monkeypatch.setattr(sys, "stdout", file)

    echo("Accept this\rReject \x07")

    assert file.getvalue() == "Accept this\rReject \x07\n"


def test_each_of_the_two_outputs_is_looked_at_by_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    # As in `semantic-agent proposal show ID > proposal.txt`: the result
    # goes into a file, and errors still reach the terminal.
    file, screen = io.StringIO(), Terminal()
    monkeypatch.setattr(sys, "stdout", file)
    monkeypatch.setattr(sys, "stderr", screen)

    echo("a note\x07")
    echo("Error: no block 'b-\x07'", err=True)

    assert file.getvalue() == "a note\x07\n"
    assert screen.getvalue() == "Error: no block 'b-\\x07'\n"


def test_the_debug_log_is_told_how_many_there_were_and_never_the_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # `caplog` keeps what is written for the debug log during the test.
    caplog.set_level(logging.DEBUG, logger="semantic_agent.terminal")
    monkeypatch.setattr(sys, "stdout", Terminal())

    echo(f"a note{HIDE} with a bell\x07")
    echo("a note without any")

    assert [record.getMessage() for record in caplog.records] == [
        "made 2 control character(s) visible in a text that a command printed"
    ]


def test_nothing_is_said_of_a_text_that_goes_into_a_file(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent.terminal")
    monkeypatch.setattr(sys, "stdout", io.StringIO())

    echo(f"a note{HIDE} with a bell\x07")

    assert caplog.records == []


def test_a_person_reads_a_terminal_and_a_chat_but_not_a_file(tmp_path: Path) -> None:
    class CaughtForAChat(io.StringIO):
        shown_in_a_chat = True  # as the chat's own catcher says (cli_chat.py)

    assert read_by_a_person(Terminal())
    assert read_by_a_person(CaughtForAChat())
    assert not read_by_a_person(io.StringIO())
    with (tmp_path / "result.txt").open("w", encoding="utf-8") as file:
        assert not read_by_a_person(file)
    # What has been closed, and what is no file at all, is read by nobody.
    assert not read_by_a_person(file)
    assert not read_by_a_person(None)


# ----- the commands -----------------------------------------------------------------------


def what_is_printed(project: Path, *words: str) -> str:
    """Run a command of the project and return everything it prints."""

    return runner.invoke(app, [*words, "--project", str(project)]).output


@pytest.mark.usefixtures("a_person_reads")
@pytest.mark.parametrize(
    "command",
    [
        "proposal list",
        "proposal show PROPOSAL",
        "block show BLOCK",
        "describe library Book",
        "search library book",
        "inspect library",
        'tool run describe_entity --args {"ontology":"library","entity":"Book"}',
        # An error that repeats what was typed.
        f"block show b-{HIDE}x",
    ],
)
def test_no_command_lets_the_code_through_to_a_person(project: Path, command: str) -> None:
    words = command.replace("PROPOSAL", the_proposal(project)).replace("BLOCK", the_block(project))

    printed = what_is_printed(project, *words.split(" "))

    # The character itself is gone, and stands there written out: the text
    # after it can be read, and the person sees that something was there.
    assert HIDE not in printed
    assert WRITTEN_OUT in printed


@pytest.mark.usefixtures("a_person_reads")
def test_a_proposal_is_shown_with_all_of_its_note(project: Path) -> None:
    printed = what_is_printed(project, "proposal", "show", the_proposal(project))

    # At a terminal, "and more, unseen" would not have been shown.
    assert "  note:     adds Pamphlet\\x1b[8m and more, unseen" in printed.splitlines()


def test_a_command_whose_output_is_no_terminal_prints_as_before(project: Path) -> None:
    # A test catches the output, as a file would. A block's Turtle holds
    # the label as the ontology has it: another program can still read it.
    printed = what_is_printed(project, "describe", "library", "Book")

    assert WRITTEN_OUT not in printed


def test_the_lines_of_a_task_whose_result_goes_into_a_file_are_written_out_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As in `semantic-agent -p "..." > answer.txt`: nobody watches the run,
    # the result goes into the file, and what the program has to say still
    # reaches the terminal, on the error output.
    file, screen = io.StringIO(), Terminal()
    monkeypatch.setattr(sys, "stdout", file)
    monkeypatch.setattr(sys, "stderr", screen)

    _to_nobody().show(f"Kept as r-0d0162bffa{HIDE}; and a hidden rest")

    assert screen.getvalue() == "Kept as r-0d0162bffa\\x1b[8m; and a hidden rest\n"
    assert file.getvalue() == ""


def test_a_command_typed_in_a_chat_has_the_code_written_out(project: Path) -> None:
    shown: list[str] = []

    run_command_in_chat(["proposal", "show", the_proposal(project)], project, "ann", shown.append)

    # The chat catches the command's lines and shows them to a person.
    # (Before, the library took the code out on the way, and no sign of it
    # was left.)
    assert "  note:     adds Pamphlet\\x1b[8m and more, unseen" in shown
    assert not any(HIDE in line for line in shown)


# ----- the debug mode ---------------------------------------------------------------------


def newest_log(project: Path) -> str:
    """The text of the newest debug log of the project."""

    logs = (project / ".semantic-space" / "cache" / "logs").glob("*.log")
    return max(logs, key=lambda log_file: log_file.stat().st_mtime_ns).read_text(encoding="utf-8")


@pytest.mark.usefixtures("a_person_reads")
def test_the_log_says_that_a_command_made_a_character_visible(project: Path) -> None:
    what_is_printed(project, "--debug", "proposal", "show", the_proposal(project))

    # One line for the text that held the character: the count, and
    # nothing of the text.
    log = newest_log(project)
    line = "command    made 1 control character(s) visible in a text that a command printed"
    assert log.count(line) == 1
    assert "Pamphlet" not in log


@pytest.mark.usefixtures("a_person_reads")
def test_the_debug_lines_on_the_screen_have_the_code_written_out_too(project: Path) -> None:
    # The detailed level shows the answer of every tool in full, and so
    # the proposal's note: on the screen, dimmed, beside the result.
    printed = what_is_printed(project, "--debug-all", "proposal", "show", the_proposal(project))

    assert HIDE not in printed
    assert printed.count("adds Pamphlet\\x1b[8m and more, unseen") >= 2  # the result, and the log


# ----- in a real pseudo-terminal ----------------------------------------------------------


def in_a_terminal(project: Path, *words: str) -> bytes:
    """Run a command with a pseudo-terminal as its screen, and return what arrived there."""

    screen, its_other_end = pty.openpty()
    program = subprocess.Popen(
        [sys.executable, "-m", "semantic_agent", *words, "--project", str(project)],
        stdin=its_other_end,
        stdout=its_other_end,
        stderr=its_other_end,
    )
    os.close(its_other_end)
    arrived = b""
    try:
        while True:
            ready, _, _ = select.select([screen], [], [], 0.1)
            if ready:
                try:
                    piece = os.read(screen, 65536)
                except OSError:
                    break  # the program has ended and closed its end
                if not piece:
                    break
                arrived += piece
            elif program.poll() is not None:
                break
    finally:
        program.wait(timeout=30)
        os.close(screen)
    return arrived


def test_at_a_real_terminal_a_proposal_cannot_hide_part_of_itself(project: Path) -> None:
    arrived = in_a_terminal(project, "proposal", "show", the_proposal(project))

    assert HIDE.encode() not in arrived
    assert b"adds Pamphlet\\x1b[8m and more, unseen" in arrived


def test_at_a_real_terminal_a_label_of_the_file_cannot_hide_text_either(project: Path) -> None:
    arrived = in_a_terminal(project, "describe", "library", "Book")

    assert HIDE.encode() not in arrived
    assert b"Book\\x1b[8m and a hidden word" in arrived


# ----- every command prints with echo -----------------------------------------------------


def test_no_file_of_commands_prints_past_echo() -> None:
    # A command that is added later must print with `echo` as well, or its
    # lines would reach a terminal as they are. So the files of the commands
    # are read: none may call the library's own printing, nor Python's.
    # (The chat's file is left out: the chat prints in its own way, and
    # puts everything through the same rule itself.)
    source = Path(semantic_agent.__file__).parent
    past_echo = re.compile(r"typer\.s?echo\b|click\.s?echo\b|(?<![.\w])print\(")
    found = [
        f"{file.name}:{number}: {line.strip()}"
        for file in sorted(source.glob("cli*.py"))
        if file.name != "cli_chat.py"
        for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1)
        if past_echo.search(line)
    ]

    assert found == []
