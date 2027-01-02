"""Tests for what every command prints with: ``echo`` (``terminal.py``).

Every command prints its lines with that one function, and not with the
library's own. The last test here reads the files of the commands to make
sure of it.
"""

import re
from pathlib import Path

import pytest

import semantic_agent
from semantic_agent.terminal import echo


def test_echo_prints_a_line_to_standard_output_or_to_the_error_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    echo("Added ontology 'books'.")
    echo()  # an empty line
    echo("Error: no block 'b-0d0162bffa'", err=True)

    printed = capsys.readouterr()  # what was printed, by output
    assert printed.out == "Added ontology 'books'.\n\n"
    assert printed.err == "Error: no block 'b-0d0162bffa'\n"


def test_no_file_of_commands_prints_past_echo() -> None:
    # A command that is added later must print with `echo` as well: every
    # line of every command is to go through that one place. So the files
    # of the commands are read: none may call the library's own printing,
    # nor Python's. (The chat's file is left out: the chat prints in its
    # own way.)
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
