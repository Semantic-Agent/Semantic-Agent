"""Tests of the chat in a real terminal session, and of how it reads what is typed.

The other chat tests feed lines to the program. The tests here that have
"terminal" in their story run the real ``semantic-agent chat`` command
inside a pseudo-terminal, which behaves like a terminal window, and do what
a person's terminal does: paste several lines at once, press the up arrow.
The model at the other end is the stand-in server.

They check the two things that went wrong in the first live chats: a paste
with line breaks was sent as several messages, and Markdown was shown raw.
And they check the history: the up arrow recalls a message of an earlier
chat.
"""

import io
import os
import select
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from prompt_toolkit.history import FileHistory, InMemoryHistory

from conftest import write_models_file
from semantic_agent.cli_chat import _history, _line_reader
from semantic_agent.workspace import write_manifest
from standin import StandIn, openai_answer

# A pseudo-terminal exists on Linux and macOS only.
pty = pytest.importorskip("pty")

ANSWER = "The record is a **coin**.\n\n| Field | Class |\n|---|---|\n| Title | E35_Title |\n"

# A terminal wraps pasted text in these two marks when the program asked it to.
PASTE_BEGINS = b"\x1b[200~"
PASTE_ENDS = b"\x1b[201~"

# What a terminal sends for two keys.
UP_ARROW = b"\x1b[A"
CTRL_D = b"\x04"

# The chat's prompt is "you> ". The program draws the space after it by
# moving the cursor, so what arrives from it is this:
PROMPT = "you>"


@pytest.fixture
def server() -> Iterator[StandIn]:
    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


@pytest.fixture
def project(server: StandIn, tmp_path: Path) -> Path:
    """A project with one small ontology, and one model: the stand-in server."""

    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    return tmp_path


def start_chat(project: Path) -> tuple[int, int]:
    """Start ``semantic-agent chat`` in a pseudo-terminal.

    Returns the pid of the chat and the terminal: `fork` gives a child process
    whose screen and keyboard are the terminal we hold the other end of.
    """

    child, terminal = pty.fork()
    if child == 0:
        os.execvp(
            sys.executable,
            [sys.executable, "-m", "semantic_agent", "chat", "--project", str(project)],
        )
    return child, terminal


def read_until(terminal: int, marker: str | None, seconds: float = 20.0) -> str:
    """Read what the program prints until ``marker`` appears, or time runs out.

    With no marker: until the program ends.
    """

    seen = b""
    end = time.time() + seconds
    while time.time() < end and (marker is None or marker.encode() not in seen):
        ready, _, _ = select.select([terminal], [], [], 0.1)
        if ready:
            try:
                seen += os.read(terminal, 65536)
            except OSError:
                break  # the program has ended
    return seen.decode(errors="replace")


def test_a_paste_is_one_message_and_the_answer_is_rendered(server: StandIn, project: Path) -> None:
    server.answer_json(openai_answer(ANSWER))
    child, terminal = start_chat(project)

    try:
        screen = read_until(terminal, PROMPT)
        # The program must have asked the terminal to mark pasted text.
        assert "\x1b[?2004h" in screen

        # Paste three lines, as a terminal would, then press Enter.
        pasted = "Title\tModern coin\nMaterial\tsilver\n日期\t1900".encode()
        os.write(terminal, PASTE_BEGINS + pasted + PASTE_ENDS)
        time.sleep(0.2)
        os.write(terminal, b"\r")
        screen = read_until(terminal, "E35_Title")
        os.write(terminal, b"/quit\r")
        screen += read_until(terminal, "Chat kept as")
    finally:
        os.close(terminal)
        os.waitpid(child, 0)

    # One message reached the model, holding all three lines.
    assert len(server.requests) == 1
    message = server.requests[0]["body"]["messages"][-1]["content"]
    assert message.endswith("Title\tModern coin\nMaterial\tsilver\n日期\t1900")

    # The answer was rendered: no raw marks of Markdown, and a drawn table.
    assert "**coin**" not in screen
    assert "coin" in screen
    assert "|---|" not in screen
    assert "─" in screen  # the line under the table's heading


def test_the_up_arrow_recalls_a_message_of_an_earlier_chat(server: StandIn, project: Path) -> None:
    # A first chat: one command is typed, then the chat is left with Ctrl-D.
    child, terminal = start_chat(project)
    try:
        read_until(terminal, PROMPT)
        os.write(terminal, b"/help\r")
        read_until(terminal, "this text")  # the line of the help about /help itself
        read_until(terminal, PROMPT)  # the chat waits for the next message
        os.write(terminal, CTRL_D)
        read_until(terminal, None)
    finally:
        os.close(terminal)
        os.waitpid(child, 0)

    # A second chat: the up arrow brings the command back, and Enter runs it.
    child, terminal = start_chat(project)
    try:
        read_until(terminal, PROMPT)
        os.write(terminal, UP_ARROW)
        time.sleep(0.2)
        os.write(terminal, b"\r")
        screen = read_until(terminal, "this text")
        read_until(terminal, PROMPT)
        os.write(terminal, CTRL_D)
        read_until(terminal, None)
    finally:
        os.close(terminal)
        os.waitpid(child, 0)

    assert "this text" in screen
    assert server.requests == []  # a command is not sent to the model


def test_lines_that_do_not_come_from_a_terminal_are_read_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The lines come from a piece of text here, as they would from a file.
    monkeypatch.setattr(sys, "stdin", io.StringIO("first line\n"))
    history_file = tmp_path / "cache" / "chat-history"

    read_line = _line_reader(history_file)

    # Python's own `input` reads them, and no history is kept.
    assert read_line is input
    assert not history_file.exists()


def test_the_history_is_kept_in_a_file_where_one_can_be_made(tmp_path: Path) -> None:
    history_file = tmp_path / "cache" / "chat-history"

    history = _history(history_file)

    assert isinstance(history, FileHistory)
    assert history_file.exists()  # made at once, with its folder

    # Where no file can be made, the history lasts for one chat only. Here
    # the folder for the file cannot be made: a file stands in its place.
    (tmp_path / "in-the-way").write_text("a file, not a folder", encoding="utf-8")

    history = _history(tmp_path / "in-the-way" / "chat-history")

    assert isinstance(history, InMemoryHistory)


# ----- the -p mode at a terminal ------------------------------------------------------------


def test_a_run_in_p_mode_is_shown_at_a_terminal_as_a_chat_shows_a_turn(
    server: StandIn, project: Path
) -> None:
    server.answer_json(openai_answer(ANSWER))
    # The command is started in a pseudo-terminal: somebody is watching.
    child, terminal = pty.fork()
    if child == 0:
        words = ["-m", "semantic_agent", "-p", "What is the record?", "--project", str(project)]
        os.execvp(sys.executable, [sys.executable, *words])

    # Everything the program prints, until it ends by itself: nobody types.
    screen = read_until(terminal, None)
    _pid, status = os.waitpid(child, 0)

    assert os.waitstatus_to_exitcode(status) == 0
    # Which model the task goes to, the answer rendered, and where it is kept.
    assert "Semantic Agent -p · model 'local'" in screen
    assert "coin" in screen
    assert "**coin**" not in screen  # rendered, not raw Markdown
    assert "Kept as r-" in screen
