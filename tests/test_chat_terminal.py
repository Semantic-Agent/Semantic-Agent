"""A test of the chat in a real terminal session.

The other chat tests feed lines to the program. This one runs the real
``semantic-agent chat`` command inside a pseudo-terminal, which behaves
like a terminal window, and does what a person's terminal does: it pastes
several lines at once. The model at the other end is the stand-in server.

It checks the two things that went wrong in the first live chats: a paste
with line breaks was sent as several messages, and Markdown was shown raw.
"""

import os
import select
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from semantic_agent.workspace import MANIFEST_NAME
from standin import StandIn, openai_answer

# A pseudo-terminal exists on Linux and macOS only.
pty = pytest.importorskip("pty")

ANSWER = "The record is a **coin**.\n\n| Field | Class |\n|---|---|\n| Title | E35_Title |\n"

# A terminal wraps pasted text in these two marks when the program asked it to.
PASTE_BEGINS = b"\x1b[200~"
PASTE_ENDS = b"\x1b[201~"


@pytest.fixture
def server() -> Iterator[StandIn]:
    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


def read_until(terminal: int, marker: str, seconds: float = 20.0) -> str:
    """Read what the program prints until ``marker`` appears, or time runs out."""

    seen = b""
    end = time.time() + seconds
    while time.time() < end and marker.encode() not in seen:
        ready, _, _ = select.select([terminal], [], [], 0.1)
        if ready:
            try:
                seen += os.read(terminal, 65536)
            except OSError:
                break  # the program has ended
    return seen.decode(errors="replace")


def test_a_paste_is_one_message_and_the_answer_is_rendered(server: StandIn, tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.library]\nsource = "library.ttl"\n\n'
        f'[models.local]\nprovider = "openai"\nmodel = "qwen"\nbase_url = "{server.url}/v1"\n',
        encoding="utf-8",
    )
    server.answer_json(openai_answer(ANSWER))

    # Start the chat in a pseudo-terminal: `fork` gives a child process whose
    # screen and keyboard are the terminal we hold the other end of.
    child, terminal = pty.fork()
    if child == 0:
        os.execvp(
            sys.executable,
            [sys.executable, "-m", "semantic_agent", "chat", "--workspace", str(tmp_path)],
        )

    try:
        screen = read_until(terminal, "you> ")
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
