r"""What reaches a terminal: control characters are written out as codes.

A terminal does not show every character it is sent: some it obeys. After
ESC ``[8m`` it shows nothing of what follows; a carriage return makes the
next text write over the line; other codes move the cursor or clear the
screen. A text that a language model wrote (a note, a reply), or a label in
an ontology file that came from elsewhere, can hold such characters.
Printed as they are, they could make a person read something else than the
text says: a proposal without part of what it adds, at the moment they
decide whether to accept it.

So whatever the tool shows to a person has such a character written out as
a code: ESC becomes the four characters ``\x1b``, which are plain to see
and do nothing. Two things are here:

* ``with_control_characters_as_codes`` is the rule itself: which characters
  are meant, and how each is written. The chat puts everything it prints
  through it (``cli_chat.py``), and the debug mode its lines on the screen
  (``debug.py``).
* ``echo`` is what every command prints with, in place of the library's
  own function. It applies the rule where a person reads what is printed
  (``read_by_a_person``): at a terminal, and in a chat that shows the lines
  of a command typed after "/". What is sent into a file or to another
  program is left as it is. A file is to hold the data: a code written out
  in the Turtle of a block would make that file unreadable for the next
  program. (``ls`` and ``git`` draw the same line.)

The help texts, and the boxed messages about a command line that is not
right, are printed by the ``typer`` library itself and not through here.

Example::

    echo("Added ontology 'books'.")
    echo(f"Error: {message}", err=True)    # to the error output
"""

from __future__ import annotations

import logging
import re
import sys

import typer

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# Unicode's control characters (its category "Cc"), without line break and
# tab, which every text has. A carriage return counts only where no line
# break follows it: right before one, it is how a file from Windows ends a line.
_CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]|\r(?!\n)")


def with_control_characters_as_codes(text: str) -> tuple[str, int]:
    r"""Return ``text`` with each control character written out as a code, and how many there were.

    A model can write the codes with which a terminal hides text, moves the
    cursor or clears the screen. Printed as they are, they could make a
    person read something else than the text says: a proposal without part
    of what it adds, at the moment they are asked to accept it. Written out,
    such a character is plain to see and does nothing: ESC becomes the four
    characters ``\x1b``, and a carriage return the two characters ``\r``.

    Everything the chat prints goes through this (``terminal_io`` in
    ``cli_chat.py``): the program's lines, the assistant's words, the
    questions. So does every line a command prints at a terminal (``echo``).
    """

    return _CONTROL_CHARACTER.subn(_as_a_code, text)


def _as_a_code(found: re.Match[str]) -> str:
    """Return the code that stands for the control character that was found."""

    character = found.group()
    return "\\r" if character == "\r" else f"\\x{ord(character):02x}"


def echo(text: str = "", *, err: bool = False) -> None:
    """Print ``text`` and a line break, as a command does.

    It goes to standard output, or with ``err=True`` to the error output,
    where errors and warnings go: what a command prints as its result then
    stays clean and can still be sent into a file.

    Where a person reads it (``read_by_a_person``), control characters are
    written out as codes first. The debug log is then told how many there
    were, and never the text, which may be a file's or a conversation's.
    """

    if read_by_a_person(sys.stderr if err else sys.stdout):
        # The line break that will end the text is looked at with it: a
        # carriage return right before it is the line end of a file from
        # Windows, and is left alone. Then it is taken off again, since the
        # library adds it.
        with_its_end, changed = with_control_characters_as_codes(text + "\n")
        text = with_its_end.removesuffix("\n")
        if changed:
            log.debug(
                "made %d control character(s) visible in a text that a command printed", changed
            )
    typer.echo(text, err=err)


def read_by_a_person(stream: object) -> bool:
    """Say whether what is written to ``stream`` is read by a person as it comes.

    That is so at a terminal. It is also so in a chat, for the lines of a
    command typed after "/": the chat catches them and shows them, and the
    object that catches them says so itself, with ``shown_in_a_chat`` (see
    ``_LinesAsTheyComplete`` in ``cli_chat.py``).

    It is not so for a file, nor for another program that the output is
    sent on to.
    """

    if getattr(stream, "shown_in_a_chat", False):
        return True
    # Every file that is open can be asked whether it is a terminal.
    is_a_terminal = getattr(stream, "isatty", None)
    if is_a_terminal is None:
        return False  # nothing that could be one
    try:
        return bool(is_a_terminal())
    except ValueError:
        return False  # it has been closed
