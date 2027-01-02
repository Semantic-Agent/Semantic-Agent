"""What every command prints with.

The commands print their lines with ``echo`` of this file, and not with the
printing function of the ``typer`` library directly. So every line of
every command goes through one place, and a rule about what may reach a
terminal can be held there.

For now ``echo`` prints exactly as the library's function does.

The chat prints in its own way (``cli_chat.py``). The help texts, and the
boxed messages about a command line that is not right, are printed by the
library itself and not through here.

Example::

    echo("Added ontology 'books'.")
    echo(f"Error: {message}", err=True)    # to the error output
"""

from __future__ import annotations

import typer


def echo(text: str = "", *, err: bool = False) -> None:
    """Print ``text`` and a line break, as a command does.

    It goes to standard output, or with ``err=True`` to the error output,
    where errors and warnings go: what a command prints as its result then
    stays clean and can still be sent into a file.
    """

    typer.echo(text, err=err)
