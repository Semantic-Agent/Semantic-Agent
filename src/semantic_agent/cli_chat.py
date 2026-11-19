"""The ``semantic-agent chat`` command: talk with the assistant in the terminal.

The conversation itself is in ``agents/chat.py``. This file connects it to
the terminal:

* **What you type.** Text is read with the ``prompt_toolkit`` library, which
  gives line editing and a history (the up arrow recalls earlier messages).
  Text that is pasted with line breaks in it arrives as one message. The
  library is written in Python and brings all of this itself, so the chat
  does not depend on what the Python it runs on was built with
  (``_line_reader``).
* **What you see.** The assistant's words appear while they are written,
  and each tool it uses is shown, dimmed, as soon as it has run; a spinner
  turns while nothing is being written (``_TurnDisplay``). The assistant
  writes Markdown, and the ``rich`` library renders it: headings, bold,
  lists, tables, code. With ``--plain`` everything is printed as plain text.

::

    semantic-agent chat                  start a chat
    semantic-agent chat --continue       go on with the most recent chat
    semantic-agent chat --resume ID      go on with the chat of that id
    semantic-agent chat --model NAME     use one of the manifest's models
"""

from __future__ import annotations

import getpass
import sys
from typing import TYPE_CHECKING, Annotated

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory, History, InMemoryHistory
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import Segment
from rich.text import Text

from semantic_agent.agents import AGENTS, Limits, RunStore
from semantic_agent.agents.chat import ChatIO, ChatSession, latest_chat
from semantic_agent.cli_common import (
    ByName,
    ProjectDir,
    fail,
    load_workspace,
    person_name,
    project_option,
)
from semantic_agent.errors import SemanticAgentError
from semantic_agent.tools import default_registry

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable
    from pathlib import Path
    from typing import Self

    from rich.console import ConsoleOptions, RenderResult
    from rich.status import Status

    from semantic_agent.agents import Run
    from semantic_agent.workspace import Workspace


def chat(
    model: Annotated[
        str | None,
        typer.Option("--model", help="One of the manifest's [models], by name."),
    ] = None,
    continue_: Annotated[
        bool,
        typer.Option("--continue", "-c", help="Go on with the most recent chat of the workspace."),
    ] = False,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Go on with the chat of this id, such as r-3f9a1c0b72."),
    ] = None,
    by: ByName = None,
    plain: Annotated[
        bool,
        typer.Option("--plain", help="Print plain text: no rendering of Markdown, no colours."),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Talk with the assistant about the workspace's ontologies.

    The assistant looks things up, answers, proposes changes and writes
    notes. When it proposes a change, you are asked whether to accept it.
    Type /help inside the chat for the commands.
    """

    ws = load_workspace(workspace)
    earlier = _chat_to_reopen(ws, continue_, resume)
    read_line = _line_reader(ws.cache_dir / "chat-history")
    io = _terminal(plain, read_line)

    try:
        session = ChatSession(
            ws,
            AGENTS["assistant"],
            default_registry(),
            io,
            # Without a name anywhere: the name the person is logged in with.
            person=person_name(ws, by, otherwise=getpass.getuser()),
            model_name=model,
            limits=Limits(
                max_steps=ws.settings.agents.max_steps,
                max_seconds=ws.settings.agents.max_seconds,
            ),
            resume=earlier,
        )
    except SemanticAgentError as error:
        fail(str(error))

    # Say where the conversation will be sent, before anything is sent.
    # With several models and none chosen, the chat starts without one, and
    # says how to choose.
    config = session.config
    names = ", ".join(sorted(ws.config.ontologies)) or "none yet"
    if config is None:
        io.show(f"Semantic Agent chat · {session.how_to_choose_a_model()}")
    else:
        where = config.location
        io.show(f"Semantic Agent chat · model '{session.model_name}' ({config.model}, at {where})")
    io.show(f"Ontologies: {names}. Nothing changes until you accept it. /help for commands.")
    if earlier is not None:
        io.show(f"Reopened chat {earlier.id}.")
        session.show_recent()

    while True:
        try:
            line = read_line("\nyou> ")
        except EOFError:  # Ctrl-D
            io.show("")
            break
        except KeyboardInterrupt:  # Ctrl-C while nothing is running: just a new line
            io.show("")
            continue
        io.show("")
        try:
            if not session.handle(line):
                break
        except KeyboardInterrupt:
            # Ctrl-C at a question such as "accept this?": nothing is decided.
            io.show("\n(Stopped. Nothing was decided; /proposals lists what is waiting.)")

    record = session.close()
    if record is not None:
        io.show(
            f"Chat kept as {record.id}. To go on with it later: "
            f"semantic-agent chat --resume {record.id}{project_option(workspace)}"
        )


# ---------------------------------------------------------------------------
# Which chat to reopen
# ---------------------------------------------------------------------------


def _chat_to_reopen(workspace: Workspace, continue_: bool, resume: str | None) -> Run | None:
    """Return the record of the chat to go on with, or None for a fresh chat."""

    if continue_ and resume is not None:
        fail("give either --continue or --resume, not both")

    if resume is not None:
        try:
            record = RunStore(workspace.runs_dir).get(resume)
        except SemanticAgentError as error:
            fail(str(error))
        if record.kind != "chat":
            fail(f"{resume} is a run of the agent '{record.agent}', not a chat")
        return record

    if continue_:
        try:
            latest = latest_chat(workspace)
        except SemanticAgentError as error:
            fail(str(error))
        if latest is None:
            fail("there is no earlier chat in this workspace to go on with")
        return latest

    return None


# ---------------------------------------------------------------------------
# What you see
# ---------------------------------------------------------------------------


def _terminal(plain: bool, read_line: Callable[[str], str]) -> ChatIO:
    """Return the functions with which the session writes to the terminal.

    ``read_line`` reads the answer to a question (see ``_line_reader``).
    """

    def ask(question: str) -> str:
        try:
            return read_line(question)
        except EOFError:
            return ""  # Ctrl-D at a question: no answer

    if plain:
        # Plain text: each piece of the assistant's words is printed as it
        # arrives, without a line break; a line break ends the words.
        def write_plainly(piece: str) -> None:
            typer.echo(piece, nl=False)

        def end_the_line() -> None:
            typer.echo("")

        return ChatIO(show=typer.echo, ask=ask, writing=write_plainly, written=end_the_line)

    # `highlight=False`: rich would otherwise colour every number and quote.
    console = Console(highlight=False)
    display = _TurnDisplay(console)

    def show(text: str) -> None:
        # `markup=False`: square brackets in the text are printed as they are.
        # `soft_wrap=True`: long lines are left to the terminal, not cut up.
        console.print(text, markup=False, soft_wrap=True)

    def quiet(text: str) -> None:
        console.print(text, markup=False, soft_wrap=True, style="dim")

    def reply(text: str) -> None:
        # The assistant writes Markdown; `Markdown` lays it out for the terminal.
        console.print(Markdown(text))

    def working() -> contextlib.AbstractContextManager[object]:
        # The display shows a spinner for as long as the "with" block lasts,
        # and the assistant's words in its place while they are written.
        return display

    return ChatIO(
        show=show,
        ask=ask,
        reply=reply,
        quiet=quiet,
        working=working,
        writing=display.writing,
        written=display.written,
    )


class _Tail:
    """The last lines of a Markdown text: as many as fit on the screen.

    While the assistant writes, its words are laid out again and again, a
    few times a second. A terminal can only redraw what is on the screen,
    not what has scrolled away, so a text longer than the screen is shown
    by its newest lines. The whole text is printed once, when it is complete.
    """

    def __init__(self, text: str) -> None:
        self.text = text

    # rich calls this method to learn what to draw. It yields "segments",
    # pieces of text with their style.
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = console.render_lines(Markdown(self.text), options, pad=False)
        # Leave two lines of the screen free: one for the mark below, and
        # one for the cursor.
        room = max(console.size.height - 2, 1)
        for line in lines[-room:]:
            yield from line
            yield Segment.line()
        yield Text("…", style="dim")  # the reply is still being written


class _TurnDisplay:
    """What the terminal shows while the assistant takes its turn.

    It is used as ``with display:`` around a turn, and shows one of two
    things at a time:

    * a spinner, while nothing is being written (the model is thinking, or
      a tool is running);
    * the assistant's words, growing as they are written.

    Anything else that is printed meanwhile, such as the line of a tool that
    was used, appears above it.

    When the words of a step are complete, they are printed once, laid out
    as Markdown, and stay on the screen; the spinner comes back until the
    next words arrive or the turn ends.
    """

    def __init__(self, console: Console) -> None:
        self.console = console
        self.in_a_turn = False
        self.spinner: Status | None = None  # shown while nothing is written
        self.live: Live | None = None  # shows the words while they are written
        self.words = ""  # the words written so far in this step

    # `with display:` calls __enter__ at the start of the block and __exit__
    # at its end, also when the block was left by an error or Ctrl-C.
    def __enter__(self) -> Self:
        self.in_a_turn = True
        self._start_spinner()
        return self

    def __exit__(self, *_error: object) -> None:
        self.in_a_turn = False
        self.written()  # words that were cut short stay on the screen as they are
        self._stop_spinner()

    def writing(self, piece: str) -> None:
        """Show a piece of the assistant's words, added to those already there."""

        self.words += piece
        # Not a terminal (the output goes to a file or another program):
        # nothing can be redrawn there. The words are printed when complete.
        if not self.console.is_terminal:
            return
        if self.live is None:
            # The first piece: the words take the spinner's place. `transient`
            # removes the growing display again when it is stopped.
            self._stop_spinner()
            self.live = Live(console=self.console, transient=True, refresh_per_second=8)
            self.live.start()
        self.live.update(_Tail(self.words))

    def written(self) -> None:
        """The words are complete: print them once, laid out, to stay."""

        if self.live is not None:
            self.live.stop()
            self.live = None
        if self.words:
            self.console.print(Markdown(self.words))
            self.words = ""
        if self.in_a_turn:
            self._start_spinner()  # until the next words, or the end of the turn

    def _start_spinner(self) -> None:
        if self.spinner is None:
            self.spinner = self.console.status("working… (Ctrl-C stops)", spinner="dots")
            self.spinner.start()

    def _stop_spinner(self) -> None:
        if self.spinner is not None:
            self.spinner.stop()
            self.spinner = None


# ---------------------------------------------------------------------------
# What you type
# ---------------------------------------------------------------------------


def _line_reader(history_file: Path) -> Callable[[str], str]:
    """Return the function that reads one line from the person.

    It is called as ``read_line("you> ")``: it shows that text, waits, and
    returns what was typed, without the Enter at its end.

    In a terminal the line is read with ``prompt_toolkit``. That gives:

    * line editing (the arrow keys, Home and End);
    * a history: the up arrow recalls earlier messages, also those of
      earlier chats, which are kept in ``history_file``;
    * pasting: a terminal can mark text that is pasted, so that a program can
      tell it from text that is typed. ``prompt_toolkit`` asks the terminal
      to do so. A paste with line breaks in it then arrives as one piece,
      instead of every line break counting as the Enter key.

    When the lines do not come from a terminal (from a file, or from another
    program, as in most tests) there is nothing to edit, and Python's own
    ``input`` reads them.
    """

    if not sys.stdin.isatty():
        return input

    # A "session" remembers the history from one line to the next.
    session: PromptSession[str] = PromptSession(history=_history(history_file))
    return session.prompt


def _history(history_file: Path) -> History:
    """Return the history of earlier messages, kept in ``history_file`` if that is possible.

    Each line is added to the file as soon as it is entered.

    The history is a comfort. If its file cannot be made, in a folder that
    may not be written to for example, the history lasts for this chat only.
    """

    try:
        history_file.parent.mkdir(parents=True, exist_ok=True)
        history_file.touch()  # make the file if it is missing
    except OSError:
        return InMemoryHistory()
    return FileHistory(history_file)
