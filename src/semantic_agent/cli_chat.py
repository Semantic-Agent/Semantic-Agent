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
  Control characters of the terminal in what is printed are written out as
  codes, such as ``\\x1b``, so that a model cannot hide text with them
  (``with_control_characters_as_codes``).
* **The other commands.** In a chat, any terminal command can be typed
  after "/": ``/block list`` is ``semantic-agent block list``. The chat
  itself does not know the commands; this file hands it the function that
  finds one and runs it (``run_command_in_chat``).

::

    semantic-agent chat                  start a chat
    semantic-agent chat --continue       go on with the most recent chat
    semantic-agent chat --resume ID      go on with the chat of that id
    semantic-agent chat --model NAME     use one of the declared models
"""

from __future__ import annotations

import contextlib
import logging
import re
import sys
from typing import TYPE_CHECKING, Annotated, Any

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory, History, InMemoryHistory
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import Segment
from rich.text import Text

from semantic_agent.agents import AGENTS, Limits, RunStore
from semantic_agent.agents.chat import ChatIO, ChatSession, CommandRun, latest_chat
from semantic_agent.agents.describe import model_to_run
from semantic_agent.cli_common import (
    ByName,
    ProfileOfTheRun,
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
    from collections.abc import Callable
    from pathlib import Path
    from typing import Self

    from rich.console import ConsoleOptions, RenderResult
    from rich.status import Status

    from semantic_agent.agents import Run
    from semantic_agent.workspace import Workspace

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# A terminal command, run inside a chat
# ---------------------------------------------------------------------------

# The commands that cannot be run inside a chat, each with the reason.
_NOT_IN_A_CHAT = {
    "chat": "it would start a second chat on this terminal",
    "mcp": "it would take this terminal for a conversation with another program",
    "init": "it could replace the manifest of the project this chat is working on",
    "models init": "it could replace the models file of the project this chat is working on",
    "-p": "it would start a run of the assistant beside this chat",
    "alignment delete": "it asks you a question first, which a command in a chat cannot; "
    "type it in a terminal",
}

# The commands that have no tool and only look. (Whether a command that has
# a tool only looks is known from the tool's effect.)
_ONLY_LOOK = frozenset({"tool list", "tool show", "agent list", "agent show"})


def run_command_in_chat(
    words: list[str], project: Path, person: str, show: Callable[[str], None]
) -> CommandRun | None:
    """Run the terminal command that ``words`` name, inside a chat.

    ``words`` are what the person typed after "/", split as a terminal
    splits them: ``["block", "show", "b-0d0162bffa"]``. The command is run
    for the chat's project, ``project``. Each line it prints is handed to
    ``show`` as soon as it is complete. A command that records who decided
    (``proposal accept``, ``block verify``) records ``person``, as the
    chat's own /accept does.

    Returns:
        What became of the command, or ``None`` if the first word is not a
        command of the program.
    """

    # Imported here, not at the top: `cli.py` puts the commands together,
    # and it imports this file for the `chat` command.
    from semantic_agent.cli import app
    from semantic_agent.tools import default_registry

    # Follow the words down the groups of commands: "block" is a group,
    # "show" a command in it, and what comes after are its arguments.
    command: Any = typer.main.get_command(app)
    names: list[str] = []
    rest = list(words)
    while rest:
        # (A group holds its commands by name; a command has none.)
        found = getattr(command, "commands", {}).get(rest[0])
        if found is None:
            break
        command = found
        names.append(rest.pop(0))
    if not names:
        return None
    name = " ".join(names)

    def refused(why: str) -> CommandRun:
        show(f"Error: {why}")
        return CommandRun(name=name, status=1, first_line="", only_looked=True)

    if name in _NOT_IN_A_CHAT:
        return refused(f"/{name} cannot be run inside a chat: {_NOT_IN_A_CHAT[name]}")
    if any(word == "--project" or word.startswith("--project=") for word in rest):
        return refused("a command typed in a chat is for the chat's project; leave --project out")

    # The command is told which project, and who the person is, if it has
    # an option for that and the person did not use it themselves.
    options = {option for parameter in command.params for option in parameter.opts}
    arguments = list(rest)
    if "--project" in options:
        arguments += ["--project", str(project)]
    if "--by" in options and not any(word.startswith("--by") for word in rest):
        arguments += ["--by", person]

    # Run it. A command of the program ends by raising SystemExit with its
    # exit status, also when all went well; an error it prints itself.
    lines = _LinesAsTheyComplete(show)
    with contextlib.redirect_stdout(lines), contextlib.redirect_stderr(lines):
        try:
            command.main(args=arguments, prog_name=f"semantic-agent {name}")
            status = 0
        except SystemExit as ended:
            status = ended.code if isinstance(ended.code, int) else 1
    lines.close()

    # Does the command only look? A group asked for its help, and "--help",
    # print and change nothing. Otherwise the tools that the command stands
    # for say it; `tool run NAME` is as that tool is.
    registry = default_registry()
    if name == "tool run" and rest:
        tools = [tool for tool in [registry.find(rest[0])] if tool is not None]
    else:
        tools = [tool for tool in registry.all() if tool.command.partition(" --")[0] == name]
    only_looked = (
        hasattr(command, "commands")
        or "--help" in rest
        or name in _ONLY_LOOK
        or (bool(tools) and all(tool.effect == "read" for tool in tools))
    )
    return CommandRun(name=name, status=status, first_line=lines.first, only_looked=only_looked)


class _LinesAsTheyComplete:
    """Stands in for the terminal while a command runs inside a chat.

    A command prints by writing to standard output. While it runs, this
    object takes the place of standard output, and of the error output. It
    gathers what is written into lines and hands each line to ``show`` as
    soon as it is complete, so that a command that takes a while is seen
    working.
    """

    def __init__(self, show: Callable[[str], None]) -> None:
        self._show = show
        self._unfinished = ""  # the beginning of a line whose end has not come yet
        self.first = ""  # the first line that was not empty
        # The real outputs. `show` may print to them itself, so they are put
        # back for as long as it runs: otherwise what it prints would come
        # round to this object again, without end.
        self._output = sys.stdout
        self._errors = sys.stderr

    def write(self, text: str) -> int:
        """Take what a command writes; show every line that is now complete."""

        *complete, self._unfinished = (self._unfinished + text).split("\n")
        for line in complete:
            self._hand_on(line)
        return len(text)

    def flush(self) -> None:
        """Nothing to do: a line is shown as soon as it is complete."""

    def isatty(self) -> bool:
        """Say that this is not a terminal, so that a command prints plain text."""

        return False

    def close(self) -> None:
        """Show a last line that did not end with a line break."""

        if self._unfinished:
            self._hand_on(self._unfinished)
            self._unfinished = ""

    def _hand_on(self, line: str) -> None:
        if not self.first:
            self.first = line.strip()
        with contextlib.redirect_stdout(self._output), contextlib.redirect_stderr(self._errors):
            self._show(line)


def chat(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="One of the declared models, by name; or NAME:MODEL-ID for another "
            "model that is reached the same way, such as claude:claude-haiku-5-5.",
        ),
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            metavar="LEVEL",
            help="How hard the model thinks, from the start of the chat: low, medium, high, "
            "xhigh or max; for a model at OpenAI or on a server of your own also none and "
            "minimal; for the codex program also ultra. Left out: what the model's settings "
            "say. In the chat, /effort changes it.",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            metavar="MODE",
            help="The mode the chat starts in: manual or auto. In manual mode you are asked "
            "before the assistant accepts or rejects a proposal, verifies a block, changes a "
            "file, or does anything else that decides or reaches outside the project. In "
            "auto mode it does most of that at its own judgement, shown and recorded each "
            "time. In the chat, /mode changes it. It is not kept for the next chat.",
        ),
    ] = "manual",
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
    profile: ProfileOfTheRun = None,
    workspace: ProjectDir = None,
) -> None:
    """Talk with the assistant about the workspace's ontologies.

    The assistant looks things up, answers, proposes changes and writes
    notes. When it proposes a change, you are asked whether to accept it.
    Type /help inside the chat for the commands.

    The assistant has the tools that the project's switches leave on (see
    'semantic-agent switches'); --profile names a profile for this chat only.
    """

    if mode not in ("manual", "auto"):
        fail(f"--mode is manual or auto, not '{mode}'")
    ws = load_workspace(workspace, profile=profile)
    earlier = chat_to_reopen(ws, continue_, resume)
    read_line = _line_reader(ws.cache_dir / "chat-history")
    io = terminal_io(plain, read_line)

    try:
        if effort is not None:
            # A level the model does not take is refused before the chat
            # starts, as 'agent run --effort' refuses it.
            model_to_run(ws, model, effort, word="--effort")
        session = ChatSession(
            ws,
            AGENTS["assistant"],
            default_registry(),
            io,
            person=person_name(ws, by),
            model_name=model,
            effort=effort,
            limits=Limits(
                max_steps=ws.settings.agents.max_steps,
                max_seconds=ws.settings.agents.max_seconds,
            ),
            resume=earlier,
            run_command=run_command_in_chat,
            # (`mode` is one of the two words here; mypy is told so.)
            mode="auto" if mode == "auto" else "manual",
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
        told = f"Semantic Agent chat · model '{session.model_name}' ({config.model}, at {where})"
        if effort is not None:
            told += f", effort {effort}"
        io.show(told)
        judges = session.who_else_judges()
        if judges:
            io.show(judges)
        # A model whose key is not in the shell: the chat starts all the
        # same, and says which variable is missing. (The first message
        # would fail with the provider's own words.)
        no_key = session.no_key_line()
        if no_key is not None:
            io.show(no_key)
    # A model whose table in a settings file is wrong is left out, and said here.
    for line in session.left_out_lines():
        io.show(line)
    # Which profile is in use, and which of the assistant's tools are off.
    if session.switches_in_words:
        io.show(f"Switches: {session.switches_in_words}")
    if mode == "auto":
        # Chosen with --mode auto: say what it means before the first message.
        io.show(session.the_mode_in_words())
        io.show(f"Ontologies: {names}. /help for commands.")
    else:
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


def chat_to_reopen(workspace: Workspace, continue_: bool, resume: str | None) -> Run | None:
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

    Everything the chat prints goes through this (``terminal_io``): the
    program's lines, the assistant's words, the questions.
    """

    return _CONTROL_CHARACTER.subn(_as_a_code, text)


def _as_a_code(found: re.Match[str]) -> str:
    """Return the code that stands for the control character that was found."""

    character = found.group()
    return "\\r" if character == "\r" else f"\\x{ord(character):02x}"


def _safe_to_show(text: str) -> str:
    """Return ``text`` as the chat may print it, and say in the debug log if it was changed."""

    shown, changed = with_control_characters_as_codes(text)
    if changed:
        # The count only: the text is a file's or a conversation's.
        log.debug("made %d control character(s) visible in a text shown in the chat", changed)
    return shown


def terminal_io(plain: bool, read_line: Callable[[str], str]) -> ChatIO:
    """Return the functions with which the session writes to the terminal.

    ``read_line`` reads the answer to a question (see ``_line_reader``).
    Whatever is printed has its control characters written out as codes
    first (``with_control_characters_as_codes``).
    """

    def ask_plainly(question: str) -> str:
        try:
            return read_line(_safe_to_show(question))
        except EOFError:
            return ""  # Ctrl-D at a question: no answer

    if plain:
        # A carriage return at the end of a piece is kept back until the next
        # piece shows whether a line break follows it.
        kept_back = ""

        def show_plainly(text: str) -> None:
            typer.echo(_safe_to_show(text))

        # Plain text: each piece of the assistant's words is printed as it
        # arrives, without a line break; a line break ends the words.
        def write_plainly(piece: str) -> None:
            nonlocal kept_back
            piece = kept_back + piece
            kept_back = ""
            if piece.endswith("\r"):
                piece = piece.removesuffix("\r")
                kept_back = "\r"
            typer.echo(_safe_to_show(piece), nl=False)

        def end_the_line() -> None:
            nonlocal kept_back
            # No line break of the words followed it: it is shown as a code.
            typer.echo(_safe_to_show(kept_back))
            kept_back = ""

        return ChatIO(
            show=show_plainly, ask=ask_plainly, writing=write_plainly, written=end_the_line
        )

    # `highlight=False`: rich would otherwise colour every number and quote.
    console = Console(highlight=False)
    display = _TurnDisplay(console)

    def show(text: str) -> None:
        # `markup=False`: square brackets in the text are printed as they are.
        # `soft_wrap=True`: long lines are left to the terminal, not cut up.
        console.print(_safe_to_show(text), markup=False, soft_wrap=True)

    def quiet(text: str) -> None:
        console.print(_safe_to_show(text), markup=False, soft_wrap=True, style="dim")

    def reply(text: str) -> None:
        # The assistant writes Markdown; `Markdown` lays it out for the terminal.
        console.print(Markdown(_safe_to_show(text)))

    def ask(question: str) -> str:
        # A question may come in the middle of a turn, when the assistant
        # wants to do something that needs a yes. The spinner gives way to
        # it, and comes back when it is answered.
        display.pause()
        try:
            return ask_plainly(question)
        finally:
            display.resume()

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
        # Drawn again with every piece, so the debug log is told only once,
        # when the words are complete (``written``).
        shown, _changed = with_control_characters_as_codes(self.words)
        self.live.update(_Tail(shown))

    def written(self) -> None:
        """The words are complete: print them once, laid out, to stay."""

        if self.live is not None:
            self.live.stop()
            self.live = None
        if self.words:
            self.console.print(Markdown(_safe_to_show(self.words)))
            self.words = ""
        if self.in_a_turn:
            self._start_spinner()  # until the next words, or the end of the turn

    def pause(self) -> None:
        """Take the spinner and any growing words off the screen, for a question."""

        self.written()  # words written so far are printed, to stay
        self._stop_spinner()

    def resume(self) -> None:
        """Show the spinner again after a question, if the turn is still going on."""

        if self.in_a_turn:
            self._start_spinner()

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
