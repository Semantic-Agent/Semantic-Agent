"""The ``semantic-agent chat`` command: talk with the assistant in the terminal.

The conversation itself is in ``agents/chat.py``. This file connects it to
the terminal:

* **What you type.** Text is read with the ``readline`` library, which gives
  line editing and a history (the up arrow recalls earlier messages). Text
  that is pasted with line breaks in it arrives as one message.
* **What you see.** The assistant writes Markdown, and the ``rich`` library
  renders it: headings, bold, lists, tables, code. The tools the assistant
  uses are shown dimmed, and a spinner turns while it works. With
  ``--plain`` everything is printed as plain text.

::

    semantic-agent chat                  start a chat
    semantic-agent chat --continue       go on with the most recent chat
    semantic-agent chat --resume ID      go on with the chat of that id
    semantic-agent chat --model NAME     use one of the manifest's models
"""

from __future__ import annotations

import contextlib
import getpass
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown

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
    from pathlib import Path

    from semantic_agent.agents import Run
    from semantic_agent.workspace import Workspace

# How many earlier messages the up arrow can recall.
_HISTORY_LENGTH = 500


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
    io = _terminal(plain)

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
    config = session.config
    where = config.base_url or ("Anthropic" if config.provider == "anthropic" else "OpenAI")
    names = ", ".join(sorted(ws.config.ontologies)) or "none yet"
    io.show(f"Semantic Agent chat · model '{session.model_name}' ({config.model}, at {where})")
    io.show(f"Ontologies: {names}. Nothing changes until you accept it. /help for commands.")
    if earlier is not None:
        io.show(f"Reopened chat {earlier.id}.")
        session.show_recent()

    history_file = ws.cache_dir / "chat-history"
    _prepare_input(history_file)
    try:
        while True:
            try:
                line = input("\nyou> ")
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
    finally:
        _keep_input_history(history_file)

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


def _terminal(plain: bool) -> ChatIO:
    """Return the functions with which the session writes to the terminal."""

    def ask(question: str) -> str:
        try:
            return input(question)
        except EOFError:
            return ""  # Ctrl-D at a question: no answer

    if plain:
        return ChatIO(show=typer.echo, ask=ask)

    # `highlight=False`: rich would otherwise colour every number and quote.
    console = Console(highlight=False)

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
        # A spinner that turns for as long as the "with" block lasts. Lines
        # printed meanwhile appear above it.
        return console.status("working… (Ctrl-C stops)", spinner="dots")

    return ChatIO(show=show, ask=ask, reply=reply, quiet=quiet, working=working)


# ---------------------------------------------------------------------------
# What you type
# ---------------------------------------------------------------------------


def _prepare_input(history_file: Path) -> None:
    """Set up line editing, pasting and the history of earlier messages.

    Does nothing on a system without the ``readline`` library; typing still
    works there, only without these comforts.
    """

    try:
        import readline
    except ImportError:
        return

    # A terminal can mark text that is pasted, so that a program can tell it
    # from text that is typed. Python switches this off. Switched on, a paste
    # with line breaks in it arrives as one piece, instead of every line
    # break counting as the Enter key.
    readline.parse_and_bind("set enable-bracketed-paste on")

    readline.set_history_length(_HISTORY_LENGTH)
    with contextlib.suppress(OSError):  # no history yet, or it cannot be read
        readline.read_history_file(history_file)


def _keep_input_history(history_file: Path) -> None:
    """Write the messages typed in this chat to the history file, for next time."""

    try:
        import readline
    except ImportError:
        return
    with contextlib.suppress(OSError):  # the history is a comfort; failing to keep it is fine
        history_file.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(history_file)
