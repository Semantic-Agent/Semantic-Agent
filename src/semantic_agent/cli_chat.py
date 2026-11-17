"""The ``semantic-agent chat`` command: talk with the assistant in the terminal.

The conversation itself is in ``agents/chat.py``. This file only connects it
to the terminal: it reads lines, prints text, and asks questions.
"""

from __future__ import annotations

import contextlib
import getpass
from pathlib import Path
from typing import Annotated

import typer

from semantic_agent.agents import AGENTS, Limits, provider_for
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.cli_common import WorkspaceDir, fail, load_workspace
from semantic_agent.errors import SemanticAgentError
from semantic_agent.tools import default_registry

# Importing `readline` is enough to give `input()` line editing: the arrow
# keys move the cursor and recall earlier lines. It is missing on some
# systems, where typing still works, only without those comforts.
with contextlib.suppress(ImportError):
    import readline  # noqa: F401  (imported for its effect on `input`)


def chat(
    model: Annotated[
        str | None,
        typer.Option("--model", help="One of the manifest's [models], by name."),
    ] = None,
    by: Annotated[
        str | None,
        typer.Option("--by", help="Your name, written into what you accept and verify."),
    ] = None,
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Talk with the assistant about the workspace's ontologies.

    The assistant looks things up, answers, proposes changes and writes
    notes. When it proposes a change, you are asked whether to accept it.
    Type /help inside the chat for the commands.
    """

    ws = load_workspace(workspace)
    try:
        model_name, config = ws.model(model)
    except SemanticAgentError as error:
        fail(str(error))

    def ask(question: str) -> str:
        try:
            return input(question)
        except EOFError:
            return ""  # Ctrl-D at a question: no answer

    io = ChatIO(show=typer.echo, ask=ask)
    try:
        session = ChatSession(
            ws,
            AGENTS["assistant"],
            provider_for(config),
            default_registry(),
            io,
            person=by or getpass.getuser(),
            limits=Limits(
                max_steps=ws.config.agents.max_steps, max_seconds=ws.config.agents.max_seconds
            ),
        )
    except SemanticAgentError as error:
        fail(str(error))

    # Say where the conversation will be sent, before anything is sent.
    where = config.base_url or ("Anthropic" if config.provider == "anthropic" else "OpenAI")
    names = ", ".join(sorted(ws.config.ontologies)) or "none yet"
    typer.echo(f"Semantic Agent chat · model '{model_name}' ({config.model}, at {where})")
    typer.echo(f"Ontologies: {names}. Nothing changes until you accept it. /help for commands.")

    while True:
        try:
            line = input("\nyou> ")
        except EOFError:  # Ctrl-D
            typer.echo("")
            break
        except KeyboardInterrupt:  # Ctrl-C while nothing is running: just a new line
            typer.echo("")
            continue
        typer.echo("")
        try:
            if not session.handle(line):
                break
        except KeyboardInterrupt:
            # Ctrl-C at a question such as "accept this?": nothing is decided.
            typer.echo("\n(Stopped. Nothing was decided; /proposals lists what is waiting.)")

    record = session.close()
    if record is not None:
        typer.echo(
            f"Chat kept as {record.id}; read it with: "
            f"semantic-agent run show {record.id} --workspace {workspace}"
        )
