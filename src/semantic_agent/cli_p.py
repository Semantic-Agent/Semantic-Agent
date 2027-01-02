"""The ``semantic-agent -p`` command: one task, the assistant works by itself, one result.

::

    semantic-agent -p "Which classes of library describe books?"
    cat request.txt | semantic-agent -p
    cat notes.txt | semantic-agent -p "Summarise this"
    semantic-agent -p "..." --json
    semantic-agent -p "..." --output answer.md

Nobody has to be at the keyboard. The assistant is given the task, takes as
many steps as it needs, and ends with one result; the program then ends.
The work is done by ``run_p_mode`` (``agents/p_mode.py``). This file reads
what was typed and piped in, and prints the result.

What is printed depends on who is watching:

* at a terminal: the run as a chat shows it, words while they are written
  and a line for each tool;
* in a pipe, or into a file: the answer alone on standard output. Every
  other line (which model the task goes to, a proposal that waits, an
  error) goes to standard error, so that the answer can be used as it is;
* with ``--json``: one JSON object on standard output, for a program.

The command ends with status 0 if the assistant ended with an answer, and
with status 1 if it could not.

"-p" looks like an option and is a command: see the group of commands in
``cli.py``, which tells the two apart.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.agents.chat import ChatIO
from semantic_agent.agents.p_mode import run_p_mode
from semantic_agent.cli_chat import chat_to_reopen, terminal_io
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
from semantic_agent.terminal import echo

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.agents.p_mode import Result
    from semantic_agent.workspace import Workspace


# --file : text files to attach to the task. The option may be given several
# times, so its value is a list.
Files = Annotated[
    list[Path] | None,
    typer.Option(
        "--file",
        dir_okay=False,  # it must be a file, not a folder
        help="A text file to attach to the task. May be given several times.",
    ),
]


# --output : a file of the person's own for the answer.
Output = Annotated[
    Path | None,
    typer.Option(
        "--output",
        dir_okay=False,  # it must be a file, not a folder
        help="Also write the answer to this file. One that exists is replaced only with --force.",
    ),
]


def p_mode(
    message: Annotated[
        str | None,
        typer.Argument(
            metavar="[MESSAGE]",
            help="The task, in quotes. Left out: the task is what is piped in.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="One of the declared models, by name; or NAME:MODEL-ID for another "
            "model that is reached the same way, such as claude:claude-haiku-5-5.",
        ),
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
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            help="How hard the model thinks: low, medium, high, xhigh or max; "
            "for a model at OpenAI or on a server of your own also none and minimal; "
            "for the codex program also ultra. "
            "Left out: what the model's settings say.",
        ),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option(
            "--steps",
            help="How many steps the assistant may take. Left out: [agents] max_steps.",
        ),
    ] = None,
    seconds: Annotated[
        float | None,
        typer.Option(
            "--seconds",
            help="How long the assistant may work. Left out: [agents] max_seconds.",
        ),
    ] = None,
    file: Files = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the result as one JSON object, for a program."),
    ] = False,
    output: Output = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Replace the file named with --output if it exists."),
    ] = False,
    profile: ProfileOfTheRun = None,
    workspace: ProjectDir = None,
) -> None:
    """Give the assistant one task. It works by itself, and its result is printed.

    The assistant looks things up, makes proposals and writes notes, as in
    a chat, but nobody is asked anything: a proposal it makes waits for
    you. The run is kept, and can be gone on with (--continue).
    """

    # (The settings refuse these numbers too; here it is said in the words
    # of the command.)
    if steps is not None and not 1 <= steps <= 500:
        fail("--steps must be between 1 and 500")
    if seconds is not None and seconds <= 0:
        fail("--seconds must be more than 0")

    ws = load_workspace(workspace, profile=profile)
    task = _the_task(message)
    earlier = chat_to_reopen(ws, continue_, resume)

    # Somebody watches if the output is a terminal and no program reads it.
    watching = sys.stdout.isatty() and not as_json
    io = terminal_io(plain=False, read_line=_nobody_answers) if watching else _to_nobody()

    try:
        result = run_p_mode(
            ws,
            task,
            io=io,
            person=person_name(ws, by),
            model_name=model,
            resume=earlier,
            effort=effort,
            steps=steps,
            seconds=seconds,
            files=file or [],
            output=output,
            force=force,
            project_words=project_option(workspace),
        )
    except SemanticAgentError as error:
        # Nothing was sent: no model is chosen, a file cannot be read.
        fail(str(error))

    _print(result, ws, watching=watching, as_json=as_json, project_words=project_option(workspace))
    if not result.ok:
        fail(result.error)


def _the_task(message: str | None) -> str:
    """Return the task: what was typed, then what was piped in, if there is both.

    Stops with a readable error if there is neither.
    """

    parts = [part.strip() for part in (message or "", _piped_text()) if part.strip()]
    if not parts:
        fail('give the assistant a task: semantic-agent -p "...", or pipe one in')
    return "\n\n".join(parts)


def _piped_text() -> str:
    """Return the text that was piped in, or "" if none was.

    Text is piped in through a pipe (``cat notes.txt | semantic-agent -p``)
    or from a file (``semantic-agent -p < notes.txt``). Any other input is
    not read: a keyboard, the empty input of a scheduled job, or the open
    line that a program which started this one holds and never closes.
    Nothing is piped in through those, and a run that waited for text there
    would wait for ever.
    """

    try:
        kind = os.fstat(sys.stdin.fileno()).st_mode
    except (OSError, ValueError):
        # The input is not a file of the system at all: a test hands the
        # command a text of its own. That text is what was piped in.
        return sys.stdin.read()
    if stat.S_ISFIFO(kind) or stat.S_ISREG(kind):  # a pipe, or a file
        return sys.stdin.read()
    return ""


def _nobody_answers(question: str) -> str:
    """Stand in for the keyboard: no question is put in -p mode, and none is answered."""

    raise EOFError(question)


def _to_nobody() -> ChatIO:
    """Return an output for a run that nobody watches.

    The run itself is not shown. What the program has to say goes to
    standard error, so that standard output holds the result and nothing else.
    """

    def say(text: str) -> None:
        echo(text, err=True)

    def nothing(_text: str) -> None:
        pass

    return ChatIO(show=say, ask=_nobody_answers, reply=nothing, quiet=nothing)


def _print(
    result: Result, workspace: Workspace, *, watching: bool, as_json: bool, project_words: str
) -> None:
    """Print the result of a run: for a person who watched, for a pipe, or for a program."""

    if as_json:
        # indent=2 makes the JSON readable; ensure_ascii=False keeps
        # non-English text as it is instead of \\u codes.
        echo(json.dumps(result.as_json(), indent=2, ensure_ascii=False))
        return

    # Whoever watched has read the answer while it was written. A pipe gets
    # it now, alone on standard output.
    if not watching and result.answer:
        echo(result.answer)

    # The lines about the run: on the screen for whoever watches, else on
    # standard error.
    for proposal in result.proposals:
        echo(
            f"Proposal {proposal} waits for you: "
            f"semantic-agent proposal show {proposal}{project_words}",
            err=not watching,
        )
    if result.run:
        kept = f"Kept as {result.run}"
        # Where the answer is to be found alone: in the file the person
        # named, or else in the one beside the record.
        if result.output is not None:
            kept += f"; the answer alone is in {result.output}"
        elif result.answer_file is not None:
            kept += f"; the answer alone is in {result.answer_file.relative_to(workspace.root)}"
        echo(kept, err=not watching)
