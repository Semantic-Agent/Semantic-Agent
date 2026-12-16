"""The record of a run: everything an agent was told, said and did.

A run is kept as one JSON file in the workspace's ``runs/`` folder. An
agent's run is written again after every step, so that a run that is
interrupted or runs into a limit still leaves a complete record up to that
point. A chat is written at the end of every turn.

The record answers, long afterwards: what was the agent asked, what was it
told, which tools did it use with which arguments, what came back, how long
did it take, how many tokens did it cost, and how did it end.

* ``CallRecord``  one tool call and its answer
* ``StepRecord``  one reply of the model, with the calls it made
* ``ModeChange``  in a chat: the user chose auto mode, or manual mode again
* ``Run``         the whole run
* ``RunStore``    reads and writes the files
* ``runs_as_text``  the runs, one per line
* ``run_as_text``   one run, step by step
* ``cost_as_text``  the tokens a run has used so far
* ``run_id_of``     the run that a tool's caller names, if it names one

The first two are what the tools ``list_runs`` and ``show_run`` return
(``tools/run_tools.py``), and so what the commands ``semantic-agent run
list`` and ``run show`` print: a person and a language model read the same
text. ``cost_as_text`` is what the tool ``show_cost`` returns and the
chat's ``/cost`` prints.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent import __version__
from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import describe_problems

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The form of a run's id: "r-" and ten characters of a fingerprint (see
# `new_run`). An id that a person gives becomes a file name, so the store
# looks up nothing that has another form: not a path, and not a character
# that no file name can hold.
_RUN_ID = re.compile(r"r-[0-9a-f]{10}")

# How much of a long text `run_as_text` writes, unless it is asked for every
# text in full.
_SHORT = 400

# How a run can end. "running" means it has not ended yet.
Outcome = Literal[
    "running",
    "finished",  # the agent handed in a result, and the result was accepted
    "gave up",  # the agent said the task cannot be done
    "handed over",  # it passed the task on to another agent (see handing_over.py)
    "step limit",  # it used all the steps it was allowed
    "time limit",  # it used all the time it was allowed
    "refused",  # the model declined to go on
    "cut off",  # a reply ran into the limit on its length
    "too long",  # the conversation grew longer than the model can read
    "error",  # the model could not be reached, or something else went wrong
    "stopped",  # a person stopped it
    "closed",  # a chat that the person closed
]


class RunError(SemanticAgentError):
    """A run record could not be found, read or written.

    The message is written for the user and is shown as it is by the command line.
    """


class CallRecord(BaseModel):
    """One tool call made by the model, and what came back."""

    # An unknown field in a stored file is an error.
    model_config = ConfigDict(extra="forbid")

    id: str = ""  # the id the model gave the call; our answer carried the same id
    name: str
    arguments: dict[str, Any]
    ok: bool | None = None  # None: the call was not answered (for example `finish`)
    answer: str = ""
    # The traceback, if the tool failed through a fault of the program itself
    # (a bug). It is kept for the person who mends the bug; the model is not
    # sent it. Empty for every other call.
    fault: str = ""
    seconds: float = 0.0


class StepRecord(BaseModel):
    """One step: what was sent to the model, and what it replied."""

    model_config = ConfigDict(extra="forbid")

    sent: str  # the text sent to the model (the answers to tool calls are in the step before)
    # In a chat: what the person typed, without what the program put in front
    # of it (the briefing, notes about decisions). Empty for steps in which
    # only tool answers were sent.
    person: str = ""
    reply: str  # the model's words
    calls: list[CallRecord] = Field(default_factory=list)
    stop: str  # why the model stopped: tools, end, cut_off, too_long or refused
    model: str  # the model that answered
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    seconds: float = 0.0  # how long the model took to reply


class ModeChange(BaseModel):
    """One choice of a mode in a chat: which mode, who chose it, and when.

    A chat is in manual mode unless its user chooses auto mode, in which
    the assistant decides some things at its own judgement (see
    ``tools/levels.py``). What it decided then is recorded as its own, so
    the record of the chat says who let it.
    """

    model_config = ConfigDict(extra="forbid")

    time: datetime
    mode: str  # "auto", or "manual" when auto mode was ended
    by: str  # the user's name


class Run(BaseModel):
    """One run of an agent, from the goal to the outcome."""

    model_config = ConfigDict(extra="forbid")

    id: str  # e.g. "r-3f9a1c0b72"
    kind: Literal["run", "chat"] = "run"
    agent: str  # the agent's name
    goal: str  # what it was asked to do
    model: str  # the model it ran on
    instructions: str  # the exact instructions it was given
    tools: list[str]  # the names of the tools it could use
    # Which switches held for it, in a sentence: the profile in use, and
    # the tools of the agent that were off (``switches_in_words``). Empty
    # where nothing was switched.
    switches: str = ""
    # In a chat: each time the user chose auto mode, or manual mode again.
    # Empty for a chat that stayed in manual mode, and for every run.
    mode_changes: list[ModeChange] = Field(default_factory=list)
    # In a chat: what the user was asked about and did not say yes to (a
    # proposal, a block, a file, an endpoint, an agent, by id or name). In
    # auto mode the assistant does not decide on these by itself: the user
    # is asked again. Kept here so that it holds in a reopened chat too.
    not_agreed_to: list[str] = Field(default_factory=list)
    version: str = __version__  # the version of this program
    started_at: datetime
    ended_at: datetime | None = None

    steps: list[StepRecord] = Field(default_factory=list)

    outcome: Outcome = "running"
    result: dict[str, Any] | None = None  # what the agent handed in, if it finished
    problem: str = ""  # why it did not finish, if it did not
    # What the program says about the run when it has ended, a line each:
    # counted from the records, not written by the model (``Agent.notes``).
    notes: list[str] = Field(default_factory=list)
    # The files this run made in the project folder: the notes of the large
    # matcher (``notetaker.py``). Counted from the project folder.
    files: list[str] = Field(default_factory=list)
    # A job that was passed on (``handing_over.py``): the name of the agent it
    # went to, in the record of the first run, where ``problem`` holds the
    # note for the other; and in that of the second the id of the first.
    handed_over_to: str = ""
    handed_over_by: str = ""

    @property
    def caller(self) -> str:
        """How this run is named in the records its tools create (blocks, proposals).

        A tool is told who calls it by this name; ``run_id_of`` reads the
        run's id out of it again.
        """

        return f"agent {self.agent}, run {self.id}"

    def tokens(self) -> tuple[int, int, int]:
        """Return the input, output and cached tokens of the whole run."""

        return (
            sum(step.input_tokens for step in self.steps),
            sum(step.output_tokens for step in self.steps),
            sum(step.cached_tokens for step in self.steps),
        )


def new_run(agent: str, goal: str, model: str, instructions: str, tools: list[str]) -> Run:
    """Begin the record of a run, and give it an id.

    The id is "r-" followed by ten characters of a fingerprint of the agent,
    the goal and the moment it started.
    """

    started = datetime.now(UTC)
    text = f"{agent}\n{goal}\n{started.isoformat()}"
    return Run(
        id="r-" + hashlib.sha256(text.encode()).hexdigest()[:10],
        agent=agent,
        goal=goal,
        model=model,
        instructions=instructions,
        tools=tools,
        started_at=started,
    )


class RunStore:
    """Reads and writes the run files in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path_of(self, run_id: str) -> Path:
        """Return the file a run is, or would be, stored in."""

        return self.folder / f"{run_id}.json"

    def save(self, run: Run) -> None:
        """Write a run to its file, replacing the file if it exists."""

        # indent=2 makes the file readable for people and for `git diff`.
        text = run.model_dump_json(indent=2) + "\n"
        try:
            write_safely(self.path_of(run.id), text.encode("utf-8"))
        except OSError as error:
            msg = f"cannot write {self.path_of(run.id)}: {error.strerror or error}"
            raise RunError(msg) from error
        log.log(
            DETAIL,
            "wrote the record of %s to %s: %d step(s), %s",
            run.id,
            self.path_of(run.id),
            len(run.steps),
            run.outcome,
        )

    def get(self, run_id: str) -> Run:
        """Return the run with this id.

        Raises:
            RunError: if there is no such run, or its file cannot be read as
                one, or holds another run than the one it is named after.
        """

        # Checked before any file is touched: see `_RUN_ID`.
        if not _RUN_ID.fullmatch(run_id):
            msg = f"no run '{run_id}' in {self.folder}"
            raise RunError(msg)

        path = self.path_of(run_id)
        try:
            # A file that cannot be read, or is not UTF-8, is a RunError.
            text = read_text_file(path, RunError)
        except FileNotFoundError:
            msg = f"no run '{run_id}' in {self.folder}"
            raise RunError(msg) from None

        try:
            run = Run.model_validate_json(text)
        except ValidationError as error:
            msg = f"{path} is not a valid run file:\n{describe_problems(error)}"
            raise RunError(msg) from error

        # A run's file is named after the run's id. A file that holds
        # another run is a copy that somebody made or renamed; reading it
        # would give that run a second time.
        if run.id != run_id:
            msg = (
                f"{path} holds the run '{run.id}', not the run it is named after; "
                "if it is a copy of another file, take it out of the folder"
            )
            raise RunError(msg)
        return run

    def all(self) -> list[Run]:
        """Return every stored run, oldest first."""

        if not self.folder.is_dir():
            return []  # no agent has run yet

        runs = []
        for path in self.folder.glob("r-*.json"):
            # Only a file whose name is an id is a run's file. Anything else
            # is not read: for example the copy that a program which keeps
            # two machines the same leaves behind when a file was changed
            # on both, "r-3f9a1c0b72.sync-conflict-....json".
            # (`stem` is the file name without ".json".)
            if not _RUN_ID.fullmatch(path.stem):
                continue
            runs.append(self.get(path.stem))
        runs.sort(key=lambda run: run.started_at)
        return runs


def runs_as_text(runs: Sequence[Run]) -> str:
    """Write runs as text: one run per line, in the order given.

    ``runs`` are the runs as ``RunStore.all`` returns them, oldest first. A
    line gives the id, when the run started (UTC), the agent, how it ended,
    how many steps it took, and what it was asked, on one line and cut at
    60 characters::

        r-3f9a1c0b72  2026-12-01 09:30  explorer   finished     2 steps  Which books?
    """

    lines = []
    for run in runs:
        started = run.started_at.strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"{run.id}  {started}  {run.agent:<9}  {run.outcome:<10}  "
            f"{len(run.steps):>2} steps  {_one_line(run.goal, 60)}"
        )

    if not lines:
        return "No runs."
    return "\n".join(lines)


def run_as_text(run: Run, *, full: bool = False) -> str:
    """Write one run as text: a few lines about it, each step, and how it ended.

    A step says what the model was sent and what it said, and each tool it
    called with the answer. A text longer than 400 characters is cut unless
    ``full`` is set, and the cut says how much was left out, and that
    "--full shows all" (the option of ``semantic-agent run show``). The
    traceback of a fault of the program is never cut.
    """

    input_tokens, output_tokens, cached_tokens = run.tokens()
    lines = [
        f"Run {run.id}  ({run.kind})",
        f"  agent:   {run.agent}",
        f"  model:   {run.model}",
        f"  goal:    {run.goal}",
    ]
    if run.handed_over_by:
        lines.append(f"  taken over from: run {run.handed_over_by}")
    # Which switches held, where some did (see ``Run.switches``).
    if run.switches:
        lines.append(f"  switches: {run.switches}")
    # When the chat was in auto mode, and who chose that.
    for change in run.mode_changes:
        at = change.time.strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f"  mode:    {change.mode}, chosen by {change.by} at {at} UTC")
    lines += [
        f"  started: {run.started_at.strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"  tokens:  {input_tokens} in ({cached_tokens} of them cached), {output_tokens} out",
    ]
    for number, step in enumerate(run.steps, start=1):
        lines.append("")
        lines += _step_as_lines(number, step, full)

    to_whom = f" to the {run.handed_over_to}" if run.handed_over_to else ""
    lines += ["", f"Outcome: {run.outcome}{to_whom}"]
    if run.problem:
        lines.append(f"  {run.problem}")
    if run.result is not None:
        lines.append(json.dumps(run.result, indent=2, ensure_ascii=False))
    lines += run.notes
    return "\n".join(lines)


def cost_as_text(run: Run) -> str:
    """Say in two sentences how many tokens a run has used so far.

    The first sentence adds up every step: what was sent to the model, how
    much of that the provider had kept from before (cached), and what the
    model wrote. The second gives the size of what was sent in the last
    step, which is about how long the conversation is now::

        Tokens so far: 2400 in (900 of them cached), 120 out. The conversation
        is now about 1400 tokens long

    The text has no full stop at its end: the chat's ``/cost`` goes on with
    "; /clear starts afresh.", and the tool ``show_cost`` ends it there.
    """

    input_tokens, output_tokens, cached_tokens = run.tokens()
    last = run.steps[-1].input_tokens if run.steps else 0
    return (
        f"Tokens so far: {input_tokens} in ({cached_tokens} of them cached), "
        f"{output_tokens} out. The conversation is now about {last} tokens long"
    )


def run_id_of(caller: str) -> str | None:
    """Return the id of the run that ``caller`` names, or ``None`` if it names none.

    ``caller`` is who a tool is told is calling it (``ToolContext.caller``).
    For a tool called in a run or a chat that is ``Run.caller``, such as
    "agent assistant, run r-3f9a1c0b72". From the terminal it is "command
    line", and from another chat program something else again: neither is
    a run of ours.
    """

    # `fullmatch` means the whole text must have this form, not a part of it.
    found = re.fullmatch(rf"agent .+, run ({_RUN_ID.pattern})", caller)
    return found.group(1) if found else None


def _step_as_lines(number: int, step: StepRecord, full: bool) -> list[str]:
    """Write one step: what the model said, and each tool it called with the answer."""

    lines = [f"Step {number}  ({step.model}, {step.seconds:g} s, stop: {step.stop})"]
    if step.sent:
        # What the model was sent in words. The end matters most: in a chat
        # it is what the person said, in a run it is the goal; what stands
        # in front of it is the briefing on the workspace.
        lines.append("  sent: " + _shorten_start(step.sent, full).replace("\n", "\n        "))
    if step.reply:
        lines.append("  says: " + _shorten(step.reply, full).replace("\n", "\n        "))
    for call in step.calls:
        arguments = json.dumps(call.arguments, ensure_ascii=False)
        lines.append(f"  calls {call.name} {_shorten(arguments, full)}")
        if call.ok is None:
            continue  # finish or give_up, which nothing answered
        mark = "ok" if call.ok else "failed"
        answer = _shorten(call.answer, full).replace("\n", "\n      ")
        lines.append(f"    -> {mark}: {answer}")
        if call.fault:
            # A bug in the program. Its traceback is never shortened: it is
            # what the bug is found by.
            lines.append("       a fault of the program; its traceback:")
            lines.append("         " + call.fault.replace("\n", "\n         "))
    return lines


def _shorten(text: str, full: bool) -> str:
    """Return ``text``, cut to a readable length unless ``full`` is set."""

    if full or len(text) <= _SHORT:
        return text
    return text[:_SHORT] + f" ... ({len(text) - _SHORT} more characters; --full shows all)"


def _shorten_start(text: str, full: bool) -> str:
    """Return ``text``, with its beginning cut off unless ``full`` is set."""

    if full or len(text) <= _SHORT:
        return text
    return f"({len(text) - _SHORT} earlier characters; --full shows all) ... " + text[-_SHORT:]


def _one_line(text: str, limit: int) -> str:
    """Squeeze ``text`` onto one line and shorten it to ``limit`` characters."""

    squeezed = " ".join(text.split())
    return squeezed if len(squeezed) <= limit else squeezed[: limit - 1] + "…"
