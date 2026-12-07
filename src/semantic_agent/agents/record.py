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
* ``Run``         the whole run
* ``RunStore``    reads and writes the files
"""

from __future__ import annotations

import hashlib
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
    from pathlib import Path

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The form of a run's id: "r-" and ten characters of a fingerprint (see
# `new_run`). An id that a person gives becomes a file name, so the store
# looks up nothing that has another form: not a path, and not a character
# that no file name can hold.
_RUN_ID = re.compile(r"r-[0-9a-f]{10}")

# How a run can end. "running" means it has not ended yet.
Outcome = Literal[
    "running",
    "finished",  # the agent handed in a result, and the result was accepted
    "gave up",  # the agent said the task cannot be done
    "step limit",  # it used all the steps it was allowed
    "time limit",  # it used all the time it was allowed
    "refused",  # the model declined to go on
    "cut off",  # a reply ran into the limit on its length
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
    stop: str  # why the model stopped: tools, end, cut_off or refused
    model: str  # the model that answered
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    seconds: float = 0.0  # how long the model took to reply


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
    version: str = __version__  # the version of this program
    started_at: datetime
    ended_at: datetime | None = None

    steps: list[StepRecord] = Field(default_factory=list)

    outcome: Outcome = "running"
    result: dict[str, Any] | None = None  # what the agent handed in, if it finished
    problem: str = ""  # why it did not finish, if it did not

    @property
    def caller(self) -> str:
        """How this run is named in the records its tools create (blocks, proposals)."""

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
