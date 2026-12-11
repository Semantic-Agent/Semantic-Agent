"""The -p mode: the assistant is given one task, works on it by itself, and gives one result.

In a chat a person is at the keyboard: they read along, answer questions,
and decide on each proposal as it is made. In -p mode nobody is there. The
assistant gets one message, takes as many steps as the task needs (each a
request to the model and the tools the model calls), and ends with one
result. ``semantic-agent -p "..."`` runs it (``cli_p.py``).

It is the chat's session (``chat.py``) used once, with three differences:

* the assistant is told how such a run works (``prompts/p-mode.md``) in
  place of how a conversation works;
* its tools are run in the mode "-p" (``tools/levels.py``): a tool that
  decides, or reaches outside the project, is not run;
* nobody is asked about a proposal. A proposal that is made waits, and the
  result names it.

The run is kept as a chat is, in ``runs/r-ID.json``, so it can be looked at
with ``run show`` and gone on with. Its answer is also written alone into a
second file beside it, ``runs/r-ID.answer.md``, and into a file the person
names, if they name one (``--output FILE``).

``run_p_mode`` does the work and returns a ``Result``: what a program that
started the run wants to know.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.agents.catalog import AGENTS
from semantic_agent.agents.chat import ChatSession
from semantic_agent.agents.loop import Limits
from semantic_agent.blocks import BlockStore
from semantic_agent.errors import SemanticAgentError
from semantic_agent.proposals import ProposalStore
from semantic_agent.tools import default_registry

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from semantic_agent.agents.chat import ChatIO
    from semantic_agent.agents.loop import Turn
    from semantic_agent.agents.provider import Provider
    from semantic_agent.agents.record import Run
    from semantic_agent.settings import ModelConfig
    from semantic_agent.workspace import Workspace


class PModeError(SemanticAgentError):
    """A run in -p mode cannot begin: no model is chosen, or an option cannot be used."""


@dataclass(frozen=True)
class Result:
    """What became of a run in -p mode."""

    run: str  # the id of the record, such as r-3f9a1c0b72; "" if nothing was kept
    ok: bool  # True if the assistant ended with an answer
    answer: str  # the assistant's last words; "" if it wrote none
    model: str  # the model's id, such as claude-opus-5-5
    tools: list[dict[str, object]]  # each call: {"name": ..., "ok": ...}
    proposals: list[str]  # the ids of the proposals made; they wait for a person
    blocks: list[str]  # the ids of the blocks written
    tokens: dict[str, int]  # {"in": ..., "out": ...}, of this run
    error: str = ""  # why the assistant did not end with an answer; "" if it did
    answer_file: Path | None = None  # where the answer was also written; None if there is none
    output: Path | None = None  # the file the person named, if the answer was written to it

    def as_json(self) -> dict[str, object]:
        """Return the result as a program reads it (``--json``)."""

        data: dict[str, object] = {
            "run": self.run,
            "ok": self.ok,
            "answer": self.answer,
            "model": self.model,
            "tools": self.tools,
            "proposals": self.proposals,
            "blocks": self.blocks,
            "tokens": self.tokens,
        }
        if not self.ok:
            data["error"] = self.error
        return data


def run_p_mode(
    workspace: Workspace,
    task: str,
    *,
    io: ChatIO,
    person: str,
    model_name: str | None = None,
    resume: Run | None = None,
    effort: str | None = None,
    steps: int | None = None,
    seconds: float | None = None,
    files: Sequence[Path] = (),
    output: Path | None = None,
    force: bool = False,
    make_provider: Callable[[ModelConfig], Provider] | None = None,
    project_words: str = "",
) -> Result:
    """Give the assistant one task, let it work by itself, and return what became of it.

    ``io`` is how the run is shown while it happens (see ``ChatIO``); its
    ``ask`` is never used. ``resume`` is the record of an earlier chat or
    run to go on with. ``effort``, ``steps`` and ``seconds`` hold for this
    run in place of what the settings say; left out, the settings hold.
    ``files`` are attached to the task. ``output`` is a file to write the
    answer to as well; one that exists is replaced only with ``force``.
    ``make_provider`` turns a model's
    settings into a provider; by default the real ones (the tests pass a
    scripted one). ``project_words`` is " --project FOLDER" if the person
    named the project, for a command that the result suggests.

    Raises:
        PModeError: if no model is chosen, effort cannot be set for it, or
            the file for the answer exists already or has no folder.
        ChatError: if a file cannot be attached.
        SemanticAgentError: if there is no model of that name, or the
            project's ontologies cannot be read.

    In all these cases nothing has been sent to a model.
    """

    if output is not None:
        _require_a_place_for(output, force)
    name, config = _the_model(workspace, model_name)
    if effort is not None:
        # The levels this model takes (see ``ModelConfig.efforts``).
        levels = config.efforts
        if not levels:
            msg = (
                "--effort can only be set for Claude, for a model at OpenAI and for a server "
                "of your own; "
                f"the model '{name}' has no such setting"
            )
            raise PModeError(msg)
        if effort not in levels:
            msg = f"--effort is one of: {', '.join(levels)}"
            raise PModeError(msg)

    # What the settings say, unless this run was told otherwise.
    limits = Limits(
        max_steps=steps if steps is not None else workspace.settings.agents.max_steps,
        max_seconds=seconds if seconds is not None else workspace.settings.agents.max_seconds,
    )
    session = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        io,
        person=person,
        model_name=name,
        make_provider=make_provider,
        limits=limits,
        resume=resume,
        ending="p-mode",  # how such a run works: prompts/p-mode.md
        mode="-p",  # which tools the assistant may call by itself
        effort=effort,
    )
    for path in files:
        session.attach_file(path)

    # Say where the task will be sent, before anything is sent.
    config = session.config or config
    io.show(f"Semantic Agent -p · model '{name}' ({config.model}, at {config.location})")

    # What is there before the run, to tell afterwards what the run made.
    proposals_before = {proposal.id for proposal in ProposalStore(workspace.proposals_dir).all()}
    blocks_before = {block.id for block in BlockStore(workspace.blocks_dir).all()}
    steps_before = len(session.record.steps)

    turn = session.take_a_turn(task)
    # (A model was chosen above, so a turn was taken.)
    assert turn is not None
    caller = session.record.caller
    new_steps = session.record.steps[steps_before:]
    record = session.close()

    answer = turn.reply.text.strip() if turn.reply is not None else ""
    error = _why_it_did_not_answer(turn, answer, limits, project_words)

    # The answer alone, in a file beside the record.
    answer_file = None
    if record is not None and answer:
        answer_file = workspace.runs_dir / f"{record.id}.answer.md"
        answer_file.write_text(answer + "\n", encoding="utf-8")

    # And in the file the person named. What the assistant wrote last is
    # written there also when the run could not end; if it wrote nothing,
    # no file is made.
    written_to = None
    if output is not None and answer:
        try:
            output.write_text(answer + "\n", encoding="utf-8")
        except OSError as problem:
            # The work is done and kept; only this copy could not be made.
            error = error or f"cannot write {output}: {problem.strerror or problem}"
        else:
            written_to = output

    return Result(
        run=record.id if record is not None else "",
        ok=not error,
        answer=answer,
        model=config.model,
        tools=[{"name": call.name, "ok": call.ok} for step in new_steps for call in step.calls],
        proposals=[
            proposal.id
            for proposal in ProposalStore(workspace.proposals_dir).all()
            if proposal.id not in proposals_before and proposal.created_by == caller
        ],
        blocks=[
            block.id
            for block in BlockStore(workspace.blocks_dir).all()
            if block.id not in blocks_before
            and block.created_by == caller
            and block.selector.kind == "written"
        ],
        tokens={
            "in": sum(step.input_tokens for step in new_steps),
            "out": sum(step.output_tokens for step in new_steps),
        },
        error=error,
        answer_file=answer_file,
        output=written_to,
    )


def _require_a_place_for(output: Path, force: bool) -> None:
    """Make sure the answer can be written to ``output`` before anything is sent.

    A run can take long and costs something. So what can be known to go
    wrong with the file is looked for first.

    Raises:
        PModeError: if the file exists and ``force`` is not given, or its
            folder is not there.
    """

    if output.exists() and not force:
        msg = f"{output} already exists; pass --force to replace it"
        raise PModeError(msg)
    # (`absolute()` gives the full path, so that "answer.md" has a folder to name.)
    folder = output.absolute().parent
    if not folder.is_dir():
        msg = f"cannot write {output}: the folder {folder} is not there"
        raise PModeError(msg)


def _the_model(workspace: Workspace, model_name: str | None) -> tuple[str, ModelConfig]:
    """Return the model of the run, with its name: the one named, or the usual one.

    Raises:
        PModeError: if none is named and there is no usual one. A chat then
            starts without a model and the person chooses one in it; here
            nobody is there to choose.
        ManifestError: if there is no model of that name.
    """

    name = model_name if model_name is not None else workspace.usual_model_name()
    if name is None:
        settings = workspace.settings
        names = ", ".join(sorted(settings.models))
        # A model whose table is wrong was left out, and may be why there is
        # no usual one: say which, and what is wrong with it.
        left_out = "".join(f". Left out: {wrong.said}" for wrong in settings.left_out.values())
        if settings.chosen_from():
            msg = "several models are declared and none is the usual one"
        else:
            msg = "no model that can be used is declared"
        raise PModeError(f"{msg}. Name one with --model NAME: {names}{left_out}")
    return workspace.model(name)


def _why_it_did_not_answer(turn: Turn, answer: str, limits: Limits, project_words: str) -> str:
    """Return why the run did not end with an answer, or "" if it did."""

    to_go_on = f'To let it go on: semantic-agent -p "continue" --continue{project_words}.'
    if turn.ended == "step_limit":
        return (
            f"The assistant used all {limits.max_steps} steps and had not ended. {to_go_on} "
            "To give it more: --steps N, or [agents] max_steps in the settings"
        )
    if turn.ended == "time_limit":
        return (
            f"The assistant worked for all {limits.max_seconds:g} seconds and had not ended. "
            f"{to_go_on} To give it more: --seconds N, or [agents] max_seconds in the settings"
        )
    if turn.ended == "error":
        return turn.problem
    if turn.ended == "interrupted":
        return "The run was stopped before the assistant had ended"
    if turn.ended == "refused":
        return "The model declined to answer this"
    if turn.ended == "cut_off":
        return "The reply was too long and was cut off"
    if turn.ended == "too_long":
        return "The conversation grew longer than the model can read"
    if not answer:
        return "The model answered nothing"
    return ""
