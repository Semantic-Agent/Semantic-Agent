"""The agent loop: let a model work with tools until it is done.

Two functions:

* ``take_turn`` sends one message to the model, runs the tools the model
  asks for, sends the answers back, and goes on like that until the model
  answers in words. It is the heart of both a run and a chat.
* ``run_agent`` is a whole run: it gives an agent its goal, takes turns
  until the agent hands in a result that passes its check, and keeps a
  record of everything.

How a run ends
--------------
The model cannot be forced to call a tool, so a run has two special tools
that the tool registry does not know, and the loop watches for them:

* ``finish``   its arguments are the agent's result. The result is checked;
               if it is not accepted, the model is told why and goes on.
* ``give_up``  for a task that cannot be done, so that a model is never
               forced to make a result up.

If the model stops without calling either, it is reminded. Every step
counts against the limit, so a model that never finishes ends the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent.agents.context import briefing, instructions_for
from semantic_agent.agents.provider import ProviderError, Reply, ToolAnswer, ToolCall, ToolSpec
from semantic_agent.agents.record import CallRecord, Run, RunStore, StepRecord, new_run
from semantic_agent.errors import SemanticAgentError
from semantic_agent.tools import ToolContext, ToolRegistry

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.provider import Conversation, Provider
    from semantic_agent.workspace import Workspace

# The two tools that end a run.
FINISH = "finish"
GIVE_UP = "give_up"

# What the model is told when it stops without ending the run properly.
_REMINDER = (
    "You stopped without ending the task. If it is done, call finish with your "
    "result. If it cannot be done, call give_up and say why."
)


class TurnInterrupted(KeyboardInterrupt):
    """A person pressed Ctrl-C while the tools of a reply were running.

    The model has asked for these calls, and a conversation can only go on
    once every call has an answer. So the interruption carries them, and
    whoever goes on (a chat) answers them first, as "interrupted".

    It is a kind of KeyboardInterrupt, so code that stops on Ctrl-C (a run)
    stops on this too.
    """

    def __init__(self, calls: tuple[ToolCall, ...]) -> None:
        super().__init__()
        self.calls = calls


class GiveUpArguments(BaseModel):
    """The arguments of the ``give_up`` tool."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(description="Why the task cannot be done.")


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Limits:
    """How long a run may go on."""

    max_steps: int = 16  # a step is one reply of the model
    max_seconds: float = 300.0


@dataclass(frozen=True)
class Turn:
    """How one turn ended."""

    # "answered"    the model answered in words
    # "ending"      the model called finish or give_up, on its own
    # "refused"     the model declined to go on
    # "cut_off"     a reply ran into the limit on its length
    # "step_limit"  the turn used all the steps it was allowed
    # "time_limit"  the turn ran past the time it was allowed
    ended: Literal["answered", "ending", "refused", "cut_off", "step_limit", "time_limit"]
    reply: Reply
    # For "ending": the finish or give_up call. It has not been answered yet.
    ending_call: ToolCall | None = None
    # For "step_limit" and "time_limit": answers to tool calls that were not
    # sent any more.
    unsent: tuple[ToolAnswer, ...] = ()


def take_turn(
    conversation: Conversation,
    registry: ToolRegistry,
    context: ToolContext,
    record: Run,
    *,
    text: str = "",
    answers: Sequence[ToolAnswer] = (),
    ending_tools: frozenset[str] = frozenset(),
    max_steps: int,
    deadline: float | None = None,
    on_step: Callable[[StepRecord], None] | None = None,
) -> Turn:
    """Send one message, and run tools until the model answers in words.

    ``text`` and ``answers`` are what is sent first. ``registry`` holds the
    tools the model may use; every step is added to ``record``.
    ``ending_tools`` names tools that end the turn when the model calls one
    on its own (``finish`` and ``give_up`` in a run; none in a chat).
    ``max_steps`` is how many steps the whole record may have, and
    ``deadline`` (a value of ``time.monotonic()``) when the turn must stop.

    Raises:
        ProviderError: if the model cannot be reached.
    """

    while True:
        # One step: send, and wait for the reply.
        started = monotonic()
        reply = conversation.send(text, answers)
        step = StepRecord(
            sent=text,
            reply=reply.text,
            stop=reply.stop,
            model=reply.model,
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            cached_tokens=reply.usage.cached_tokens,
            seconds=round(monotonic() - started, 2),
        )
        record.steps.append(step)

        # A reply that was cut off may hold half a tool call, so its calls
        # are not run.
        if reply.stop in ("refused", "cut_off"):
            _report(step, on_step)
            return Turn(ended=reply.stop, reply=reply)

        if not reply.calls:
            _report(step, on_step)
            return Turn(ended="answered", reply=reply)

        # The model called finish or give_up, and nothing else: the turn
        # ends, and the caller decides what to answer.
        only_call = reply.calls[0] if len(reply.calls) == 1 else None
        if only_call is not None and only_call.name in ending_tools:
            step.calls.append(CallRecord(name=only_call.name, arguments=only_call.arguments))
            _report(step, on_step)
            return Turn(ended="ending", reply=reply, ending_call=only_call)

        # Run every tool the model asked for, in order.
        new_answers = []
        try:
            for call in reply.calls:
                call_started = monotonic()
                if call.name in ending_tools:
                    # finish or give_up together with other calls: the model
                    # has not seen the results of those yet, so it is too early.
                    ok = False
                    answer = f"Call {call.name} on its own, after you have read the other results."
                else:
                    result = registry.run(context, call.name, call.arguments)
                    ok, answer = result.ok, result.text
                new_answers.append(ToolAnswer(call_id=call.id, ok=ok, text=answer))
                step.calls.append(
                    CallRecord(
                        name=call.name,
                        arguments=call.arguments,
                        ok=ok,
                        answer=answer,
                        seconds=round(monotonic() - call_started, 2),
                    )
                )
        except KeyboardInterrupt:
            _report(step, on_step)
            raise TurnInterrupted(reply.calls) from None
        _report(step, on_step)

        if len(record.steps) >= max_steps:
            return Turn(ended="step_limit", reply=reply, unsent=tuple(new_answers))
        if deadline is not None and monotonic() > deadline:
            return Turn(ended="time_limit", reply=reply, unsent=tuple(new_answers))

        # Go round again: all the answers go back together.
        text, answers = "", new_answers


def run_agent(
    agent: Agent,
    goal: str,
    provider: Provider,
    registry: ToolRegistry,
    workspace: Workspace,
    *,
    limits: Limits | None = None,
    on_step: Callable[[StepRecord], None] | None = None,
) -> Run:
    """Run an agent on a goal, and return the record of the run.

    The record is saved in the workspace's ``runs/`` folder after every
    step, so that a run that is interrupted still leaves its record.

    A run never raises for something that went wrong during the run: the
    record says how it ended (see ``Outcome`` in ``record.py``).
    """

    limits = limits if limits is not None else Limits()

    # The agent may only use the tools it names. A small registry of its own
    # makes sure of that: any other tool simply does not exist for it.
    own_tools = ToolRegistry(
        [tool for name in agent.tools if (tool := registry.find(name)) is not None]
    )
    specs = [ToolSpec(tool.name, tool.description, tool.schema()) for tool in own_tools.all()]
    specs.append(_finish_spec(agent))
    specs.append(_GIVE_UP_SPEC)

    instructions = instructions_for(agent.name)
    run = new_run(agent.name, goal, provider.model, instructions, [spec.name for spec in specs])
    store = RunStore(workspace.runs_dir)
    context = ToolContext(workspace=workspace, caller=run.caller)

    def after_step(step: StepRecord) -> None:
        store.save(run)
        if on_step is not None:
            on_step(step)

    def end(outcome: str, problem: str = "") -> Run:
        run.outcome = outcome  # type: ignore[assignment]  # one of the Outcome words
        run.problem = problem
        run.ended_at = datetime.now(UTC)
        store.save(run)
        return run

    store.save(run)
    deadline = monotonic() + limits.max_seconds

    # The first message: what there is to know about the workspace, then the goal.
    text = briefing(workspace) + "\n\nYour task:\n" + goal
    answers: list[ToolAnswer] = []

    try:
        conversation = provider.start(instructions, specs)
        while True:
            if len(run.steps) >= limits.max_steps:
                return end("step limit", f"the run used all {limits.max_steps} steps")
            if monotonic() > deadline:
                return end("time limit", f"the run took more than {limits.max_seconds:g} seconds")

            turn = take_turn(
                conversation,
                own_tools,
                context,
                run,
                text=text,
                answers=answers,
                ending_tools=frozenset({FINISH, GIVE_UP}),
                max_steps=limits.max_steps,
                deadline=deadline,
                on_step=after_step,
            )

            if turn.ended == "refused":
                return end("refused", "the model declined to go on")
            if turn.ended == "cut_off":
                return end("cut off", "a reply was longer than allowed; raise max_tokens")
            if turn.ended == "step_limit":
                return end("step limit", f"the run used all {limits.max_steps} steps")
            if turn.ended == "time_limit":
                return end("time limit", f"the run took more than {limits.max_seconds:g} seconds")

            if turn.ended == "answered":
                # The model stopped without finish or give_up: remind it.
                text, answers = _REMINDER, []
                continue

            # The model called finish or give_up.
            call = turn.ending_call
            assert call is not None  # "ending" always carries the call
            if call.name == GIVE_UP:
                return end("gave up", str(call.arguments.get("reason", "")))

            problem = _problem_with_result(agent, context, run, call)
            if problem is None:
                return end("finished")
            # Not accepted: say why, as the answer to the finish call.
            text = ""
            answers = [
                ToolAnswer(call.id, ok=False, text=f"Your result was not accepted: {problem}")
            ]
            run.steps[-1].calls[-1].ok = False
            run.steps[-1].calls[-1].answer = answers[0].text

    except ProviderError as error:
        return end("error", str(error))
    except SemanticAgentError as error:
        # For example the workspace's ontology could not be read.
        return end("error", str(error))
    except KeyboardInterrupt:
        return end("stopped", "stopped by the user")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _problem_with_result(
    agent: Agent, context: ToolContext, run: Run, call: ToolCall
) -> str | None:
    """Check the result an agent handed in. Return what is wrong with it, or None.

    If the result is accepted, it is stored in the run.
    """

    try:
        # pydantic checks the arguments against the agent's result model.
        result = agent.result.model_validate(call.arguments)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'result'}: {problem['msg']}"
            for problem in error.errors()
        )
        return f"it does not have the right shape ({problems})"

    problem = agent.check(context, run, result)
    if problem is None:
        run.result = result.model_dump()
    return problem


def _finish_spec(agent: Agent) -> ToolSpec:
    """Describe the ``finish`` tool of an agent: its arguments are the agent's result."""

    return ToolSpec(
        name=FINISH,
        description=(
            "Hand in your result and end the task. Call this on its own, once the task "
            "is done. The result is checked; if it is not accepted you are told why."
        ),
        schema=agent.result.model_json_schema(),
    )


_GIVE_UP_SPEC = ToolSpec(
    name=GIVE_UP,
    description=(
        "End the task without a result, because it cannot be done. Call this on its "
        "own and say why. Use it instead of making a result up."
    ),
    schema=GiveUpArguments.model_json_schema(),
)


def _report(step: StepRecord, on_step: Callable[[StepRecord], None] | None) -> None:
    """Tell whoever is listening that a step is complete."""

    if on_step is not None:
        on_step(step)
