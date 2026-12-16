"""The agent loop: let a model work with tools until it is done.

Two functions:

* ``take_turn`` sends one message to the model, runs the tools the model
  asks for, sends the answers back, and goes on like that until the model
  answers in words. It is the heart of both a run and a chat. However a
  turn ends (an answer, a limit, Ctrl-C, a model that cannot be reached),
  it says what the model is still owed, so the conversation can go on.
* ``run_agent`` is a whole run: it gives an agent its goal, takes turns
  until the agent hands in a result that passes its check, and keeps a
  record of everything.

How a run ends
--------------
The model cannot be forced to call a tool, so a run has special tools
that the tool registry does not know, and the loop watches for them:

* ``finish``   its arguments are the agent's result. The result is checked;
               if it is not accepted, the model is told why and goes on.
* ``give_up``  for a task that cannot be done, so that a model is never
               forced to make a result up. Its argument is the reason; if
               that is missing, the model is told and goes on.
* ``hand_over``  only for an agent that can pass its job on to another one
               (``Agent.hands_over_to``), and only where that is allowed. Its
               argument is a note for the other. What happens then is in
               ``handing_over.py``.

If the model stops without calling any of them, it is reminded. Every step
counts against the limit, so a model that never finishes ends the run.
"""

from __future__ import annotations

import logging
import re
import traceback
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent.agents.catalog import switches_in_words, tools_given_to
from semantic_agent.agents.context import briefing, instructions_for
from semantic_agent.agents.notetaker import NoteTaker, notes_about
from semantic_agent.agents.provider import (
    UNREADABLE_CALL,
    ProviderError,
    Reply,
    ToolAnswer,
    ToolCall,
    ToolSpec,
)
from semantic_agent.agents.record import CallRecord, Run, RunStore, StepRecord, new_run
from semantic_agent.alignments import AlignmentError, AlignmentStore
from semantic_agent.debug import DETAIL, traceback_of
from semantic_agent.errors import SemanticAgentError
from semantic_agent.switches import switches_of
from semantic_agent.tools import ToolContext, ToolRegistry

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.provider import Conversation, Provider
    from semantic_agent.settings import ModelConfig
    from semantic_agent.switches import Switches
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py). It speaks as two
# parts of the tool: as "agent" about a turn and a run, and as "model" about
# each reply, because a reply is told here in the same words for every model.
log = logging.getLogger(__name__)
model_log = logging.getLogger("semantic_agent.agents.provider")

# How a turn can end, in words for the debug log (see ``Turn.ended``).
_HOW_A_TURN_ENDS = {
    "answered": "the model answered in words",
    "ending": "the model called finish or give_up",
    "refused": "the model declined to go on",
    "cut_off": "a reply ran into the limit on its length",
    "too_long": "the conversation is longer than the model can read",
    "step_limit": "all the steps allowed were used",
    "time_limit": "the time allowed ran out",
    "interrupted": "stopped from the keyboard",
    "error": "the model could not be asked",
}

# The tools that end a run: two that every agent has, and one for an agent
# that may pass its job on.
FINISH = "finish"
GIVE_UP = "give_up"
HAND_OVER = "hand_over"

# What the model is told when it stops without ending the run properly.
_REMINDER = (
    "You stopped without ending the task. If it is done, call finish with your "
    "result. If it cannot be done, call give_up and say why."
)


class GiveUpArguments(BaseModel):
    """The arguments of the ``give_up`` tool."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(description="Why the task cannot be done.")


class HandOverArguments(BaseModel):
    """The arguments of the ``hand_over`` tool."""

    model_config = ConfigDict(extra="forbid")

    note: str = Field(
        description=(
            "Why you hand over, and what you saw that helps the other: a few sentences. The "
            "user reads it too."
        )
    )


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Limits:
    """How long a run may go on."""

    max_steps: int = 16  # a step is one reply of the model
    max_seconds: float = 300.0


@dataclass(frozen=True)
class Turn:
    """How one turn ended, and what the model is still owed.

    A conversation can only go on if every tool call of the model's last
    reply gets an answer. So however a turn ends, it says which answers
    (``unsent``) and which text (``unsent_text``) the model has not received
    yet. Whoever continues the conversation sends them with the next message.

    One case is special: after "refused", ``unsent_text`` holds the words
    the model declined. They did not arrive, but sending them again as they
    are would be declined again.
    """

    # "answered"     the model answered in words
    # "ending"       the model called finish or give_up, on its own
    # "refused"      the model declined to go on
    # "cut_off"      a reply ran into the limit on its length
    # "too_long"     the conversation has grown longer than the model can read
    # "step_limit"   the turn used all the steps it was allowed
    # "time_limit"   the turn ran past the time it was allowed
    # "interrupted"  a person pressed Ctrl-C
    # "error"        the model could not be reached; ``problem`` says why
    ended: Literal[
        "answered",
        "ending",
        "refused",
        "cut_off",
        "too_long",
        "step_limit",
        "time_limit",
        "interrupted",
        "error",
    ]
    # The model's last reply; None if the turn ended before any reply came.
    reply: Reply | None = None
    # For "ending": the finish or give_up call. It has not been answered yet.
    ending_call: ToolCall | None = None
    # What the model has not received yet.
    unsent_text: str = ""
    unsent: tuple[ToolAnswer, ...] = ()
    # For "error": what went wrong, in words for the user.
    problem: str = ""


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
    on_text: Callable[[str], None] | None = None,
    on_call: Callable[[CallRecord], None] | None = None,
    before_tools: Callable[[], None] | None = None,
    context_now: Callable[[], ToolContext] | None = None,
) -> Turn:
    """Send one message, and run tools until the model answers in words.

    ``text`` and ``answers`` are what is sent first. ``registry`` holds the
    tools the model may use; every step is added to ``record``.
    ``ending_tools`` names tools that end the turn when the model calls one
    on its own (``finish`` and ``give_up`` in a run; none in a chat).
    ``max_steps`` is how many steps the whole record may have, and
    ``deadline`` (a value of ``time.monotonic()``) when the turn must stop:
    no tool is begun after it.

    Three functions let a caller follow the turn while it happens:
    ``on_text`` is given each piece of the model's words as it arrives,
    ``on_call`` each tool call as soon as it has been carried out, and
    ``on_step`` each step when it is complete.

    ``before_tools`` is called each time the model has asked for tools, when
    its reply is in ``record`` and before the first tool is run. Whoever
    keeps the record in a file saves it there, so that a tool which reads
    the record of its own run (``show_cost``) finds it up to date.

    ``context_now`` gives the context that holds at this moment. A tool can
    change the project in the middle of a turn (``add_ontology`` declares a
    new ontology), and the tools called after it must see the project as it
    is then. Whoever loads the project again after such a tool, as a chat
    does, passes this function; it is asked before every tool call, and
    ``context`` is what the turn begins with.

    This function does not raise when the model cannot be reached or a
    person presses Ctrl-C: the returned ``Turn`` says so, and says what the
    model is still owed. That holds for a Ctrl-C at any of the slow moments
    of a turn: while the model is waited for, while a tool is carried out,
    and while one of the caller's functions above shows or saves something.
    (If Ctrl-C got out of here at such a moment, nobody would know which
    answers the model has not received, and its calls would stay unanswered.)
    """

    while True:
        # One step: send, and wait for the reply. If sending fails, the
        # conversation is left as it was (see ``Conversation.send``), so
        # what we tried to send is still owed.
        started = monotonic()
        number = len(record.steps) + 1  # for the debug log: which step of the record this is
        log.log(
            DETAIL,
            "step %d: sending %d answer(s) to tool calls and %d character(s) of text",
            number,
            len(answers),
            len(text),
        )
        try:
            reply = conversation.send(text, answers, on_text)
        except ProviderError as error:
            model_log.debug("step %d: the model could not be asked: %s", number, error)
            # At the detailed level: where in the code the error came from.
            model_log.log(DETAIL, "where that came from:\n%s", traceback.format_exc().rstrip())
            return _ended(
                Turn(ended="error", unsent_text=text, unsent=tuple(answers), problem=str(error))
            )
        except KeyboardInterrupt:
            return _ended(Turn(ended="interrupted", unsent_text=text, unsent=tuple(answers)))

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
        model_log.debug(
            "reply %d from %s: stopped for '%s'; %d character(s) of words, %d tool call(s); "
            "%d tokens in (%d of them kept from before), %d out (%.2f s)",
            number,
            reply.model,
            reply.stop,
            len(reply.text),
            len(reply.calls),
            reply.usage.input_tokens,
            reply.usage.cached_tokens,
            reply.usage.output_tokens,
            monotonic() - started,
        )

        if reply.stop == "refused":
            # A refused exchange is not kept in the conversation, so nothing
            # we sent with it has reached the model: the answers are still
            # owed, and so is the text. Whoever goes on must not send the
            # same words again, which would be declined again; but what
            # stood in front of them (in a chat: the briefing, a note about
            # a decision) is still to be sent (see ``Owed.settle``).
            return _ended(
                _shown(
                    step,
                    on_step,
                    Turn(ended="refused", reply=reply, unsent_text=text, unsent=tuple(answers)),
                )
            )

        if reply.stop in ("cut_off", "too_long"):
            # A reply that was cut off may hold half a tool call, so its
            # calls are not run. They still need an answer. That holds for
            # both ways a reply breaks off: at the limit on its own length,
            # and when the whole conversation is longer than the model can
            # read. The turn says which of the two it was.
            not_run = tuple(
                ToolAnswer(call.id, ok=False, text="Not run: your reply was cut off.")
                for call in reply.calls
            )
            return _ended(
                _shown(step, on_step, Turn(ended=reply.stop, reply=reply, unsent=not_run))
            )

        if not reply.calls:
            return _ended(_shown(step, on_step, Turn(ended="answered", reply=reply)))

        # The model called finish or give_up, and nothing else: the turn
        # ends, and the caller decides what to answer.
        only_call = reply.calls[0] if len(reply.calls) == 1 else None
        if only_call is not None and only_call.name in ending_tools:
            step.calls.append(
                CallRecord(id=only_call.id, name=only_call.name, arguments=only_call.arguments)
            )
            return _ended(
                _shown(step, on_step, Turn(ended="ending", reply=reply, ending_call=only_call))
            )

        # From here on, a Ctrl-C does not end the turn at once: every call
        # of this reply must get an answer first, so the calls that are left
        # are answered with "Not run".
        interrupted = False

        # The reply is in the record now. Let whoever keeps the record save
        # it, before a tool may want to read it.
        if before_tools is not None:
            try:
                before_tools()
            except KeyboardInterrupt:
                interrupted = True

        # Run every tool the model asked for, in order.
        new_answers: list[ToolAnswer] = []
        out_of_time = False
        for call in reply.calls:
            call_started = monotonic()
            fault = ""  # the traceback, if this call meets a bug in the program
            if deadline is not None and call_started > deadline:
                # The time allowed ran out while the model wrote this reply,
                # or while an earlier call of it was carried out. No tool is
                # begun after that: the limit holds for every one of them.
                out_of_time = True
            if interrupted:
                # Ctrl-C was pressed during an earlier call of this reply.
                ok, answer = False, "Not run: the person interrupted."
            elif out_of_time:
                ok, answer = False, "Not run: the time allowed ran out."
            elif call.name in ending_tools:
                # finish or give_up together with other calls: the model
                # has not seen the results of those yet, so it is too early.
                ok = False
                answer = f"Call {call.name} on its own, after you have read the other results."
            elif call.name == UNREADABLE_CALL:
                # The provider could not read the arguments the model wrote,
                # so there is nothing to run. The model is told what was wrong.
                ok = False
                answer = (
                    "Not run: the arguments of this call were not valid JSON. "
                    "Make the call again, with its arguments as one JSON object."
                )
            else:
                if context_now is not None:
                    # The project as it is now: an earlier call of this
                    # turn may have changed it.
                    context = context_now()
                try:
                    result = registry.run(context, call.name, call.arguments)
                    ok, answer = result.ok, result.text
                except KeyboardInterrupt:
                    interrupted = True
                    ok, answer = False, "Interrupted by the person before it finished."
                except Exception as error:
                    # A fault of the program itself: a tool hands back the
                    # errors it foresees as a failed result, so whatever
                    # arrives here is a bug. It must not cost a long chat or
                    # an unattended run, so the turn goes on. The bug still
                    # keeps its traceback: it is recorded with the call,
                    # written to the debug log, and shown to the person by
                    # whoever shows the call. The model is told only that
                    # the tool failed, and the sort of error: the error's own
                    # words may hold a full path, and would not help it.
                    fault = traceback_of(error).rstrip()
                    ok = False
                    answer = (
                        "Not carried out: this tool failed through a fault of the program "
                        f"itself ({type(error).__name__}). It is not your mistake, and the "
                        "same call would fail again. Go on without it, and tell the person "
                        "that the tool failed."
                    )
                    log.debug(
                        "the tool %s failed through a fault of the program; the turn goes on:\n%s",
                        call.name,
                        fault,
                    )
            new_answers.append(ToolAnswer(call_id=call.id, ok=ok, text=answer))
            step.calls.append(
                CallRecord(
                    id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                    ok=ok,
                    answer=answer,
                    fault=fault,
                    seconds=round(monotonic() - call_started, 2),
                )
            )
            if on_call is not None:
                # The call has been carried out and is in the record. A
                # Ctrl-C while the caller shows it does not undo that: the
                # answer stays, and the calls after it are not run.
                try:
                    on_call(step.calls[-1])
                except KeyboardInterrupt:
                    interrupted = True
        if not _report(step, on_step):
            interrupted = True

        if interrupted:
            return _ended(Turn(ended="interrupted", reply=reply, unsent=tuple(new_answers)))
        if out_of_time:
            return _ended(Turn(ended="time_limit", reply=reply, unsent=tuple(new_answers)))
        if len(record.steps) >= max_steps:
            return _ended(Turn(ended="step_limit", reply=reply, unsent=tuple(new_answers)))
        if deadline is not None and monotonic() > deadline:
            return _ended(Turn(ended="time_limit", reply=reply, unsent=tuple(new_answers)))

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
    switches: Switches | None = None,
    notes: bool = True,
    takes_over: Agent | None = None,
    handed_over_by: Run | None = None,
    model: tuple[str, ModelConfig] | None = None,
) -> Run:
    """Run an agent on a goal, and return the record of the run.

    The record is saved in the workspace's ``runs/`` folder after every
    step, so that a run that is interrupted still leaves its record.

    ``switches`` say which tools the project leaves on (see
    ``switches.py``). Whoever starts the run has read them already, to
    refuse an agent that is off, and passes them on; left out, they are
    read here.

    ``notes`` says whether an agent that takes notes does so in this run
    (``notetaker.py``); for every other agent it changes nothing.

    ``takes_over`` is the agent that this one may hand its job over to. The
    run then has the tool ``hand_over``, and can end "handed over"; starting
    the other is left to the caller (``handing_over.py``). ``handed_over_by``
    is the run that this one takes the job over from: the agent is given
    what it noted.

    ``model`` is the model that ``provider`` leads to: its name in the
    project, and what it is. The tools that ask for a judgment ask the same
    one, unless the settings name another; left out, the settings decide.

    A run never raises for something that went wrong during the run: the
    record says how it ended (see ``Outcome`` in ``record.py``).
    """

    limits = limits if limits is not None else Limits()

    # The agent may only use the tools it names, and of those only the ones
    # the project's switches leave on. A small registry of its own makes
    # sure of that: any other tool simply does not exist for it.
    if switches is None:
        switches = switches_of(workspace)
    # Its notes are one thing: without one of the tools for them, which the
    # switches can turn off, there are none at all. It is then not told of
    # them either.
    takes_notes = agent.takes_notes and notes
    for tool_for_notes in agent.tools_for_notes:
        if takes_notes and not switches.tool_is_on(tool_for_notes):
            log.debug("no notes are taken: the tool %s is switched off", tool_for_notes)
            takes_notes = False
    own_tools = tools_given_to(agent, registry, switches, notes=takes_notes)
    specs = [ToolSpec(tool.name, tool.description, tool.schema()) for tool in own_tools.all()]
    specs.append(_finish_spec(agent))
    specs.append(_GIVE_UP_SPEC)
    ending_tools = {FINISH, GIVE_UP}
    if takes_over is not None:
        specs.append(_hand_over_spec(takes_over))
        ending_tools.add(HAND_OVER)

    instructions = instructions_for(agent.name, notes=takes_notes)
    run = new_run(agent.name, goal, provider.model, instructions, [spec.name for spec in specs])
    # Which profile was in use and which tools were off, for whoever reads
    # the record later.
    run.switches = switches_in_words(agent, registry, switches)
    if handed_over_by is not None:
        run.handed_over_by = handed_over_by.id
    store = RunStore(workspace.runs_dir)
    # Nobody can be asked during a run: its tools are run as in the -p
    # mode, in which a tool that decides, or reaches outside the project,
    # is not run (see tools/levels.py).
    context = ToolContext(
        workspace=workspace, caller=run.caller, mode="-p", treated_like_p=True, model=model
    )
    # The notes of this run, if it keeps any.
    taker: NoteTaker | None = None

    def after_step(step: StepRecord) -> None:
        if taker is not None:
            for call in step.calls:
                if call.ok:
                    taker.after_a_call(call.name, call.arguments)
            run.files = taker.files
        store.save(run)
        if on_step is not None:
            on_step(step)

    def end(outcome: str, problem: str = "") -> Run:
        # The notes are closed first, so that what is counted and saved
        # below is the last word. Notes that cannot be written do not change
        # how the run ended.
        if taker is not None:
            taker.close(outcome, (run.result or {}).get("alignment", ""))
            run.files = taker.files
        run.outcome = outcome  # type: ignore[assignment]  # one of the Outcome words
        run.problem = problem
        run.ended_at = datetime.now(UTC)
        # What the program counts about the run, however it ended. The
        # counting reads other records of the project. If one of them cannot
        # be read, the run still has to be saved as it ended: it then has no
        # notes, and the debug log says why.
        if agent.notes is not None:
            try:
                run.notes = agent.notes(context, run)
            except SemanticAgentError as error:
                log.debug("run %s has no notes: they could not be counted: %s", run.id, error)
        store.save(run)
        # (The note of a hand-over is the agent's own words: its length was
        # written down where it was given.)
        if problem and outcome != "handed over":
            log.debug(
                "run %s ended after %d step(s): %s (%s)", run.id, len(run.steps), outcome, problem
            )
        else:
            log.debug("run %s ended after %d step(s): %s", run.id, len(run.steps), outcome)
        return run

    store.save(run)
    log.debug(
        "run %s: the agent '%s' with the model %s and %d tool(s); at most %d steps and %g s",
        run.id,
        agent.name,
        provider.model,
        len(specs),
        limits.max_steps,
        limits.max_seconds,
    )
    deadline = monotonic() + limits.max_seconds
    answers: list[ToolAnswer] = []

    try:
        earlier = ""
        if agent.goes_on:
            going_on = named_in_the_task(workspace, agent, goal)
            context = replace(context, goes_on_with=going_on)
            # What an earlier run noted about them comes before the task.
            for alignment in sorted(going_on):
                noted = notes_about(workspace, alignment)
                if noted:
                    earlier += f"\n\nNotes of earlier runs on alignment {alignment}:\n{noted}"
        if takes_notes:
            taker = NoteTaker(
                workspace,
                agent=agent.name,
                run=run.id,
                caller=run.caller,
                goal=goal,
                goes_on_with=context.goes_on_with,
            )
            context = replace(context, notes=taker)
        # The first message: what there is to know about the workspace, then the goal.
        text = briefing(workspace) + earlier + "\n\nYour task:\n" + goal
        if handed_over_by is not None:
            text += (
                f"\n\nThe {handed_over_by.agent} looked at this first, and handed it over to you. "
                f"What it noted:\n{handed_over_by.problem}"
            )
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
                ending_tools=frozenset(ending_tools),
                max_steps=limits.max_steps,
                deadline=deadline,
                on_step=after_step,
                # The record in the file holds the reply before its tools run.
                before_tools=lambda: store.save(run),
            )

            if turn.ended == "error":
                return end("error", turn.problem)
            if turn.ended == "interrupted":
                return end("stopped", "stopped by the user")
            if turn.ended == "refused":
                return end("refused", "the model declined to go on")
            if turn.ended == "cut_off":
                return end("cut off", "a reply was longer than allowed; raise max_tokens")
            if turn.ended == "too_long":
                # A longer reply would not help here: there is too much to read.
                return end(
                    "too long",
                    "the conversation grew longer than the model can read; "
                    "give the agent a smaller task",
                )
            if turn.ended == "step_limit":
                return end("step limit", f"the run used all {limits.max_steps} steps")
            if turn.ended == "time_limit":
                return end("time limit", f"the run took more than {limits.max_seconds:g} seconds")

            if turn.ended == "answered":
                # The model stopped without finish or give_up: remind it.
                log.debug("the model stopped without finish or give_up: it is reminded")
                text, answers = _REMINDER, []
                continue

            # The model called finish or give_up, or hand_over if it has it.
            call = turn.ending_call
            if call is None:  # cannot happen: an "ending" turn always carries the call
                return end("error", "the turn ended without a finish or give_up call")
            if call.name == GIVE_UP:
                problem = _problem_with_giving_up(call)
                if problem is None:
                    return end("gave up", call.arguments["reason"])
                # Not accepted: say why, as the answer to the give_up call.
                log.debug("the agent's give_up call was not accepted: %s", problem)
                text = ""
                answers = [
                    ToolAnswer(
                        call.id, ok=False, text=f"Your give_up call was not accepted: {problem}"
                    )
                ]
                run.steps[-1].calls[-1].ok = False
                run.steps[-1].calls[-1].answer = answers[0].text
                continue

            # A result that is handed in after the time ran out is not taken:
            # the limit holds for it as for every tool.
            if monotonic() > deadline:
                return end("time limit", f"the run took more than {limits.max_seconds:g} seconds")

            if call.name == HAND_OVER and takes_over is not None:
                problem = _problem_with_handing_over(context, run, call)
                if problem is None:
                    note = call.arguments["note"].strip()
                    log.debug(
                        "run %s hands the job over to the %s, with a note of %d characters",
                        run.id,
                        takes_over.name,
                        len(note),
                    )
                    run.handed_over_to = takes_over.name
                    return end("handed over", note)
                refused = f"You cannot hand over: {problem}"
            else:
                problem = _problem_with_result(agent, context, run, call)
                if problem is None:
                    return end("finished")
                refused = f"Your result was not accepted: {problem}"
            # Not accepted: say why, as the answer to the call.
            log.debug("the call of %s was not accepted: %s", call.name, problem)
            text = ""
            answers = [ToolAnswer(call.id, ok=False, text=refused)]
            run.steps[-1].calls[-1].ok = False
            run.steps[-1].calls[-1].answer = answers[0].text

    except SemanticAgentError as error:
        # For example: the workspace's ontology could not be read, or the
        # library for the model is not installed.
        return end("error", str(error))
    except KeyboardInterrupt:
        return end("stopped", "stopped by the user")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def named_in_the_task(workspace: Workspace, agent: Agent, goal: str) -> frozenset[str]:
    """Return the alignments a task names that earlier runs of the same agent made, by their ids.

    The user wrote the task, or said yes to it: an alignment they name there
    may be gone on with. One that somebody else made is not among them: it
    is not the agent's to change.
    """

    found = set()
    store = AlignmentStore(workspace.alignments_dir)
    for alignment_id in re.findall(r"\ba-[0-9a-f]{10}\b", goal):
        try:
            alignment = store.get(alignment_id)
        except AlignmentError as error:
            log.debug("the task names %s, which is not there: %s", alignment_id, error)
            continue
        if alignment.created_by.startswith(f"agent {agent.name}, run "):
            found.add(alignment.id)
        else:
            log.debug(
                "the task names %s, which %s made: it is not gone on with",
                alignment.id,
                alignment.created_by,
            )
    return frozenset(found)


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
        return f"it does not have the right shape ({_problems_in_words(error, 'result')})"

    problem = agent.check(context, run, result)
    if problem is None:
        run.result = result.model_dump()
        if agent.adds_to_result is not None:
            run.result |= agent.adds_to_result(context, result)
    return problem


def _problem_with_handing_over(context: ToolContext, run: Run, call: ToolCall) -> str | None:
    """Say why a run cannot hand its job over, or return None if it can.

    It can until it has kept an alignment: the other agent adds to its own
    only, so one job would end with two.
    """

    try:
        # pydantic checks the arguments against the model the tool declares.
        arguments = HandOverArguments.model_validate(call.arguments)
    except ValidationError as error:
        return f"the arguments are not right ({_problems_in_words(error, 'arguments')})"
    if not arguments.note.strip():
        return "the note is empty; say why you hand over, and what you saw that helps"
    store = AlignmentStore(context.workspace.alignments_dir)
    for alignment in store.all(skip_unreadable=True):
        if alignment.created_by == run.caller:
            return (
                f"you have kept alignment {alignment.id} already. Finish with it, and say in your "
                "summary what you did not look at"
            )
    return None


def _problems_in_words(error: ValidationError, whole: str) -> str:
    """Write what pydantic found wrong; ``whole`` names what was checked, where it is all of it."""

    return "; ".join(
        f"{'.'.join(str(part) for part in problem['loc']) or whole}: {problem['msg']}"
        for problem in error.errors()
    )


def _problem_with_giving_up(call: ToolCall) -> str | None:
    """Check the arguments of a give_up call. Return what is wrong with them, or None.

    The tool declares one argument, the reason. A run must not end on a call
    that leaves it out: the record would not say why the agent gave up.
    """

    try:
        # pydantic checks the arguments against the model the tool declares.
        GiveUpArguments.model_validate(call.arguments)
    except ValidationError as error:
        return f"its arguments are not right ({_problems_in_words(error, 'arguments')})"
    return None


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


def _hand_over_spec(other: Agent) -> ToolSpec:
    """Describe the ``hand_over`` tool of an agent that can pass its job on to ``other``."""

    return ToolSpec(
        name=HAND_OVER,
        description=(
            f"Pass the whole job on to the {other.name}, and end. It is made for ontologies that "
            "are too large for you: it works a part at a time and keeps the pairs as it goes, "
            "where you keep yours in one call at the end. Hand over if you see that the "
            "ontologies are too large for what you can read, or that there would be more pairs "
            "than you can write in one call; or if the user asks for it. Decide early: what you "
            "have matched is not passed on, and once you have kept an alignment you can no longer "
            "hand over. If you can do the job yourself, do it. Call this on its own."
        ),
        schema=HandOverArguments.model_json_schema(),
    )


def _ended(turn: Turn) -> Turn:
    """Write into the debug log how a turn ended, and hand the turn on."""

    log.debug("the turn ended: %s", _HOW_A_TURN_ENDS[turn.ended])
    return turn


def _report(step: StepRecord, on_step: Callable[[StepRecord], None] | None) -> bool:
    """Tell whoever is listening that a step is complete.

    Returns:
        False if a person pressed Ctrl-C while the listener was at work
        (it may be printing a long reply), True otherwise.
    """

    if on_step is None:
        return True
    try:
        on_step(step)
    except KeyboardInterrupt:
        return False
    return True


def _shown(step: StepRecord, on_step: Callable[[StepRecord], None] | None, turn: Turn) -> Turn:
    """Report the last step of a turn, and hand back the turn as it ended.

    That is ``turn``, unless a person pressed Ctrl-C while the step was
    shown: then the turn ended "interrupted". What the model is owed is the
    same either way.
    """

    if _report(step, on_step):
        return turn
    return replace(turn, ended="interrupted")
