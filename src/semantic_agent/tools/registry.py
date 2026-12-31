"""Tools: the things an agent can do, each defined once.

An agent does not call the program's functions directly. It is given
*tools*. A tool is one function together with everything a language model
needs to use it:

* a name, such as ``search_entities``;
* a description in plain words, which the model reads to decide when to use it;
* its arguments, as a pydantic model, so that they are checked before the
  function runs and can be shown to the model as a JSON Schema;
* its effect: does it only look, write working material, propose a change,
  decide something, or reach outside the project?
* the terminal command that does the same, for a person.

A tool that is defined once can be used in five ways:

* by an agent, which is shown the name, description and argument schema;
* by a chat program such as Claude Code, through MCP (``mcp_server.py``);
* from the command line: ``semantic-agent tool run NAME --args '{...}'``;
* by the terminal command that does the same, such as ``semantic-agent
  check`` for ``check_project`` (``run_tool`` in ``cli_common.py``);
* from Python: ``registry.run(context, "search_entities", {...})``.

A tool is run for one of two readers, and the registry has a method for each:

* ``run``, for a model. The result is made ready for it: full paths are
  shortened, and a result that is too long is cut.
* ``run_for_a_person``, for someone at the terminal. The result is as the
  tool gave it: full paths, however long.

Most of what a tool says is the same for both. Where it is not, the tool
writes the words twice and ``ToolContext.words`` picks the ones for the
reader: advice after an error names a command to a person and a tool to a
model. An error raised deeper in the program, which knows nothing of the
reader, carries its message twice (``for_a_model`` in ``errors.py``).

An argument can be **for a person only** (``for_a_person_only``): which
model answers a question and how hard it thinks, say, where that costs the
user's money. A model is never shown such an argument, and is refused if
it sends one all the same. The person's terminal command sets it like any
other, so the command and the tool stay one piece of code.

An argument can also **take its value from another tool**
(``from_the_tool``): the number of a part, say, which only ``find_parts``
gives. An agent that does not have that other tool is not shown the
argument, and is refused if it sends it (``Tool.beside``).

**The assistant's judgement, in auto mode.** A tool that decides, or
reaches outside the project, is run for a model only at the user's yes
(the level "ask"). In auto mode, which only the user can switch on, most of
these tools have the level "judge" (``levels.py``): the assistant runs them
at its own judgement. It gives that judgement with the call, as two
arguments that are the registry's and not the tool's: ``judgement``, "safe"
or "ask", and ``judgement_reason``, one sentence. The registry shows them to
the model (``Tool.schema``), takes them out of the call, and acts on them:
with "safe" the tool runs, and its handler is told the reason
(``ToolContext.judgement``) so that it is written down with what was
decided; with "ask" the user is asked as in manual mode; without them the
call is refused. A tool can name calls that are put to the user whatever
the judgement says (``Tool.asked_all_the_same``), and so is anything the
user was asked about before in the chat and did not say yes to
(``ToolContext.not_agreed_to``).

This file defines the pieces:

* ``Tool``          one tool
* ``Question``      what the user is asked before a tool of the level "ask" is run
* ``Judgement``     what the assistant says of a call it may run by itself, in auto mode
* ``ToolContext``   what every tool is handed: the workspace, and who is calling
* ``ToolResult``    what running a tool gives back: text, and whether it worked
* ``ToolRegistry``  the collection of tools; finds and runs them

The tools themselves are in the other files of this folder, one file per
group. ``tools/__init__.py`` puts them all into one registry.
"""

from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent.debug import DETAIL, in_one_line, traceback_of
from semantic_agent.errors import SemanticAgentError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from datetime import datetime

    from semantic_agent.agents.notetaker import NoteTaker
    from semantic_agent.settings import ModelConfig
    from semantic_agent.tools.levels import Mode
    from semantic_agent.workspace import Workspace

# What a tool does to the workspace:
#   "read"     it only looks. (Taking a block keeps a record of what was
#              seen, but adds nothing of the caller's own.)
#   "write"    it writes working material: a block that holds something the
#              caller learned. That is short-term memory; it reaches
#              long-term memory only if a person verifies it.
#   "propose"  it writes a proposal, which changes nothing until a person
#              accepts it.
#   "decide"   it changes an ontology, or what the long-term memory holds as
#              verified: accepting or rejecting a proposal, verifying a block.
#   "outside"  it reaches outside the workspace into what is the user's, or
#              costs something: a server is started or stopped, a file
#              elsewhere on the disk is read or written, a file of the
#              user's in the project folder is changed, another agent is run.
# The effect says whether an assistant may call the tool by itself: see
# ``levels.py``. A tool of the last two effects is run for a model only
# after the user's yes in a chat, and never where nobody can be asked (the
# -p mode, a specialist's run, the MCP server). In a chat that its user
# switched to auto mode, most of them are run at the assistant's own
# judgement, which it gives with the call.
Effect = Literal["read", "write", "propose", "decide", "outside"]


# The most characters of a result that a model is given. A longer result is
# cut there, with a line that says so (see ``_within_the_limit``). One query
# can give hundreds of thousands of characters, which no model can take in,
# and which it would be sent again with every later step. 40,000 characters
# are about 10,000 tokens.
MOST_CHARACTERS = 40_000

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


class ToolError(SemanticAgentError):
    """A tool could not do what was asked.

    The message is written for whoever called the tool, a person or a
    language model, and tells them what to do differently.
    """


class Arguments(BaseModel):
    """Base class for the arguments of a tool.

    An argument the tool does not know is an error. So when a model
    misspells an argument's name it is told, instead of being ignored.
    """

    model_config = ConfigDict(extra="forbid")


# The word under which an argument's schema says that only a person sets it.
FOR_A_PERSON_ONLY = "for_a_person_only"


def for_a_person_only(**about: Any) -> Any:
    """Declare an argument of a tool that only a person may set.

    It is written where ``Field`` would be, with the same words::

        model: str | None = for_a_person_only(default=None, description="...")

    A model is not shown the argument (``Tool.schema``) and is refused if it
    sends it (``ToolRegistry``). The argument must have a default, since a
    model calls the tool without it: a registry does not take a tool that
    has one without (``ToolRegistry.add``).
    """

    return Field(json_schema_extra={FOR_A_PERSON_ONLY: True}, **about)


# The word under which an argument names the tool that its value comes from.
FROM_THE_TOOL = "from_the_tool"


def from_the_tool(tool: str, **about: Any) -> Any:
    """Declare an argument whose value another tool gives, such as the number of a part.

    It is written where ``Field`` would be, with that tool's name first::

        source_part: int | None = from_the_tool("find_parts", default=None, description="...")

    An agent without that tool has no way to know a good value, so it is not
    shown the argument (``Tool.beside``). Like an argument for a person
    only, it must have a default.
    """

    return Field(json_schema_extra={FROM_THE_TOOL: tool}, **about)


# The two arguments by which the assistant gives its judgement of a call
# in auto mode, and the two words the first can be. They belong to the
# registry: no tool may have an argument of either name.
JUDGEMENT = "judgement"
JUDGEMENT_REASON = "judgement_reason"
SAFE = "safe"
ASK = "ask"

# What a model is shown about the two, added to the schema of a tool that
# it runs at its own judgement.
_JUDGEMENT_IN_A_SCHEMA: dict[str, dict[str, Any]] = {
    JUDGEMENT: {
        "type": "string",
        "enum": [SAFE, ASK],
        "description": (
            "Your judgement of this call, as the chat is in auto mode. 'safe': it is run "
            "now, without asking the user. 'ask': it is put to the user, who says yes or no."
        ),
    },
    JUDGEMENT_REASON: {
        "type": "string",
        "description": (
            "One sentence. For 'safe': why this is safe to run now, by what the user asked "
            "for. For 'ask': what makes you unsure. The user reads it, and it is kept."
        ),
    },
}


@dataclass(frozen=True)
class Judgement:
    """What the assistant says of a call that it may run by itself, in auto mode."""

    safe: bool  # True: run it now. False: put it to the user.
    reason: str  # its reason, in a sentence


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class ToolContext:
    """What every tool is handed when it runs."""

    workspace: Workspace  # the workspace the tool works in

    # Who is calling: "command line", or an agent and its run. It is
    # written into the records the tool creates (blocks, proposals).
    caller: str = "command line"

    # The name of the user, written into what they decide: accepting a
    # proposal, say. Empty if no name is set; "User" is then written.
    person: str = ""

    # The mode the assistant works in, if it works in one: "manual", "auto"
    # or "-p" (see tools/levels.py). It decides whether a model may call a
    # tool by itself. None: no level is applied, and every tool runs.
    mode: Mode | None = None

    # Auto memory, a switch of the user's in a chat: True if the assistant
    # is to ask by itself to verify a block that is worth it.
    auto_memory: bool = False

    # True where the mode is "-p" without being the -p mode itself: a
    # specialist's run, and the MCP server. Nobody can be asked there
    # either, and a refusal says so without naming a mode.
    treated_like_p: bool = False

    # How the user is asked before a tool of the level "ask" is run for a
    # model: a function that shows the question and returns what the user
    # typed. A chat gives one. None: nobody can be asked here.
    ask: Callable[[Question], str] | None = None

    # How a line is shown while the tool is still at work: a function that
    # is given the line. A command at the terminal gives one that prints, a
    # chat one that writes to the chat. None: nobody is watching, and the
    # lines are dropped. (See ``show_line``.)
    show: Callable[[str], None] | None = None

    # True where another program drives: a chat program that uses the tools
    # through MCP. A tool does not spend the user's money for it (asking a
    # model of theirs), and says so.
    through_mcp: bool = False

    # In a run or a chat: the model it uses, its name and what it is, with the
    # effort it was given. A judgment is asked of the same model, unless the
    # settings name one for judgments. None: nobody's run calls, as when a
    # person types a command, and the settings say which model is asked.
    model: tuple[str, ModelConfig] | None = None

    # In a chat: when the user's message that is being answered arrived.
    # A limit that holds "for one message" counts from then (the questions
    # of judge_pairs). None in a run, where such a limit holds for the
    # whole run.
    since: datetime | None = None

    # Who reads what the tool gives: a person at the terminal (True), or a
    # language model (False). The registry sets it when it runs the tool
    # (``run_for_a_person`` and ``run``); whoever makes a context leaves it.
    read_by_a_person: bool = False

    # In a chat: a function that says whether the user was asked about
    # something before in this chat and did not say yes. It is given what a
    # question is about (``Question.each_subject``): a proposal, a block, a
    # file, an endpoint, an agent, by its id or name. In auto mode such a thing is
    # put to the user again, whatever the assistant judges. None: nothing
    # of the kind is remembered here.
    not_agreed_to: Callable[[str], bool] | None = None

    # The notes of the run that calls, if it keeps any: only a run of the
    # large matcher does (``agents/notetaker.py``). None for everybody else,
    # and the tool ``add_note`` then refuses.
    notes: NoteTaker | None = None

    # In a run: the alignments of earlier runs that it may add to and remove
    # from as if it had made them itself, by their ids. They are those that
    # the user named in its task.
    goes_on_with: frozenset[str] = frozenset()

    # In auto mode, while a tool runs at the assistant's own judgement: the
    # reason the assistant gave. The registry sets it for that one call.
    # Empty everywhere else: when the user said yes, and when a person runs
    # the tool themselves.
    judgement: str = ""

    def who_decides(self) -> str:
        """Return under whose name a decision of this call is written down.

        That is the user, who typed the command or said yes to the
        assistant's question. Only where the assistant runs the tool at its
        own judgement (auto mode) is it the assistant, as it is named in
        the record of its chat.
        """

        # Imported here, not at the top: the settings know nothing of tools.
        from semantic_agent.settings import NO_NAME_SET

        if self.judgement:
            return self.caller
        return self.person or NO_NAME_SET

    def who_asked(self) -> tuple[str, str]:
        """Return who asked for a decision and in which mode, to be written down with it.

        That is the assistant and its mode when an assistant called the
        tool, and two empty texts when the user ran a command themselves:
        ``proposal accept``, say, or ``tool run`` with the tool's name.
        """

        if self.read_by_a_person or self.mode is None:
            return "", ""
        return self.caller, self.mode

    def show_line(self, line: str) -> None:
        """Show a line now, while the tool is still at work, if somebody is watching.

        For a tool that takes a while and does it step by step: starting
        an endpoint and loading it, or running a specialist. The person
        sees each step as it happens and does not wait in front of nothing.

        This is for the person only. A model reads what the tool returns
        when it is done, so whatever it needs to know must be in that text
        as well.
        """

        if self.show is not None:
            self.show(line)

    def words(self, *, for_a_person: str, for_a_model: str) -> str:
        """Return the words meant for whoever reads what the tool gives.

        For the few places where a person and a model need different words:
        a person is told a command to type, a model a tool to call.

        Example::

            advice = context.words(
                for_a_person="try 'inspect library'",
                for_a_model="Use search_entities to find the right name",
            )
        """

        return for_a_person if self.read_by_a_person else for_a_model


@dataclass(frozen=True)
class Question:
    """What the user is asked before a tool of the level "ask" is run for a model.

    The tool says what it would do (``Tool.question``); whoever can reach
    the user puts the question (``ToolContext.ask``); the registry acts on
    the answer (``_the_users_answer``).
    """

    shown: str  # what the user is shown first, such as the proposal
    line: str  # the question, without the choices: "The assistant asks to accept p-1."
    # What holds if the user does not say yes: "p-1 was not accepted, and is still open."
    not_done: str
    undecided: str  # what holds if the user does not decide: "p-1 is still open."
    # What the question is about, by its id or its name: p-1, a block, a
    # file, an endpoint, an agent. It names the call in a line of its own
    # where the tool is run at the assistant's judgement (auto mode).
    subject: str = ""
    # The arguments the tool is run with after a yes, where they must be more
    # exact than those it was asked with. A model may name a block alone,
    # which means its latest version; the user is shown one version, and it
    # is that one their yes holds for, also if the block has a newer one by
    # the time they answer. ``None``: the arguments as they were asked.
    said_yes_to: Any = None
    # Where one question is about several things, such as two endpoints:
    # each of them by its name. ``subject`` then names them all in one text,
    # "a, b". The user's answer holds for each of them alone, so a no to
    # "a, b" is a no to "a" as well. Empty: the question is about
    # ``subject`` and nothing else.
    subjects: tuple[str, ...] = ()

    def each_subject(self) -> tuple[str, ...]:
        """Return what the question is about, thing by thing; nothing if it names none."""

        if self.subjects:
            return self.subjects
        return (self.subject,) if self.subject else ()


@dataclass(frozen=True)
class Tool:
    """One tool."""

    name: str  # e.g. "search_entities"; letters, digits and "_" only
    group: str  # the theme it belongs to, e.g. "ontology"
    effect: Effect
    description: str  # read by the model, so written for the model

    # The arguments, as a pydantic model class (a subclass of ``Arguments``).
    parameters: type[BaseModel]

    # The function that does the work. It receives the context and the
    # checked arguments (an object of the ``parameters`` class), and returns
    # the text to show. If it cannot do what was asked, it raises an error
    # that derives from SemanticAgentError.
    #
    # A tool that looks whether something is in order, such as
    # ``check_project``, may return two things in place of one: the text,
    # and the problem. The problem is ``None`` when all is in order, and
    # otherwise one sentence that says what is not. Either way the tool has
    # done what was asked.
    # (The second argument is typed `Any` because each tool has its own class.)
    handler: Callable[[ToolContext, Any], str | tuple[str, str | None]]

    # The terminal command that does the same, as it is typed after
    # "semantic-agent": "block show". Where one command stands for several
    # tools, the option that chooses this one follows: "block get --about".
    # Left empty if no command does what this tool does.
    command: str = ""

    # For a tool that the user is asked about (the level "ask"): a function
    # that says what the tool would do with these arguments, as a question
    # for the user. None for a tool that is never asked about.
    question: Callable[[ToolContext, Any], Question] | None = None

    # True for a tool whose answer is given to a model whole, however long
    # it is. Every other answer is cut after ``MOST_CHARACTERS``. Only the
    # tools that read a file say so: they have a limit of their own, and
    # half a file is of no use.
    whole: bool = False

    # What a model can do in the tool's place where it is not run because
    # nobody can be asked (the -p mode): a sentence, added to the refusal.
    # Empty for most tools, whose refusal names the command a person types;
    # for a tool without a command it is the only next step there is.
    instead: str = ""

    # For a tool that the assistant runs at its own judgement in auto mode
    # (the level "judge"): a function that names the calls which are put to
    # the user all the same, whatever the judgement says. It returns why,
    # as the end of a sentence ("the proposal was not made in this chat"),
    # or None if the call may be run by judgement. None: every call may.
    # This is a rule the program holds, not one the assistant is trusted with.
    asked_all_the_same: Callable[[ToolContext, Any], str | None] | None = None

    # The arguments whose text is somebody's own words, such as a note: the
    # less detailed debug log gives their length and not what they say.
    not_in_the_log: tuple[str, ...] = ()

    # The arguments that whoever is given this tool is not shown: since they
    # do not have the tool that the value comes from (``beside``), or since
    # they are not theirs to set (``without``).
    left_out: tuple[str, ...] = ()

    def without(self, arguments: Iterable[str]) -> Tool:
        """Return this tool as it is given to an agent that may not set these arguments."""

        more = tuple(name for name in arguments if name not in self.left_out)
        return replace(self, left_out=(*self.left_out, *more)) if more else self

    def beside(self, others: Iterable[str]) -> Tool:
        """Return this tool as it is given together with the tools named ``others``.

        An argument whose value comes from a tool that is not among them is
        left out (see ``from_the_tool``).
        """

        names = set(others)
        left_out = []
        for name, field in self.parameters.model_fields.items():
            extra = field.json_schema_extra
            if isinstance(extra, dict) and extra.get(FROM_THE_TOOL, None) not in {None, *names}:
                left_out.append(name)
        return self.without(left_out)

    def schema(self, *, for_a_person: bool = False, with_judgement: bool = False) -> dict[str, Any]:
        """Return the JSON Schema of the arguments.

        This is what a language model is given so that it knows which
        arguments the tool takes. The arguments that only a person sets
        are left out of it, and so are those of ``left_out``; with
        ``for_a_person`` they are in it.

        ``with_judgement`` adds the two arguments by which the assistant
        gives its judgement of a call, both required: for a tool that it
        runs at its own judgement, in a chat that is in auto mode.
        """

        schema = self.parameters.model_json_schema()
        if not for_a_person and "properties" in schema:
            hidden = (*self.only_for_a_person(), *self.left_out)
            schema["properties"] = {
                name: about for name, about in schema["properties"].items() if name not in hidden
            }
        # Which tool a value comes from is for this program: the argument's
        # description says it in words.
        for about in schema.get("properties", {}).values():
            about.pop(FROM_THE_TOOL, None)
        if with_judgement:
            # (A copy, so that nobody who changes a schema changes ours.)
            schema.setdefault("properties", {}).update(deepcopy(_JUDGEMENT_IN_A_SCHEMA))
            schema["required"] = [*schema.get("required", []), JUDGEMENT, JUDGEMENT_REASON]
        return schema

    def only_for_a_person(self) -> tuple[str, ...]:
        """Return the names of the arguments that only a person may set; often none."""

        names = []
        for name, field in self.parameters.model_fields.items():
            extra = field.json_schema_extra
            if isinstance(extra, dict) and extra.get(FOR_A_PERSON_ONLY):
                names.append(name)
        return tuple(names)


@dataclass(frozen=True)
class ToolResult:
    """What running a tool gives back."""

    ok: bool  # False if the tool could not do what was asked
    text: str  # the result, or, if `ok` is False, what went wrong

    # What the tool found not to be in order, in one sentence: "2 problems
    # found". Empty if it found nothing wrong, or does not look for that.
    # The tool has worked, so `ok` is True. A model reads the sentence as
    # the last line of `text`; a terminal command gets it apart from the
    # text, prints it as an error, and ends with status 1.
    problem: str = ""


class ToolRegistry:
    """A collection of tools, looked up by name."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}  # name -> tool, in the order they were added
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        """Add a tool.

        Raises:
            ValueError: if a tool of that name is already there, if an
                argument that only a person sets has no default, or if an
                argument has one of the two names that carry the assistant's
                judgement. All are mistakes in the program, not something a
                user can cause.
        """

        if tool.name in self._tools:
            msg = f"there are two tools called '{tool.name}'"
            raise ValueError(msg)
        for name in (JUDGEMENT, JUDGEMENT_REASON):
            if name in tool.parameters.model_fields:
                msg = (
                    f"'{tool.name}' has an argument called '{name}', which is the name under "
                    "which the assistant gives its judgement in auto mode"
                )
                raise ValueError(msg)
        # A model is not shown an argument for a person only, so it cannot
        # give one: the tool must be able to run without it.
        for name in tool.only_for_a_person():
            if tool.parameters.model_fields[name].is_required():
                msg = (
                    f"the argument '{name}' of '{tool.name}' is for a person only and has no "
                    "default: a model could not call the tool"
                )
                raise ValueError(msg)
        self._tools[tool.name] = tool

    def find(self, name: str) -> Tool | None:
        """Return the tool with this name, or ``None`` if there is none."""

        return self._tools.get(name)

    def all(self) -> list[Tool]:
        """Return every tool, in the order they were added."""

        return list(self._tools.values())

    def run(self, context: ToolContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run the tool called ``name`` with the given arguments, for a model.

        Nothing the caller can get wrong raises an error here: an unknown
        tool, bad arguments, and a tool that could not do its work all come
        back as a result with ``ok`` set to False and an explanation. That
        is what an agent needs, because the explanation is shown to the
        model, which can then try again.

        The result is made ready for a model (see ``_for_a_model``): full
        paths are shortened, a problem the tool found is the last line of
        the text, and a text that is too long is cut. Every way a model
        uses a tool (an agent, a chat, the MCP server) goes through here,
        and so does ``tool run``, which shows a person what a model gets.
        """

        return self._run(context, name, arguments, for_a_model=True)

    def run_for_a_person(
        self, context: ToolContext, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        """Run the tool called ``name`` for a person at the terminal.

        The same as ``run``, except that the result is as the tool gave it:
        with full paths, whole however long it is, and with a problem the
        tool found kept apart from the text. A terminal command that has a
        tool goes through here (``run_tool`` in ``cli_common.py``).
        """

        return self._run(context, name, arguments, for_a_model=False)

    def _run(
        self, context: ToolContext, name: str, arguments: dict[str, Any], *, for_a_model: bool
    ) -> ToolResult:
        """Do what ``run`` and ``run_for_a_person`` describe.

        The work itself is done by ``_carry_out``; this method writes the
        call into the debug log around it.
        """

        started = monotonic()
        # Tell the tool who will read what it gives (see ``ToolContext.words``).
        # (`replace` makes a copy of the context with that one field changed.)
        context = replace(context, read_by_a_person=not for_a_model)
        # Where an error of the tool came from is written at the less
        # detailed level for a person, whose command it ends, and at the
        # detailed level for a model, which often has to try twice.
        result = self._carry_out(
            context, name, arguments, origin_level=DETAIL if for_a_model else logging.DEBUG
        )
        if for_a_model:
            tool = self.find(name)
            result = _for_a_model(result, context, whole=tool is not None and tool.whole)
        seconds = monotonic() - started

        # The less detailed level: the tool, its arguments on one line, and
        # how it went. (Asking first keeps the texts from being made when
        # the debug mode is off.)
        if log.isEnabledFor(logging.DEBUG):
            tool = self.find(name)
            kept_out = tool.not_in_the_log if tool is not None else ()
            shown = _for_the_log(arguments, kept_out)
            given = in_one_line(json.dumps(shown, ensure_ascii=False), 200)
            if result.ok:
                went = f"answered {len(result.text.splitlines())} line(s)"
            else:
                went = f"could not: {in_one_line(result.text, 200)}"
            log.debug("%s %s: %s (%.2f s)", name, given, went, seconds)
        # The detailed level: the answer in full.
        log.log(DETAIL, "%s answered:\n%s", name, result.text)
        return result

    def _carry_out(
        self, context: ToolContext, name: str, arguments: dict[str, Any], *, origin_level: int
    ) -> ToolResult:
        """Find the tool, check the arguments, call it, and return what it gave, as it is.

        ``origin_level`` is the level of the debug log at which the place an
        error came from is written down.
        """

        tool = self.find(name)
        if tool is None:
            known = ", ".join(sorted(self._tools))
            return ToolResult(ok=False, text=f"there is no tool called '{name}'. Tools: {known}")

        # In a mode, a model may not call every tool by itself. A person is
        # never held back by a level: the terminal commands are theirs.
        judgement: Judgement | None = None
        if context.mode is not None and not context.read_by_a_person:
            refusal = _refusal_in_the_mode(tool, context)
            if refusal is not None:
                return ToolResult(ok=False, text=refusal)
            # In auto mode the assistant gives its judgement with the call.
            # It is taken out here: the tool knows nothing of those two
            # arguments, and would refuse them as unknown.
            judgement, arguments, refusal = _the_judgement(tool, context, arguments)
            if refusal is not None:
                return ToolResult(ok=False, text=refusal)

        # An argument that only a person sets is not a model's to send (see
        # ``for_a_person_only``). The refusal names the rule; it is written
        # into the debug log with every call that could not be carried out.
        if not context.read_by_a_person:
            for held_back in tool.only_for_a_person():
                if held_back in arguments:
                    return ToolResult(
                        ok=False,
                        text=(
                            f"'{held_back}' of '{name}' is an argument for a person only: "
                            "a model does not set it. Leave it out."
                        ),
                    )
            # Nor is one that was left out for this agent (``Tool.left_out``).
            for held_back in tool.left_out:
                if held_back in arguments:
                    return ToolResult(
                        ok=False,
                        text=(
                            f"'{held_back}' of '{name}' is not one of your arguments. Leave it out."
                        ),
                    )

        # Check the arguments against the tool's pydantic model. `strict=True`
        # means that a value must have the type the schema names. Without it
        # pydantic bends what it is given into that type: it would take
        # `true` for the number 1, and the word "yes" for true.
        try:
            checked = tool.parameters.model_validate(arguments, strict=True)
        except ValidationError as error:
            problems = _describe_problems(error)
            return ToolResult(
                ok=False, text=f"the arguments of '{name}' are not right:\n{problems}"
            )

        # A model may call a tool of the level "ask" only with the user's
        # yes. Whatever else the user answers, the tool is not run, and the
        # model is told what the user said. A tool of the level "judge"
        # (auto mode) is run at the assistant's judgement, or put to the
        # user if that is what the judgement says.
        if context.mode is not None and not context.read_by_a_person:
            if judgement is not None:
                not_run, checked, context = _by_judgement(tool, context, checked, judgement)
            else:
                not_run, checked = _the_users_answer(tool, context, checked)
            if not_run is not None:
                return ToolResult(ok=False, text=not_run)

        try:
            returned = tool.handler(context, checked)
        except SemanticAgentError as error:
            # An error meant for the user: hand its message back.
            # Any other error is a bug and is not caught.
            # (In debug mode: where in the code the error came from.
            # Whoever reads the result has only the error's words.)
            if log.isEnabledFor(origin_level):
                log.log(origin_level, "%s raised:\n%s", name, traceback_of(error).rstrip())
            # An error whose advice names a command has the same message in
            # words for a model (see errors.py): a model is given those.
            if error.for_a_model and not context.read_by_a_person:
                return ToolResult(ok=False, text=error.for_a_model)
            return ToolResult(ok=False, text=str(error))

        # A tool that looks whether something is in order returns two
        # things: the text, and the problem if there is one (see ``Tool``).
        if isinstance(returned, tuple):
            text, problem = returned
            return ToolResult(ok=True, text=text, problem=problem or "")
        return ToolResult(ok=True, text=returned)


def _for_the_log(arguments: dict[str, Any], kept_out: Iterable[str] = ()) -> dict[str, Any]:
    """Return the arguments of a call as the less detailed log shows them.

    As they are, but for those that hold somebody's own words: the reason of
    a judgement (auto mode), and the arguments that the tool names in
    ``kept_out`` (``Tool.not_in_the_log``). The log gets their length; the
    record of the chat or the run keeps them whole. The same care is taken
    where a model sent something of a wrong shape.
    """

    shown = dict(arguments)
    for name in (JUDGEMENT_REASON, *kept_out):
        if name in shown:
            words = shown[name]
            # (A model may send something else than a text: that is refused,
            # and its words stay out of the log all the same.)
            shown[name] = f"({len(words)} characters)" if isinstance(words, str) else "(not a text)"
    if JUDGEMENT in shown and shown[JUDGEMENT] not in (SAFE, ASK):
        # The sentence put where the one word belongs, for example.
        shown[JUDGEMENT] = f"(neither {SAFE} nor {ASK})"
    return shown


def _refusal_in_the_mode(tool: Tool, context: ToolContext) -> str | None:
    """Return why a model may not call ``tool`` in the context's mode, or None if it may.

    The level "never" holds a tool back. A tool has it in two cases:

    * it decides, or reaches outside the project, and the mode is -p,
      where nobody is there to ask. A tool that the project's settings
      make "ask" is held back there in the same way;
    * the project's settings say "never" for it (the table ``[levels]``):
      then it is not run for a model in any mode.

    The level "ask" is applied later, when the arguments are known (see
    ``_the_users_answer``).
    """

    # Imported here, not at the top: `levels.py` reads this file for the
    # words "Effect" and "Tool".
    from semantic_agent.tools.levels import level_of

    assert context.mode is not None
    if level_of(tool, context.mode, context.workspace.config.levels) != "never":
        return None
    if context.mode != "-p":
        # In a chat, with the user there, only the project's settings make
        # a tool "never".
        refusal = f"{tool.name} is not run in this project: its settings say never."
        if tool.command:
            refusal += f" The user can do it with 'semantic-agent {tool.command}'"
        return refusal
    if context.treated_like_p:
        refusal = f"{tool.name} is not run here: user is not in the loop to authorize."
        if tool.command:
            refusal += f" User can do it with 'semantic-agent {tool.command}'"
    else:
        refusal = f"{tool.name} is not run in {context.mode} mode: nobody is there to ask."
        if tool.command:
            refusal += f" A person can do it with 'semantic-agent {tool.command}'"
    if tool.instead:
        # What the model can do in its place (see ``Tool.instead``).
        refusal += f" {tool.instead}"
    return refusal


# What counts as the user's yes and no, in lower case.
_YES = ("y", "yes")
_NO = ("n", "no")


def _the_users_answer(tool: Tool, context: ToolContext, arguments: Any) -> tuple[str | None, Any]:
    """Ask the user about a tool of the level "ask".

    Returns two things. The first is ``None`` if the tool is to be run: the
    user said yes, or the tool needs no yes. Otherwise it is what the model
    is told: that the user said no, did not decide, or wrote something
    else, with their words. The second is the arguments to run the tool
    with: those it was asked with, or, after a yes, what the user was
    shown and said yes to (``Question.said_yes_to``).

    A yes holds for this one call. The next call of the same tool is asked
    about again.
    """

    # Imported here, not at the top: `levels.py` reads this file for the
    # words "Effect" and "Tool".
    from semantic_agent.tools.levels import level_of

    assert context.mode is not None
    if level_of(tool, context.mode, context.workspace.config.levels) != "ask":
        return None, arguments
    return _ask_the_user(tool, context, arguments)


def _ask_the_user(
    tool: Tool,
    context: ToolContext,
    arguments: Any,
    *,
    added: str = "",
    question: Question | None = None,
) -> tuple[str | None, Any]:
    """Put a call of ``tool`` to the user, and return what ``_the_users_answer`` describes.

    ``added`` is shown under what the tool shows: in auto mode, why the
    user is asked about this call, and the assistant's reason. ``question``
    is the tool's question, for a caller that has asked the tool for it
    already; without it, the tool is asked here.
    """

    if context.ask is None:
        nobody = f"{tool.name} needs the user's yes, and the user cannot be asked here."
        if tool.command:
            nobody += f" The user can do it with 'semantic-agent {tool.command}'"
        return nobody, arguments

    if question is None:
        made = _the_question(tool, context, arguments)
        if isinstance(made, str):
            return made, arguments
        question = made
    if added:
        question = replace(question, shown=f"{question.shown}\n\n{added}".strip())

    typed = context.ask(question).strip()
    answer = typed.lower()  # "Yes" and "yes" are the same answer
    log.debug("asked the user about %s; the answer was '%s'", tool.name, typed)
    if answer in _YES:
        if question.said_yes_to is not None and question.said_yes_to != arguments:
            # The yes is for what was shown, which is more exact than what
            # was asked: one version of a block, where the block was named.
            log.debug(
                "the user's yes to %s holds for what was shown: %s", tool.name, question.subject
            )
            return None, question.said_yes_to
        return None, arguments
    if answer in _NO:
        return f"The user said no: {question.not_done}", arguments
    if not typed:
        return f"The user did not decide: {question.undecided}", arguments
    not_done = _as_a_sentence(question.not_done)
    return f'The user did not say yes, and wrote: "{typed}". {not_done}', arguments


def _the_question(tool: Tool, context: ToolContext, arguments: Any) -> Question | str:
    """Return what ``tool`` would do with these arguments, as a question for the user.

    If that cannot be said, it cannot be done either (the proposal that is
    named is not there, for example): then the words for the model are
    returned, in place of a question.
    """

    if tool.question is None:
        # A tool that is built free, and asks because the project's
        # settings say so: it has no question of its own.
        return _the_general_question(tool, arguments)
    try:
        return tool.question(context, arguments)
    except SemanticAgentError as error:
        return error.for_a_model or str(error)


def _the_judgement(
    tool: Tool, context: ToolContext, arguments: dict[str, Any]
) -> tuple[Judgement | None, dict[str, Any], str | None]:
    """Take the assistant's judgement out of a call.

    Returns three things: the judgement, or ``None`` if this call is not
    run by judgement; the arguments that are the tool's own; and, if the
    call is to be refused, why.

    A tool of the level "judge" (auto mode) must come with a judgement. A
    tool of the level "ask" may come with one all the same, from a model
    that gave it a moment ago in auto mode: it decides nothing there, as
    the user is asked, and is dropped.
    """

    # Imported here, not at the top: `levels.py` reads this file for the
    # words "Effect" and "Tool".
    from semantic_agent.tools.levels import level_of

    assert context.mode is not None
    level = level_of(tool, context.mode, context.workspace.config.levels)
    if level not in ("judge", "ask"):
        return None, arguments, None
    own = {name: value for name, value in arguments.items() if name not in _JUDGEMENT_IN_A_SCHEMA}
    if level == "ask":
        if len(own) < len(arguments):
            log.log(DETAIL, "%s: a judgement came with the call and is left out", tool.name)
        return None, own, None

    word = arguments.get(JUDGEMENT)
    reason = arguments.get(JUDGEMENT_REASON)
    if word not in (SAFE, ASK) or not isinstance(reason, str) or not reason.strip():
        log.debug("%s was not run: called in auto mode without a judgement", tool.name)
        refusal = (
            f"{tool.name} is run at your own judgement, as the chat is in auto mode: give "
            f"'{JUDGEMENT}', \"{SAFE}\" or \"{ASK}\", and '{JUDGEMENT_REASON}', one sentence "
            "that says why."
        )
        return None, own, refusal
    return Judgement(safe=word == SAFE, reason=reason.strip()), own, None


def _by_judgement(
    tool: Tool, context: ToolContext, arguments: Any, judgement: Judgement
) -> tuple[str | None, Any, ToolContext]:
    """Act on the assistant's judgement of a call, in auto mode.

    Returns three things. The first is ``None`` if the tool is to be run,
    and otherwise what the model is told. The second is the arguments to
    run it with. The third is the context to run it in: after a judgement
    "safe" it carries the assistant's reason, so that what the tool decides
    is written down as decided by the assistant (``ToolContext.judgement``).

    The user is asked, as in manual mode, in three cases: the judgement is
    "ask"; the tool says that this call is asked about whatever the
    judgement (``Tool.asked_all_the_same``); or the user was asked about
    the same thing before in the chat and did not say yes
    (``ToolContext.not_agreed_to``).
    """

    # What the call is about, said as for a question in manual mode. That
    # also finds a call that cannot be carried out, and names one version
    # of a block where the block alone was named.
    question = _the_question(tool, context, arguments)
    if isinstance(question, str):
        return question, arguments, context

    # Two rules the program holds, whatever the assistant judges: the
    # tool's own, and the user's earlier answer about the same thing.
    held: str | None = None
    if tool.asked_all_the_same is not None:
        try:
            held = tool.asked_all_the_same(context, arguments)
        except SemanticAgentError as error:
            return error.for_a_model or str(error), arguments, context
    asked_before = context.not_agreed_to
    if held is None and asked_before is not None:
        # A question about several things is held back if the user was
        # asked about one of them before and did not say yes. The sentence
        # names those they were asked about, and not the rest.
        refused = [subject for subject in question.each_subject() if asked_before(subject)]
        if refused:
            held = (
                f"you were asked about {', '.join(refused)} before in this chat, "
                "and did not say yes"
            )

    # What the user reads under the question, if they are asked; None if
    # the call is run without one.
    added: str | None = None
    if held is not None:
        # The rule that held the call back is named here.
        log.debug("%s is put to the user whatever the judgement: %s", tool.name, held)
        added = (
            f"The chat is in auto mode. You are asked all the same: {held}.\n"
            f"The assistant's judgement: {SAFE if judgement.safe else ASK}. {judgement.reason}"
        )
    elif not judgement.safe:
        log.debug("%s: the assistant's judgement is to ask the user", tool.name)
        added = (
            "The chat is in auto mode, and the assistant asks you about this one.\n"
            f"Its reason: {judgement.reason}"
        )
    if added is not None:
        not_run, arguments = _ask_the_user(tool, context, arguments, added=added, question=question)
        return not_run, arguments, context

    # Safe, by the assistant's judgement.
    if question.said_yes_to is not None:
        arguments = question.said_yes_to
    what = f"{tool.name} {question.subject}".strip()
    log.debug(
        "%s is run at the assistant's own judgement, in auto mode; its reason has %d character(s)",
        what,
        len(judgement.reason),
    )
    # The user is shown what the call is about, as a question would show
    # it (the proposal, the lines of a file that change, the block), and
    # then that it is run, and why.
    if question.shown:
        context.show_line("")
        context.show_line(question.shown)
    context.show_line(
        f"  auto mode: {what} is run at the assistant's own judgement. Its reason: "
        f"{judgement.reason}"
    )
    return None, arguments, replace(context, judgement=judgement.reason)


def _as_a_sentence(text: str) -> str:
    """Return ``text`` as it stands after a full stop: with a capital first letter.

    What a tool says of something that was not done is written to follow a
    colon ("The user said no: the endpoint 'main' was not started."). An id
    at its start, such as p-3f9a1c0b72 or b-..., keeps its small letter: an
    id is written the same everywhere. So does the name of a tool, such as
    write_block.
    """

    begins_with_an_id = len(text) > 1 and text[1] == "-"
    # (The first word, if the text has one.)
    begins_with_a_tool = "_" in text.split(" ", maxsplit=1)[0]
    if begins_with_an_id or begins_with_a_tool:
        return text
    return text[:1].upper() + text[1:]


def _the_general_question(tool: Tool, arguments: BaseModel) -> Question:
    """Write the question for a tool that has none of its own.

    The user is shown the tool's name, and under it every argument the
    model gave, each on a line of its own and in full::

        write_block
          ontology: library
          about: Book
          text: A Book has exactly one ISBN in this ontology.

    An argument of several lines has its first line beside the name, and
    the others indented under it.
    """

    lines = [tool.name]
    # `model_fields_set` is pydantic's list of the arguments that were
    # really given, as opposed to those left at their default. They are
    # shown in the order the tool declares them.
    for name in type(arguments).model_fields:
        if name not in arguments.model_fields_set:
            continue
        first, *others = _argument_as_text(getattr(arguments, name)).split("\n")
        lines.append(f"  {name}: {first}")
        lines.extend(f"      {other}" for other in others)

    not_run = f"{tool.name} was not run."
    return Question(
        shown="\n".join(lines),
        line=f"The assistant asks to run {tool.name}.",
        not_done=not_run,
        undecided=not_run,
    )


def _argument_as_text(value: Any) -> str:
    """Write one argument of a tool call for the user to read.

    Text stands as it is. True and false are written as in JSON, a list
    with ", " between its parts, and anything else as JSON.
    """

    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ", ".join(_argument_as_text(part) for part in value)
    if isinstance(value, BaseModel):
        return json.dumps(value.model_dump(mode="json"), ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False)


def the_file(context: ToolContext, written: str) -> Path:
    """Return the file that a path names, as its reader means it.

    A person types a path at the terminal, and it is read as the terminal
    reads it: from the folder they are in.

    A model does not know where the program runs, so its path is counted
    from the project folder. It may also hand back a path as a tool wrote
    it for a model: with ``<workspace>`` for the project folder and ``~``
    for the home folder (see ``_without_full_paths``).

    Every tool that takes the path of a file reads it with this function:
    ``export_ontology``, ``add_ontology``, and the tools that read a file.
    """

    if context.read_by_a_person:
        return Path(written)

    root = context.workspace.root
    if written == "<workspace>" or written.startswith("<workspace>/"):
        return root / written.removeprefix("<workspace>").lstrip("/")
    path = Path(written).expanduser()  # "~" becomes the home folder
    return path if path.is_absolute() else root / path


def _for_a_model(result: ToolResult, context: ToolContext, *, whole: bool = False) -> ToolResult:
    """Make the result of a tool ready to be given to a language model.

    Three things are done, in this order:

    * a problem the tool found becomes the last line of the text, so that
      the model reads it;
    * full paths are shortened (see ``_without_full_paths``);
    * a text that is too long is cut (see ``_within_the_limit``), unless
      the tool gives its answer whole (``Tool.whole``).
    """

    text = result.text
    if result.problem:
        text = f"{text}\n{result.problem}"
    text = _without_full_paths(text, context)
    # An answer that could not be given (`ok` is False) is an explanation,
    # and is cut like any other.
    if not (whole and result.ok):
        text = _within_the_limit(text)
    return ToolResult(ok=result.ok, text=text, problem=_without_full_paths(result.problem, context))


def _within_the_limit(text: str) -> str:
    """Cut ``text`` if it is longer than a model is given, and say so in a last line.

    The text is cut at the end of a line, so that the model does not read
    half a statement. The line that is added says how long the result was,
    so that the model knows how much it has not seen, and what to do.
    """

    if len(text) <= MOST_CHARACTERS:
        return text

    kept = text[:MOST_CHARACTERS]
    # `rfind` gives the place of the last line break, or -1 if there is none.
    line_end = kept.rfind("\n")
    if line_end > 0:
        kept = kept[:line_end]
    note = (
        f"[Cut here: the result has {len(text):,} characters, and a result of more than "
        f"{MOST_CHARACTERS:,} is not given whole. Ask for less: a narrower question, a "
        "smaller limit, or one thing at a time.]"
    )
    return f"{kept}\n{note}"


def _without_full_paths(text: str, context: ToolContext) -> str:
    """Shorten the full paths in ``text``: the project folder, and the home folder.

    What a tool returns for a model is sent to it, often on someone else's
    computer. Where the workspace sits on this machine (a path that usually
    holds the user's name) is none of the model's business, and it does not
    need it: every tool takes names, not paths. A long path also takes room
    in what the model reads.

    * The full path of the project folder becomes ``<workspace>``.
    * The user's home folder becomes ``~``. This covers a path outside the
      project: an ontology read directly from a file elsewhere, or the
      system workspace. A folder whose name only begins like the home folder
      ("/home/ann2" beside "/home/ann") is left alone.

    Two things are left as they are:

    * A project folder that was named by a relative path, such as ``.`` for
      ``--project .``. It says nothing about this machine, and it cannot be
      looked for in a text: every full stop would be taken for it.
    * The path inside the IRI of a file, as in
      ``<file:///data/coins/crm.ttl#Coin>``. Such an IRI is a name in an
      ontology. The model must get it whole, or it cannot give it back to a
      tool.
    """

    root = context.workspace.root
    full_paths = [root.resolve()]
    if root.is_absolute():
        full_paths.insert(0, root)  # as it was given; it may lead through a link

    for folder in full_paths:
        # "(?<!file://)" means: not when "file://" stands right before it.
        # `re.escape` makes every character of the path stand for itself.
        text = re.sub("(?<!file://)" + re.escape(str(folder)), "<workspace>", text)

    # Then the home folder, in what is left. The project comes first: it
    # usually lies inside the home folder, and "<workspace>" says more than
    # "~/work/project" would.
    try:
        home = Path.home()
    except RuntimeError:
        return text  # the system cannot say where the home folder is
    for folder in (home, home.resolve()):
        if len(folder.parts) < 2:
            continue  # the home folder is "/" itself: every path begins with it
        # "(?![\w.-])" means: not when the name goes on, as in "/home/ann2".
        text = re.sub("(?<!file://)" + re.escape(str(folder)) + r"(?![\w.-])", "~", text)
    return text


def _describe_problems(error: ValidationError) -> str:
    """Turn pydantic's error report into short lines a person or model can read.

    Example output line::

        limit: Input should be a valid integer
    """

    lines = []
    for problem in error.errors():
        # `loc` is the path to the bad value, e.g. ("limit",). An empty path
        # means the problem concerns the arguments as a whole.
        location = ".".join(str(part) for part in problem["loc"]) or "(arguments)"
        lines.append(f"  {location}: {problem['msg']}")
    return "\n".join(lines)
