"""A chat: a person and a model, talking about the workspace's ontologies.

A chat is made of the same turns as a run (``take_turn`` in ``loop.py``):
one message goes to the model, the model uses tools as long as it needs,
and the turn ends when it answers in words. The difference is who drives:
in a run the program does, in a chat the person does.

What a chat adds
----------------
* **Lines that start with "/" are for the program**, not the model. They
  decide (/accept, /reject, /verify, /unverify), look (/show, /proposals,
  /history, /check, /status, /cost), change
  settings (/model, /effort, /steps, /config, /save), manage the
  conversation (/file, /clear, /resume) and switch the debug mode
  (/debug). This is how deciding stays with the
  person: the model has no tool that accepts a proposal or verifies a block.
* **Any terminal command can follow "/" as well**: ``/block list``,
  ``/proposal accept ID``, ``/endpoint status``. A word that is not one of
  the chat's own is looked up among the commands of the program, and the
  command is run for the chat's project (``_terminal_command``). The chat
  does not know the commands itself: whoever starts it hands it a function
  that runs one (``run_command``; the terminal's is in ``cli_chat.py``).
* **Proposals are put to the person at once.** After every turn, each new
  proposal the model made is shown, with the question "accept this?"
  (yes / no / later). Only those whole words decide. Anything else typed
  there decides nothing: it is taken as the person's next line, a message
  for the model or a command.
* **The model is told what the person decided**, in a short note in front of
  their next message, so that it knows when an ontology has changed.
* **Ctrl-C stops the turn, not the chat.** So does a model that cannot be
  reached. Whatever the model was still owed (answers to its tool calls)
  goes with the person's next message, so the conversation can always go on.
* **A chat is kept as a record** in ``runs/``, like a run, from its first
  reply on. A chat in which the model never replied leaves no record.
* **A chat can be reopened, and its model changed.** Both rebuild the
  conversation from the record (``history.py``) and hand it to a provider:
  the same one for reopening, another one for a change of model.
* **A chat can start without a model.** When the settings declare several
  models and name none of them as the usual one, the chat starts all the
  same. The "/" commands work, and a message is not sent anywhere until
  the person has chosen a model with /model NAME.

The session talks to the terminal only through the functions of a
``ChatIO``. That is how the tests drive a whole conversation without a
terminal.
"""

from __future__ import annotations

import logging
import shlex
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent import debug
from semantic_agent.agents.catalog import switches_in_words, tools_given_to
from semantic_agent.agents.chatgpt_provider import plan_models
from semantic_agent.agents.context import briefing, instructions_for
from semantic_agent.agents.describe import agent_must_be_on, who_else_judges
from semantic_agent.agents.history import answers_owed, history_of
from semantic_agent.agents.loop import Limits, Turn, take_turn
from semantic_agent.agents.owed import Owed
from semantic_agent.agents.provider import Exchange, ProviderError, ToolSpec
from semantic_agent.agents.providers import missing_key, names_offered, provider_for
from semantic_agent.agents.record import ModeChange, RunStore, cost_as_text, new_run
from semantic_agent.blocks import BlockStore, block_as_text, unverify_block, verify_block
from semantic_agent.check import check_as_text
from semantic_agent.debug import in_one_line
from semantic_agent.errors import SemanticAgentError
from semantic_agent.files import FileError, text_of
from semantic_agent.lock import project_lock
from semantic_agent.memory import refresh_running_endpoints
from semantic_agent.proposals import (
    ProposalStore,
    accept_proposal,
    history_as_text,
    proposal_as_text,
    read_change_log,
    reject_proposal,
)
from semantic_agent.settings import PLAN_MODEL_NAME, ModelConfig, describe_model, table_of
from semantic_agent.switches import switches_of
from semantic_agent.system import load_system_config, save_system_settings, system_models_path
from semantic_agent.tools import ToolContext, ToolRegistry
from semantic_agent.tools.levels import changed_by_project, is_judged, level_of
from semantic_agent.workspace import Workspace, save_settings, status_as_text

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable

    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.provider import Conversation, Provider
    from semantic_agent.agents.record import CallRecord, Run, StepRecord
    from semantic_agent.tools import Question
    from semantic_agent.tools.levels import Mode

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# What the assistant is told about asking to verify a block, by how the
# person has set auto memory (see ``ChatSession._set_auto_memory``).
_AUTO_MEMORY_IS_OFF = (
    "Auto memory is off: ask to verify a block only when the user has said that they want "
    "it verified. Otherwise you may say that a block seems worth verifying, and leave it at that."
)
_AUTO_MEMORY_IS_ON = (
    "Auto memory is on: when you have written or found a block that is worth verifying, ask "
    "the user to verify it with verify_block, in the same turn. Do not tell them to type "
    "/verify: the tool asks them, and they may say no."
)

# What the assistant is told when the user switches auto mode on, and when
# the chat starts in it (see ``ChatSession._about_auto_mode``, which puts
# the names of the tools in). The measures are those of the tool design:
# what makes an action safe to run without asking.
_AUTO_MODE_IS_ON = (
    "Auto mode is on: the user has chosen that you run these tools at your own judgement, "
    "without asking them: {judged}. Each takes two more arguments now: judgement, "
    '"safe" or "ask", and judgement_reason, one sentence, which the user reads and which '
    'is kept. Say "safe" only if all of this holds: the user asked for the action in this '
    "conversation, or it follows plainly from what they asked; it stays inside the project; "
    "it can be undone; it is no larger than what they asked for; and, before a change to an "
    'ontology, the project\'s check finds nothing wrong. Otherwise say "ask": the user is '
    "then asked, as in manual mode."
)
# Added, in auto mode, to the description of each tool that the assistant
# runs at its own judgement: the description itself says "Ask the user",
# which is how the tool works in manual mode.
_JUDGED_IN_AUTO_MODE = (
    " The chat is in auto mode: this tool is run at your own judgement, without a question, "
    'unless your judgement is "ask".'
)
_NOT_OF_THIS_CONVERSATION = (
    " A proposal that was not made in this conversation is put to the user whatever you say."
)
_WHAT_THEY_DID_NOT_AGREE_TO = (
    " Whatever the user was asked about in this conversation and did not say yes to is put to "
    "them again, whatever you say."
)
_STILL_ASKED = " The user is still asked every time before: {asked}."
_VERIFIED_WITHOUT_A_QUESTION = (
    " A block is verified without a question now: with auto memory on, verify one that is "
    "worth keeping; with auto memory off, only one the user has asked you to verify."
)
_NOTHING_IS_JUDGED = (
    "Auto mode is on, and changes nothing here: the settings of this project leave no tool "
    "to your own judgement. The user is asked as before."
)
_AUTO_MODE_IS_OFF = (
    "Auto mode is off: the chat is in manual mode again. The user is asked before each of "
    "those tools is run, and they take no judgement any more."
)

# What the assistant is told at the start of a chat about the tools that
# the project's settings make stricter (the table [levels]; see
# ``ChatSession._about_the_levels``). Each sentence ends with the names of
# the tools.
_ASKED_BEFORE = "In this project the user is asked before each of these tools is run: "
_NOT_RUN_HERE = "These are not run for you here: "

HELP = """\
Type a message to talk with the assistant. Text pasted with line breaks arrives as one
message. Lines that start with / are for the program:

Deciding
  /proposals             the proposals waiting for a decision
  /show ID               print a proposal (p-...) or a block (b-...)
  /accept ID             accept a proposal: the ontology changes
  /reject ID [reason]    reject a proposal
  /history               the proposals decided so far, oldest first
  /verify ID             keep a block in long-term memory
  /unverify ID           take a verified block out of long-term memory again
  /check                 check that every ontology's files say what the records say
  /status                the project, its ontologies and endpoints

Settings
  /model                 the models you can use; the one in use is marked
  /model NAME            go on with another model; it is given the conversation so far
  /model NAME MODEL-ID   go on with another model of the same kind: /model lists which
  /effort                the model in use, its effort, and the levels it can be set to
  /effort LEVEL          how hard the model thinks: low, medium, high, xhigh or max; for a model
                         at OpenAI or on a server of your own also none and minimal; for
                         the codex program also ultra
  /effort off            take the level off again: the model's own default holds
  /steps N               how many steps the assistant may take per turn
  /auto-memory           whether the assistant may ask to verify a block by itself
  /auto-memory on        let it ask whenever it finds a block worth it; you are asked each time
  /auto-memory off       let it ask only when you have said so
  /mode                  the mode the chat is in: manual or auto
  /mode auto             let the assistant accept, reject, verify and more at its own
                         judgement, without asking you; shown and recorded each time
  /mode manual           be asked again before each such action
  /config                the settings in use
  /save                  keep the model, effort, steps and auto memory as your defaults, for all
                         your work
  /save project          keep them as the defaults of this workspace only

The conversation
  /file PATH             attach a file to your next message
  /cost                  tokens used so far in this chat
  /clear                 start a fresh conversation
  /resume                the earlier chats of this workspace
  /resume ID             close this chat and reopen that one
  /debug                 whether the debug mode is on, and where its log is
  /debug on              from now on, write down what the chat does, in a log file
  /debug all             the same, with every detail
  /debug off             stop writing it down; the log is kept
  /help                  this text
  /quit                  end the chat (/exit, /q and Ctrl-D do the same)

Any other command of the terminal works here too: type it after / in place of
"semantic-agent". It is run for this project, and the assistant is told if it
changed something.
  /block list            the blocks kept in the project
  /run show ID           an earlier chat or run, step by step
  /tool list             every tool, with the command that does the same

Ctrl-C stops the assistant's current turn; the chat goes on."""

# The tools after which the project declares something else than before, so
# that the chat reads it again at once: a new ontology is in the manifest.
_TOOLS_THAT_CHANGE_THE_PROJECT = ("add_ontology",)

# The chat's own commands that are nothing without what follows them: an
# id, a level, a number, a path. Typed alone, each is answered with how it
# is typed (see ``_how_it_is_typed``).
_NEED_SOMETHING = ("show", "accept", "reject", "verify", "unverify", "steps", "file")


def _how_it_is_typed(word: str) -> str:
    """Return the sentence that says how the chat's command ``word`` is typed.

    It is made from the command's own line in ``HELP``, so that the two
    cannot differ: "  /accept ID      accept a proposal: ..." becomes
    "Type /accept ID (accept a proposal: ...)."
    """

    lines = HELP.splitlines()
    for number, line in enumerate(lines):
        # A line of the help is: the command as it is typed, at least two
        # spaces, and what it does.
        typed, _, what_it_does = line.strip().partition("  ")
        if typed.startswith(f"/{word} "):
            words = [what_it_does.strip()]
            # What it does may go on in the lines below. Those begin further
            # in than a command does, which stands after two spaces.
            for more in lines[number + 1 :]:
                if not more.startswith("   "):
                    break
                words.append(more.strip())
            return f"Type {typed} ({' '.join(words)})."
    # Not reached while every word of ``_NEED_SOMETHING`` has its line in
    # the help; a test looks at each.
    msg = f"the help has no line that says how /{word} is typed"
    raise LookupError(msg)


# The answers that count at the question "Accept ...? [y]es / [n]o / [l]ater",
# compared in small letters. Only these whole words decide; a sentence that
# happens to begin with "y" or "n" does not. Just Enter means later.
_YES = ("y", "yes")
_NO = ("n", "no")
_LATER = ("", "l", "later")


# How many other models /model lists under one model, at most.
MOST_NAMES = 12


# `frozen=True` makes the object read-only after it is created.
class ChatError(SemanticAgentError):
    """Something the person asked of a chat cannot be done, such as attaching a file."""


@dataclass(frozen=True)
class CommandRun:
    """What became of a terminal command that was run inside a chat."""

    name: str  # the command, as it is typed after "semantic-agent": "block list"
    status: int  # its exit status: 0 if it did what was asked
    first_line: str  # the first line it printed; "" if it printed nothing
    only_looked: bool  # True if the command changes nothing, whatever it is given


# A function that runs a terminal command inside a chat. It is given the
# words typed after "/", the project folder, the name of the person, and
# the function that shows a line; it shows what the command prints, and
# returns what became of it, or ``None`` if the words name no command.
# (`type` gives the long description a name of its own.)
type RunCommand = Callable[[list[str], Path, str, Callable[[str], None]], CommandRun | None]


@dataclass
class ChatIO:
    """How the session reaches the person.

    Only ``show`` and ``ask`` are required. The others have plain defaults,
    which the tests use; the terminal gives nicer ones (``cli_chat.py``).
    """

    show: Callable[[str], None]  # print text of the program
    ask: Callable[[str], str]  # print a question, return what the person typed

    # Print the assistant's words. They are Markdown; a terminal renders them.
    reply: Callable[[str], None] | None = None
    # Print a minor line, such as a tool the assistant used. A terminal dims it.
    quiet: Callable[[str], None] | None = None
    # Show that the assistant is working, for as long as a "with" block lasts.
    working: Callable[[], AbstractContextManager[object]] | None = None
    # Show the assistant's words while they are being written: ``writing`` is
    # given each piece as it arrives, and ``written`` is called when the
    # words of a step are complete. With ``writing``, the person reads along;
    # without it, the words are printed with ``reply`` once they are all there.
    writing: Callable[[str], None] | None = None
    written: Callable[[], None] | None = None


class ChatSession:
    """One chat between a person and the assistant."""

    def __init__(
        self,
        workspace: Workspace,
        agent: Agent,
        registry: ToolRegistry,
        io: ChatIO,
        *,
        person: str,
        model_name: str | None = None,
        make_provider: Callable[[ModelConfig], Provider] | None = None,
        key_missing: Callable[[ModelConfig], str | None] | None = None,
        limits: Limits | None = None,
        resume: Run | None = None,
        run_command: RunCommand | None = None,
        ending: str = "chat",
        mode: Mode | None = "manual",
        effort: str | None = None,
    ) -> None:
        """Start a chat, or reopen one.

        ``model_name`` names one of the declared models; without it, the
        workspace's usual one is used. If there is no usual one (several
        models are declared and none is named in [agents]), the chat starts
        without a model, and the person chooses one with /model NAME.
        ``make_provider`` turns a model's
        settings into a provider; by default the real ones (the tests pass a
        scripted one). ``key_missing`` says which variable should hold a
        model's key and holds none; by default it is found out as the real
        providers would, and for providers the caller makes itself nothing
        is missing. ``resume`` is the record of an earlier chat to go on
        with. ``run_command`` runs a terminal command that the person types
        after "/"; without it, only the chat's own commands are known.

        Three things are for a session that is not a chat at a keyboard (the
        -p mode, see ``p_mode.py``). ``ending`` names the prompt file that
        says how the work goes and ends. ``mode`` is the mode the assistant
        works in, which decides which tools it may call by itself (see
        ``tools/levels.py``). A chat is in manual mode: before a tool that
        decides is run, the person is asked (``_ask_the_user``). In auto
        mode, which the person chooses with ``chat --mode auto`` or with
        /mode in the chat, the assistant runs most of those tools at its
        own judgement (``_set_mode``).
        ``effort`` sets how hard the model thinks, in place of what its
        settings say.

        Raises:
            ManifestError: if there is no model of that name.
            AgentError: if the project's switches turn the agent off.
            SwitchesError: if a file of switches has a mistake, or the
                profile that is named is not there.
            SemanticAgentError: if the workspace's ontologies cannot be read.
        """

        self.workspace = workspace
        self.agent = agent
        self.io = io
        self.person = person  # written into decisions the person makes here
        self.run_command = run_command
        # How a provider is made for a model. Unless the caller gives another
        # way, it is `provider_for`, which may tell the person something
        # through this chat's own output (which account's plan is used).
        if make_provider is None:

            def make_provider(config: ModelConfig) -> Provider:
                return provider_for(config, report=io.show)

            # The real providers are used, so whether a model's key is in
            # the shell is found out the real way (see ``no_key_line``).
            if key_missing is None:
                key_missing = missing_key
        elif key_missing is None:
            # The caller makes the providers itself: a scripted model, in the
            # tests. None of those needs a key.
            def key_missing(_config: ModelConfig) -> str | None:
                return None

        self.make_provider = make_provider
        self.key_missing = key_missing
        # Per turn: how many steps the assistant may take, and for how long.
        self.limits = limits if limits is not None else Limits()
        # Auto memory: may the assistant ask to verify a block by itself?
        # As the settings say, until the person switches it (/auto-memory).
        self.auto_memory = workspace.settings.agents.auto_memory

        # The model in use: its name in the settings, its settings, and the
        # provider that reaches it. All three are None while no model is
        # chosen. That is the case when the settings declare several models
        # and name none of them as the usual one: the chat starts all the
        # same, and the person chooses a model in it (see ``_use_model``).
        # It is also the case when the usual model's table was left out
        # because it is wrong (see ``left_out_lines``): no other model is
        # taken in its place. A model named for this chat is another
        # matter: if its table is wrong, the chat does not start.
        self.model_name: str | None = None
        self.config: ModelConfig | None = None
        self.provider: Provider | None = None
        if model_name is None:
            model_name = workspace.usual_model_name()
            # (It may be named as NAME:MODEL-ID: its table is NAME.)
            if model_name is not None and table_of(model_name) in workspace.settings.left_out:
                model_name = None
        if model_name is not None:
            self.model_name, self.config = workspace.model(model_name)
            if effort is not None:
                # `model_copy(update=...)` makes a copy with one setting replaced.
                self.config = self.config.model_copy(update={"effort": effort})
            self.provider = self.make_provider(self.config)

        # The agent may only use the tools it names, and of those only the
        # ones the project's switches leave on (see switches.py). The
        # switches are read once, here: a chat keeps its tools to its end.
        switches = switches_of(workspace)
        agent_must_be_on(agent, switches)
        self.tools = tools_given_to(agent, registry, switches)
        # Which profile is in use and which tools are off, in a sentence:
        # said at the start of the chat, and kept in its record.
        self.switches_in_words = switches_in_words(agent, registry, switches)
        # The mode the assistant works in. A chat is in manual mode unless
        # its user chooses auto mode, at the start or with /mode; the
        # assistant has no way to change it.
        self.mode = mode
        self.specs = self._specs_in(mode)
        self.instructions = instructions_for(agent.name, ending=ending)
        self.store = RunStore(workspace.runs_dir)

        # Set by `_begin`, again on /clear and /resume.
        self.record: Run
        self.conversation: Conversation | None  # None while no model is chosen
        self.context: ToolContext
        # What the model is still owed: the text that goes in front of the
        # person's next message (the briefing at first, later notes about
        # decisions and attached files), and answers to tool calls of a
        # turn that was stopped. It is kept in one place (see ``owed.py``).
        self.owed = Owed()
        # While a step is under way: have any of its words been shown as they
        # were written, and is their display still open? (See ``_write``.)
        self._words_written = False
        self._words_open = False
        # Proposals already put to the person, so each is asked about once.
        self.asked: set[str] = set()
        self._begin(resume)

    # ----- beginning, reopening, closing ------------------------------------

    def _begin(self, resume: Run | None = None) -> None:
        """Start a fresh conversation, or go on with the one in ``resume``."""

        history: list[Exchange] = []
        if resume is None:
            self.record = new_run(
                self.agent.name,
                "(chat)",
                # Without a model the record names none for now. A record is
                # first saved after a reply, and by then one has been chosen.
                self.config.model if self.config is not None else "",
                self.instructions,
                [spec.name for spec in self.specs],
            )
            self.record.kind = "chat"
            self.record.switches = self.switches_in_words
            self.owed = Owed(
                text=briefing(self.workspace)
                + self._about_auto_memory()
                + self._about_the_levels()
                + self._about_the_mode()
            )
            # The record is first saved when the model has replied once: a
            # chat in which nothing was said is not worth keeping.
        else:
            # Go on with the same record: new steps are added to it.
            self.record = resume
            self.record.outcome = "running"
            self.record.ended_at = None
            if self.config is not None:
                self.record.model = self.config.model
            history = history_of(resume)
            # A chat that was left in auto mode is in manual mode now, as
            # every chat is at its start, unless auto mode was chosen again
            # for this start. The record says so; and the model is told,
            # which reads in the earlier conversation that auto mode is on.
            no_longer_auto = ""
            left_in_auto_mode = bool(resume.mode_changes) and resume.mode_changes[-1].mode == "auto"
            if left_in_auto_mode and self.mode != "auto":
                self._record_the_mode("manual")
                no_longer_auto = "\n\n" + _AUTO_MODE_IS_OFF
                log.debug("chat %s was left in auto mode: it is reopened in manual mode", resume.id)
            self.owed = Owed(
                text=self._reopening_note()
                + no_longer_auto
                + self._about_auto_memory()
                + self._about_the_levels()
                + self._about_the_mode()
            )
            # The chat may have ended while the model was still owed the
            # answers to its last tool calls. They go with the next message.
            self.owed.take_over(answers_owed(resume))

        # A chat that begins in auto mode was started with that choice
        # ('chat --mode auto'): the record says who chose it, as for /mode.
        if self.mode == "auto":
            self._record_the_mode("auto")
            log.debug("chat %s begins in auto mode, chosen at its start", self.record.id)

        # When the message that is being answered arrived; None before the first.
        self.message_arrived: datetime | None = None
        self.context = self._context_for_the_tools()
        # Without a model there is nobody to talk with yet: the conversation
        # starts when the person has chosen one (see ``_switch``).
        self.conversation = None
        if self.provider is not None:
            self.conversation = self.provider.start(self.instructions, self.specs, history)

        # The debug log: which chat this is, and what it starts with.
        if self.config is None:
            with_model = "without a model yet"
        else:
            with_model = f"with the model {self.config.model}"
        if resume is None:
            log.debug(
                "chat %s begins %s; the assistant has %d tool(s)",
                self.record.id,
                with_model,
                len(self.specs),
            )
        else:
            log.debug(
                "chat %s is reopened %s; its %d earlier step(s) are handed to the model as "
                "%d exchange(s)",
                self.record.id,
                with_model,
                len(self.record.steps),
                len(history),
            )

    def _about_auto_memory(self) -> str:
        """Return what the assistant is told at the start about asking to verify a block.

        Two line breaks and one sentence, to follow what stands in front of
        the person's first message. Empty outside a chat (the -p mode):
        there no block can be verified, so there is nothing to say.
        """

        if not self._is_a_chat():
            return ""
        return "\n\n" + (_AUTO_MEMORY_IS_ON if self.auto_memory else _AUTO_MEMORY_IS_OFF)

    def _is_a_chat(self) -> bool:
        """Say whether a person is at the keyboard: manual or auto mode, and not the -p mode."""

        return self.mode in ("manual", "auto")

    def _specs_in(self, mode: Mode | None) -> list[ToolSpec]:
        """Return what the model is told about each tool, in ``mode``.

        The same in every mode, but for the tools the assistant runs at its
        own judgement in auto mode: those are shown with the two arguments
        that carry the judgement (``Tool.schema``), and their description,
        which says that the user is asked, ends with what holds there.
        """

        set_by_project = self.workspace.config.levels
        specs = []
        for tool in self.tools.all():
            judged = is_judged(tool, mode, set_by_project)
            description = tool.description + (_JUDGED_IN_AUTO_MODE if judged else "")
            specs.append(ToolSpec(tool.name, description, tool.schema(with_judgement=judged)))
        return specs

    def _tools_of_the_level(self, level: str, mode: Mode) -> list[str]:
        """Return the names of the assistant's tools that have ``level`` in ``mode``."""

        set_by_project = self.workspace.config.levels
        return [
            tool.name for tool in self.tools.all() if level_of(tool, mode, set_by_project) == level
        ]

    def _about_the_mode(self) -> str:
        """Return what the assistant is told at the start about auto mode, if the chat is in it.

        Two line breaks and the text of ``_about_auto_mode``; empty in
        manual mode, which needs no word, and outside a chat.
        """

        if self.mode != "auto":
            return ""
        return "\n\n" + self._about_auto_mode()

    def _about_auto_mode(self) -> str:
        """Return what the assistant is told when the chat is in auto mode.

        It names the tools that are now run at its own judgement, says how
        the judgement is given and what it goes by, and what is still the
        user's: a proposal from elsewhere, and the tools that ask in every
        mode. The names are those of this chat: a project's settings may
        make a tool ask, and its switches may turn one off.
        """

        judged = self._tools_of_the_level("judge", "auto")
        if not judged:
            return _NOTHING_IS_JUDGED
        text = _AUTO_MODE_IS_ON.format(judged=", ".join(judged))
        if "accept_proposal" in judged or "reject_proposal" in judged:
            text += _NOT_OF_THIS_CONVERSATION
        text += _WHAT_THEY_DID_NOT_AGREE_TO
        asked = self._tools_of_the_level("ask", "auto")
        if asked:
            text += _STILL_ASKED.format(asked=", ".join(asked))
        if "verify_block" in judged:
            text += _VERIFIED_WITHOUT_A_QUESTION
        return text

    def _record_the_mode(self, mode: str) -> None:
        """Write into the record of the chat that it is in ``mode`` from now on, and by whom.

        That is the user: they chose auto mode, or manual mode again; or
        they reopened a chat that was left in auto mode, which ends it.
        """

        self.record.mode_changes.append(
            ModeChange(time=datetime.now(UTC), mode=mode, by=self.person)
        )

    def _about_the_levels(self) -> str:
        """Return what the assistant is told at the start about tools the project made stricter.

        A project's settings can say that the user is asked before a tool
        is run, or that a tool is not run for the assistant at all (the
        table ``[levels]``; see ``tools/levels.py``). The assistant is
        told which of its tools that holds for, so that it knows before it
        calls one. Two line breaks and one or two sentences; empty if the
        project changes none of the assistant's tools, and outside a chat
        (the -p mode), where a refusal says it at the call.

        It says what holds in manual mode, also for a chat that begins in
        auto mode: what holds there besides is said by ``_about_auto_mode``.
        """

        if not self._is_a_chat():
            return ""
        set_by_project = self.workspace.config.levels
        asked, not_run = [], []
        for tool in self.tools.all():
            if not changed_by_project(tool, "manual", set_by_project):
                continue
            if level_of(tool, "manual", set_by_project) == "ask":
                asked.append(tool.name)
            else:
                not_run.append(tool.name)

        sentences = []
        if asked:
            sentences.append(_ASKED_BEFORE + ", ".join(asked) + ".")
        if not_run:
            sentences.append(_NOT_RUN_HERE + ", ".join(not_run) + ".")
        if not sentences:
            return ""
        return "\n\n" + " ".join(sentences)

    def _context_for_the_tools(self) -> ToolContext:
        """Return what every tool of this session is handed: the project, who calls, the mode."""

        return ToolContext(
            workspace=self.workspace,
            caller=self.record.caller,
            person=self.person,
            mode=self.mode,
            ask=self._ask_the_user,
            show=self._show_while_a_tool_works,
            # Only in a chat can the assistant ask to verify a block.
            auto_memory=self.auto_memory and self._is_a_chat(),
            # A limit for one message counts from when the message arrived.
            since=self.message_arrived,
            # A judgment is asked of the model the chat uses now, after a
            # /model or an /effort too, unless the settings name another.
            model=self._model_in_use(),
            # What the person did not say yes to is theirs to be asked again.
            # (Read when a tool is called: an answer given a moment ago counts.)
            not_agreed_to=lambda subject: subject in self.record.not_agreed_to,
        )

    def _ask_the_user(self, question: Question) -> str:
        """Put a question of a tool to the person, and return what they typed.

        The assistant has called a tool that decides, such as
        ``accept_proposal``. The person is shown what it would do, and
        asked. What their answer means is the registry's to say
        (``tools/registry.py``): only a yes runs the tool.
        """

        # Words of the assistant that are still being shown come first.
        self._end_words()
        # A proposal that is asked about now is not put to the person a
        # second time when the turn is over (see ``_put_new_proposals``).
        if question.subject:
            self.asked.add(question.subject)
        self.io.show("")
        if question.shown:
            self.io.show(question.shown)
        return self._ask_about(
            question.each_subject(),
            f"{question.line} [y]es / [n]o, or type what you want instead: ",
        )

    def _ask_about(self, subjects: tuple[str, ...], line: str) -> str:
        """Ask the person about ``subjects`` with ``line``, and return what they typed.

        Until the person says yes, they have not agreed. So each subject is
        written down as not agreed to before the question is put, and taken
        out again only at a yes. Everything else leaves it written down: a
        no, a later, other words, a question that is left with Ctrl-C, and
        a chat that ends while the question is still on the screen.

        Args:
            subjects: What the question is about, thing by thing: the id of
                a proposal, or the names of two endpoints that one question
                asks about. Empty if it is about nothing that has a name.
            line: The question with its choices, as the person reads it.
        """

        written_down_now = [
            subject for subject in subjects if self._remember_what_was_not_agreed_to(subject)
        ]
        if written_down_now and self.record.steps:
            # The file has it before the person reads the question, so a
            # chat that ends here (a closed terminal) is reopened with it.
            self.store.save(self.record)
        try:
            typed = self.io.ask(line)
        except KeyboardInterrupt:
            if subjects:
                _log_a_question_left(", ".join(subjects))
            raise
        # Only what was written down for this question is taken out. A no to
        # an earlier question about the same thing holds on after this yes.
        if typed.strip().lower() in _YES:
            for subject in written_down_now:
                self.record.not_agreed_to.remove(subject)
        return typed

    def _remember_what_was_not_agreed_to(self, subject: str) -> bool:
        """Keep that the person was asked about ``subject`` and did not say yes.

        In auto mode the assistant does not decide on it by itself after
        that: the person is asked again, whatever it judges (see
        ``ToolContext.not_agreed_to``). It is kept in the chat's record, so
        that it holds when the chat is reopened.

        Returns:
            True if it was written down now; False if it was there already,
            or if there is no subject to write down.
        """

        if not subject or subject in self.record.not_agreed_to:
            return False
        self.record.not_agreed_to.append(subject)
        return True

    def _show_while_a_tool_works(self, line: str) -> None:
        """Show a line of a tool that is still at work, such as a step of a specialist's run."""

        # Words of the assistant that are still being shown come first.
        self._end_words()
        self._quiet(line)

    def how_to_choose_a_model(self) -> str:
        """Return the sentence that says no model is chosen yet, and how to choose one."""

        names = ", ".join(sorted(self.workspace.settings.models))
        return f"No model is chosen yet. Choose one with /model NAME: {names}."

    def no_key_line(self) -> str | None:
        """Return the line that says the model in use has no key, and what to do.

        ``None`` if there is a key, the model needs none, or no model is
        chosen. A chat starts, and goes on with another model, though the
        key is missing: the line is shown at both moments, and a message
        typed all the same is answered with the provider's own words.
        """

        if self.model_name is None or self.config is None:
            return None
        variable = self.key_missing(self.config)
        if variable is None:
            return None
        # The name of the variable, never a key.
        log.debug(
            "the model '%s' has no key: %s is not set; the person is told",
            self.model_name,
            variable,
        )
        return (
            f"No key for '{self.model_name}': {variable} is not set in this shell. "
            "Set it and start the chat again, or go on with another model: /model NAME."
        )

    def _model_in_use(self) -> tuple[str, ModelConfig] | None:
        """Return the model in use, its name and what it is; ``None`` if none is chosen yet."""

        if self.model_name is None or self.config is None:
            return None
        return self.model_name, self.config

    def who_else_judges(self) -> str:
        """Return the line that names the model asked for judgments, if it is another one.

        "" if it is the model in use, or none is chosen yet. Shown when a
        chat starts and when it goes on with another model: it says where
        else the project's data goes.
        """

        in_use = self._model_in_use()
        if in_use is None:
            return ""
        return who_else_judges(self.workspace, in_use, [tool.name for tool in self.tools.all()])

    def left_out_lines(self) -> list[str]:
        """Return a line for each table of a model that is not used.

        Such a table is left out when its file is read: it is wrong, or it
        stands in a settings file and not in a models file. The chat
        starts, and a model declared only there cannot be used. Each line
        says which table, in which file, and what is wrong. Shown when a
        chat starts and by ``/model``.
        """

        return self.workspace.settings.left_out_lines()

    def _reopening_note(self) -> str:
        """Write the note that tells the model a conversation was reopened.

        Time has passed, and the ontologies may have changed. The note says
        which state they are in now, by their fingerprints.
        """

        states = []
        for name in sorted(self.workspace.config.ontologies):
            try:
                _graph, fingerprint = self.workspace.load_graph(name)
            except SemanticAgentError:
                continue  # it cannot be read just now; the tools will say so
            states.append(f"{name} {fingerprint[:8]}")
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        return (
            f"[Note from the program: this conversation was reopened on {today}. "
            f"The ontologies now have these fingerprints: {', '.join(states) or 'none'}. "
            "They may have changed since; take blocks again before you rely on them.]"
        )

    def close(self) -> Run | None:
        """End the chat and keep its record.

        Returns:
            The record, or ``None`` if the model never replied: such a chat
            is not kept.
        """

        if not self.record.steps:
            return None
        self.record.outcome = "closed"
        self.record.ended_at = datetime.now(UTC)
        self.store.save(self.record)
        return self.record

    def show_recent(self, turns: int = 2) -> None:
        """Print the last few turns of the conversation, for a chat that was reopened."""

        # Put the steps together into turns: what the person said, and the
        # last thing the assistant said in reply.
        said: list[tuple[str, str]] = []
        for step in self.record.steps:
            person = _words_of_the_person(step)
            if person:
                said.append((person, step.reply))
            elif said and step.reply:
                said[-1] = (said[-1][0], step.reply)

        if not said:
            return
        self._quiet(f"Earlier in this conversation ({len(said)} messages; here are the last):")
        for person, reply in said[-turns:]:
            self._quiet(f"you> {person}")
            if reply:
                self._reply(reply)

    # ----- talking ----------------------------------------------------------

    def handle(self, line: str) -> bool:
        """Handle one line the person typed. Returns False when the chat should end."""

        line = line.strip()
        if not line:
            return True
        if line.startswith("/"):
            log.debug("the person typed a command: %s", in_one_line(line, 120))
            return self._command(line)
        log.debug("the person typed a message of %d character(s)", len(line))
        self._talk(line)
        # At the question about a proposal the person may type something
        # other than yes, no or later. That decides nothing: it is their next
        # line, a message for the assistant or a command, and is handled as one.
        typed_instead = self._put_new_proposals()
        if typed_instead:
            return self.handle(typed_instead)
        return True

    def _talk(self, line: str) -> None:
        """Send what the person said, let the assistant take its turn, and say how it ended."""

        turn = self.take_a_turn(line)
        # Without a model, nothing is sent anywhere. What waits to go in
        # front of the person's next message (the briefing) keeps waiting.
        if turn is None:
            self.io.show(f"Your message was not sent. {self.how_to_choose_a_model()}")
            return
        self._say_how_the_turn_ended(turn)

    def take_a_turn(self, line: str) -> Turn | None:
        """Send ``line``, and let the assistant work until it answers or is stopped.

        A turn is everything the assistant does between a message and its
        answer: as many steps as it needs, each a request to the model and
        the tools the model calls. The turn is shown while it happens, and
        the record is kept. How it ended is for the caller to act on.

        Returns:
            The turn, or ``None`` if no model is chosen, so nothing was sent.
        """

        if self.conversation is None:
            return None

        # What goes in front of the person's words: the briefing at first,
        # later notes about what they decided.
        text = self.owed.with_words(line)
        first_new_step = len(self.record.steps)

        def keep_the_record() -> None:
            """Save the record in its file, with what the person typed at the step it went in."""

            if len(self.record.steps) > first_new_step:
                self.record.steps[first_new_step].person = line
            self.store.save(self.record)

        def after_a_call(call: CallRecord) -> None:
            """Save the record, then show the call that has just been carried out.

            In this order: a tool may have written something (a block, a
            proposal), and the record in the file must know of it whatever
            happens next, also if the chat is stopped while the line is printed.
            """

            keep_the_record()
            if call.ok and call.name in _TOOLS_THAT_CHANGE_THE_PROJECT:
                # The project is not what it was when the turn began: the
                # tools called next in this turn must see it as it is now.
                self._read_the_project_again()
            self._show_call(call)

        # A limit that holds for one message counts from now (see
        # ``ToolContext.since``): the tools are told when it arrived.
        self.message_arrived = datetime.now(UTC)
        self.context = self._context_for_the_tools()

        working = self.io.working or nullcontext
        with working():
            turn = take_turn(
                self.conversation,
                self.tools,
                self.context,
                self.record,
                text=text,
                answers=self.owed.answers,
                max_steps=len(self.record.steps) + self.limits.max_steps,
                deadline=monotonic() + self.limits.max_seconds,
                on_step=self._show_step,
                # Only if this chat's output can show words while they are written.
                on_text=self._write if self.io.writing is not None else None,
                on_call=after_a_call,
                # The project may be read again in the middle of a turn
                # (see ``after_a_call`` above): each tool gets what holds then.
                context_now=lambda: self.context,
                # The record in the file holds the reply before its tools
                # run: a tool may read it (show_cost).
                before_tools=keep_the_record,
            )
            # A turn that ended half-way (an error, Ctrl-C) may have left
            # words on the screen that no step closed.
            self._end_words()
            self._words_written = False

        # Whatever the model has not received yet goes with the next message.
        self.owed.settle(turn)

        if turn.ended == "error":
            self.record.problem = turn.problem  # the record keeps the last error
        if self.record.steps:
            keep_the_record()
        return turn

    def _say_how_the_turn_ended(self, turn: Turn) -> None:
        """Tell the person at the keyboard if a turn ended in another way than with an answer."""

        if turn.ended == "error":
            self.io.show(f"Error: {turn.problem}")
        elif turn.ended == "interrupted":
            self.io.show("(Stopped. Type your next message.)")
        elif turn.ended == "refused":
            self.io.show(
                "(The model declined to answer this. If it keeps happening, "
                "/clear starts a fresh conversation.)"
            )
        elif turn.ended == "cut_off":
            self.io.show("(The reply was too long and was cut off. Ask for less at once.)")
        elif turn.ended == "too_long":
            # Not the reply but everything before it is too much: asking
            # for less would not help, a fresh conversation does.
            self.io.show(
                "(The conversation has grown longer than this model can read. "
                "/clear starts a fresh one.)"
            )
        elif turn.ended == "answered" and turn.reply is not None and not turn.reply.text.strip():
            # The model ended its turn without a word. Nothing was printed
            # for it, so the person is told, and not left to wonder.
            self.io.show("(The model answered nothing. Ask again, or put it another way.)")
        elif turn.ended == "step_limit":
            self.io.show(
                f"(The assistant used all {self.limits.max_steps} steps of this turn. "
                "Type 'continue' to let it go on, or raise the limit with /steps.)"
            )
        elif turn.ended == "time_limit":
            # The other limit of a turn. The chat has no command for it: it
            # is set in the settings.
            self.io.show(
                f"(The assistant worked for the {self.limits.max_seconds:g} seconds a turn "
                "may take. Type 'continue' to let it go on. The limit is max_seconds in "
                "[agents] of your settings.)"
            )

    # ----- showing a turn while it happens -----------------------------------
    #
    # A step is: the model writes (words, and perhaps calls to tools), then
    # the tools are carried out. The loop tells us about it three times:
    #
    #   _write      for each piece of the words, while the model writes
    #   _show_call  for each tool call, as soon as it has been carried out
    #   _show_step  when the step is complete
    #
    # With an output that can show words while they are written, the person
    # sees them first, then each tool as it is used. With an output that
    # cannot, the words are printed in ``_show_step``, after the tools.

    def _write(self, piece: str) -> None:
        """Show a piece of the assistant's words as it arrives."""

        self._words_written = True
        self._words_open = True
        if self.io.writing is not None:
            self.io.writing(piece)

    def _end_words(self) -> None:
        """Tell the output that the words being written are complete."""

        if self._words_open:
            self._words_open = False
            if self.io.written is not None:
                self.io.written()

    def _show_call(self, call: CallRecord) -> None:
        """Show one tool call, as soon as it has been carried out."""

        # A tool runs only after the model has finished writing.
        self._end_words()
        mark = "ok" if call.ok else "failed"
        self._quiet(f"  · {call.name} {_short_arguments(call.arguments)}  {mark}")
        if call.fault:
            # A bug in the program. The chat goes on, but the person must
            # see it to mend it: the traceback is shown whole, and it is kept
            # with the call in this chat's record.
            self.io.show(
                "A tool failed through a fault of the program (a bug). The assistant has been "
                "told, and the chat goes on. The traceback:"
            )
            self.io.show(call.fault)
            self.io.show(
                f"It is kept in this chat's record: semantic-agent run show {self.record.id} --full"
            )

    def _show_step(self, step: StepRecord) -> None:
        """Show the words of a step that is complete, unless they were shown while written."""

        if self._words_written:
            self._end_words()
        elif step.reply:
            self._reply(step.reply)
        self._words_written = False

    def _reply(self, text: str) -> None:
        """Print the assistant's words."""

        (self.io.reply or self.io.show)(text)

    def _quiet(self, text: str) -> None:
        """Print a minor line."""

        (self.io.quiet or self.io.show)(text)

    # ----- proposals: put to the person at once --------------------------------

    def _put_new_proposals(self) -> str:
        """Show each new proposal of this chat and ask whether to accept it.

        Only a whole word decides: yes, no or later (or their first letter,
        or just Enter for later). Anything else decides nothing. It is what
        the person wants to say or do next, so it is handed back.

        Returns:
            What the person typed instead of a decision, or "" if every
            question was answered with yes, no or later.
        """

        for proposal in ProposalStore(self.workspace.proposals_dir).all():
            if proposal.created_by != self.record.caller or proposal.id in self.asked:
                continue
            if proposal.status != "proposed":
                continue
            self.asked.add(proposal.id)

            self.io.show("")
            self.io.show(proposal_as_text(self.workspace, proposal))
            # Whatever is not a yes leaves the proposal written down as not
            # agreed to (see ``_ask_about``). That covers every way below in
            # which it can stay open: later, other words, a "Why not?" that
            # is left with Ctrl-C, a rejection that fails.
            answer = self._ask_about(
                (proposal.id,), f"Accept {proposal.id}? [y]es / [n]o / [l]ater: "
            ).strip()
            choice = answer.lower()  # "Yes" and "yes" are the same answer
            log.debug("asked whether to accept %s; the person answered '%s'", proposal.id, answer)
            if choice in _YES:
                self._accept(proposal.id)
            elif choice in _NO:
                try:
                    reason = self.io.ask("Why not? (optional, Enter to skip): ").strip()
                except KeyboardInterrupt:
                    # The question was left, so the proposal is not rejected:
                    # it stays open, and written down as not agreed to.
                    _log_a_question_left(proposal.id)
                    raise
                self._reject(proposal.id, reason)
            elif choice in _LATER:
                self.io.show(f"Left for later. Decide with /accept {proposal.id} or /reject.")
            else:
                # A sentence, or a command. The proposal stays open; the
                # proposals after it are asked about after the next turn.
                self.io.show(f"Left open. Decide with /accept {proposal.id} or /reject.")
                if not answer.startswith("/"):
                    # The words go to the assistant, which should know that
                    # they are not a decision. A command is for the program.
                    self._note(
                        f"The person has not decided on proposal {proposal.id}; it is still open."
                    )
                return answer
        return ""

    def _accept(self, proposal_id: str) -> None:
        """Accept a proposal, tell the person and, at the next message, the model."""

        try:
            accepted = accept_proposal(self.workspace, proposal_id, decided_by=self.person)
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            self._note(f"The person tried to accept {proposal_id}, but it failed: {error}")
            return
        self.io.show(f"Accepted {proposal_id}. Ontology '{accepted.ontology}' has changed.")
        self._refresh_endpoints(changed_ontology=accepted.ontology)
        self._note(
            f"The person accepted proposal {proposal_id}; ontology '{accepted.ontology}' has "
            "changed. Take blocks again before you rely on them."
        )

    def _reject(self, proposal_id: str, reason: str) -> None:
        """Reject a proposal, tell the person and, at the next message, the model."""

        try:
            reject_proposal(self.workspace, proposal_id, decided_by=self.person, reason=reason)
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        self.io.show(f"Rejected {proposal_id}. Nothing has changed.")
        self._refresh_endpoints()
        because = f" Their reason: {reason}" if reason else ""
        self._note(f"The person rejected proposal {proposal_id}.{because}")

    def _refresh_endpoints(self, changed_ontology: str | None = None) -> None:
        """Bring a running endpoint up to date after a decision. Quiet when none runs."""

        try:
            refresh_running_endpoints(self.workspace, changed_ontology)
        except SemanticAgentError as error:
            self.io.show(f"(The endpoint could not be updated: {error})")

    # ----- the debug mode: switched from inside the chat ----------------------

    def _debug(self, word: str) -> None:
        """Switch the debug mode on or off for the rest of the chat, or say how it stands.

        ``word`` is what follows /debug: nothing, "on", "all" or "off". The
        mode is the one of ``debug.py``, which ``semantic-agent --debug chat``
        switches on from the start; here it is switched while the chat runs.
        Its lines go to the log file only, never onto the chat's screen.
        The assistant is told nothing.
        """

        if word in ("on", "all"):
            detailed = word == "all"
            if debug.is_on():
                # Already on: only the level may change.
                debug.set_detailed(detailed)
            else:
                debug.start(["chat:", f"/debug {word}"], "chat", on_screen=False, detailed=detailed)
                debug.log_into(self.workspace.cache_dir, announce=False)
                log.debug(
                    "the debug mode was switched on in chat %s, which has %d step(s) so far",
                    self.record.id,
                    len(self.record.steps),
                )
            self._say_how_the_debug_mode_stands()
        elif word == "off":
            if not debug.is_on():
                self.io.show("The debug mode is not on.")
                return
            kept = debug.log_file()
            debug.end("the debug mode was switched off in the chat")
            if kept is None:
                self.io.show("The debug mode is off.")
            else:
                self.io.show(f"The debug mode is off. Its log is kept: {kept}")
        elif word == "":
            self._say_how_the_debug_mode_stands()
        else:
            self.io.show("Type /debug, /debug on, /debug all or /debug off.")

    def _say_how_the_debug_mode_stands(self) -> None:
        """Tell the person whether the debug mode is on, at which level, and where its log is."""

        if not debug.is_on():
            self.io.show(
                "The debug mode is off. /debug on writes down what the chat does; "
                "/debug all does so with every detail."
            )
            return

        if debug.is_detailed():
            level = "with every detail (/debug on gives the shorter account)"
        else:
            level = "at the less detailed level (/debug all gives every detail)"
        self.io.show(f"The debug mode is on, {level}.")
        path = debug.log_file()
        if path is None:
            self.io.show("Its log file could not be made; check that you may write to the project.")
        else:
            self.io.show(f"Its log: {path}")
            self.io.show(f"Follow it from a second terminal with: tail -f {path}")

    def _note(self, text: str) -> None:
        """Add a note for the model, sent in front of the person's next message."""

        self.owed.note(text)

    def _add_to_next_message(self, text: str) -> None:
        """Put ``text`` in front of the person's next message."""

        self.owed.add(text)

    # ----- the person's commands ------------------------------------------------

    def _command(self, line: str) -> bool:
        """Carry out a line that starts with "/". Returns False for /quit."""

        word, _, rest = line[1:].partition(" ")
        rest = rest.strip()

        if word in ("quit", "exit", "q"):
            return False

        # Deciding and looking.
        if word == "help":
            self.io.show(HELP)
        elif word == "proposals":
            self._list_proposals()
        elif word == "history":
            self._history()
        elif word == "check":
            self._check()
        elif word == "status":
            self._status()
        elif word == "show" and rest:
            self._show(rest)
        elif word == "accept" and rest:
            self._accept(rest)
        elif word == "reject" and rest:
            proposal_id, _, reason = rest.partition(" ")
            self._reject(proposal_id, reason.strip())
        elif word == "verify" and rest:
            self._verify(rest)
        elif word == "unverify" and rest:
            self._unverify(rest)
        elif word == "cost":
            self._cost()

        # Settings.
        elif word == "model":
            if rest:
                self._use_model(rest)
            else:
                self._list_models()
        elif word == "effort":
            if rest:
                self._set_effort(rest)
            else:
                self._show_effort()
        elif word == "steps" and rest:
            self._set_steps(rest)
        elif word == "auto-memory":
            self._set_auto_memory(rest)
        elif word == "mode":
            self._set_mode(rest)
        elif word == "config":
            self._show_config()
        elif word == "save":
            self._save_settings(rest)

        # The debug mode.
        elif word == "debug":
            self._debug(rest)

        # The conversation.
        elif word == "file" and rest:
            self._attach(rest)
        elif word == "clear":
            kept = self.close()
            was_in_auto_mode = self._back_to_manual_mode()
            self._begin()
            was_kept = f" The earlier one is kept as {kept.id}." if kept is not None else ""
            self.io.show(f"Started a fresh conversation.{was_kept}{was_in_auto_mode}")
        elif word == "resume":
            if rest:
                self._resume(rest)
            else:
                self._list_chats()
        elif word in _NEED_SOMETHING:
            # One of the chat's own commands, typed without what it needs.
            # (With it, one of the branches above has taken the line.)
            self.io.show(_how_it_is_typed(word))
        else:
            # Not one of the chat's own words: a command of the terminal, perhaps.
            self._terminal_command(line)
        return True

    def _terminal_command(self, line: str) -> None:
        """Run the terminal command typed after "/", if the words name one.

        ``/block list`` is ``semantic-agent block list``, run for the
        chat's project. What the command prints is shown; an error is shown
        as the command shows it, and the chat goes on.

        Afterwards the project is read again, so that the chat does not go
        on with a state the command has changed (a new ontology, other
        settings). And if the command may have changed something, the
        assistant is told at the person's next message, as it is told after
        /accept: which command, and the first line it printed.
        """

        # Split the line into words as a terminal does: quotes hold several
        # words together, as in /tool run NAME --args '{"a": "b c"}'.
        try:
            words = shlex.split(line[1:])
        except ValueError as error:  # for example a quote that is never closed
            self.io.show(f"Error: {line} cannot be read as a command: {error}")
            return

        ran = None
        if self.run_command is not None and words:
            ran = self.run_command(words, self.workspace.root, self.person, self.io.show)
        if ran is None:
            self.io.show(f"Not a command I know: {line}. Type /help.")
            return
        log.debug(
            "the terminal command '%s' was run in the chat; exit status %d", ran.name, ran.status
        )

        # The command may have changed the project (a new ontology, other
        # settings): the chat does not go on with what it had.
        if not self._read_the_project_again():
            return

        # Tell the assistant, unless the command failed or only looked.
        if ran.status == 0 and not ran.only_looked:
            answered = f"It answered: {ran.first_line}" if ran.first_line else "It printed nothing."
            self._note(f"The person ran the command '{line[1:].strip()}'. {answered}")

    def _read_the_project_again(self) -> bool:
        """Load the project anew, and hand it to the tools. Returns False if that failed.

        Done after something may have changed what the project declares: a
        terminal command typed after "/", or a tool that adds an ontology.
        If the project cannot be read now, the error is shown and the chat
        keeps what it had; the next command or message says so again.
        """

        try:
            self.workspace = self.workspace.loaded_again()
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return False
        self.context = self._context_for_the_tools()
        return True

    # -- deciding and looking --

    def _list_proposals(self) -> None:
        waiting = [
            proposal
            for proposal in ProposalStore(self.workspace.proposals_dir).all()
            if proposal.status == "proposed"
        ]
        for proposal in waiting:
            self.io.show(f"  {proposal.id}  {proposal.ontology}  {proposal.kind}  {proposal.note}")
        if not waiting:
            self.io.show("No proposals are waiting.")

    def _history(self) -> None:
        """Print every accepted and rejected proposal, oldest first.

        The same text as the command ``proposal history`` prints.
        """

        try:
            decisions = read_change_log(self.workspace.change_log)
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        self.io.show(history_as_text(decisions))

    def _check(self) -> None:
        """Print whether every ontology's files say what the project's records say.

        The same lines as the command ``check`` prints. It only looks:
        nothing is changed, and the assistant is told nothing.
        """

        text, problem = check_as_text(self.workspace)
        self.io.show(text)
        if problem is not None:
            # The command prints this sentence as an error; so does the chat.
            self.io.show(f"Error: {problem}")

    def _status(self) -> None:
        """Print the project, its ontologies and its endpoints.

        The same lines as the command ``status`` prints. It only looks:
        the assistant is told nothing.
        """

        text, problem = status_as_text(self.workspace)
        self.io.show(text)
        if problem is not None:
            # A missing ontology file: the sentence says how to put it right.
            self.io.show(f"Error: {problem}")

    def _show(self, identifier: str) -> None:
        try:
            if identifier.startswith("p-"):
                proposal = ProposalStore(self.workspace.proposals_dir).get(identifier)
                self.io.show(proposal_as_text(self.workspace, proposal))
            else:
                block_id, _, version = identifier.partition("@")
                block = BlockStore(self.workspace.blocks_dir).get(block_id)
                shown = block.version(version) if version else block.latest
                self.io.show(block_as_text(block, shown))
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")

    def _verify(self, block_ref: str) -> None:
        try:
            # One program changes a project at a time (see lock.py).
            with project_lock(self.workspace.space):
                block, version = verify_block(
                    BlockStore(self.workspace.blocks_dir), block_ref, by=self.person
                )
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        self.io.show(f"Verified {block.id}@{version.version}; it is kept in long-term memory.")
        self._refresh_endpoints()
        self._note(f"The person verified block {block.id}@{version.version}.")

    def _unverify(self, block_ref: str) -> None:
        """Take a verified version of a block out of long-term memory again.

        The opposite of ``_verify``. The block itself stays; it goes back
        to being working material.
        """

        try:
            # One program changes a project at a time (see lock.py).
            with project_lock(self.workspace.space):
                block, version = unverify_block(BlockStore(self.workspace.blocks_dir), block_ref)
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        self.io.show(
            f"No longer verified: {block.id}@{version.version}; it is working material again."
        )
        # A running endpoint drops the version at once.
        self._refresh_endpoints()
        # The model is told, as it is told about a verification.
        self._note(
            f"The person took block {block.id}@{version.version} out of long-term memory; "
            "it is no longer verified."
        )

    def _cost(self) -> None:
        # The count is the one the assistant's tool show_cost gives (see
        # agents/record.py); the advice after it is for the person.
        self.io.show(f"{cost_as_text(self.record)}; /clear starts afresh.")

    # -- settings --

    def _list_models(self) -> None:
        """Print the models that can be used, with the one in use marked."""

        settings = self.workspace.settings
        # A copy, because one entry is replaced on the next line.
        models = dict(settings.models)
        if self.model_name is not None and self.config is not None:
            models[self.model_name] = self.config  # as it is now, a changed effort included
            self.io.show("Models (the one in use is marked with *):")
        else:
            self.io.show("Models (none is chosen yet):")
        listed_more = ""  # the name of a model for which other models were listed
        for name in sorted(models):
            mark = "*" if name == self.model_name else " "
            # Where the model is declared: "system", "project" or "built in".
            origin = settings.origins.get(f"models.{name}", "")
            self.io.show(f"  {mark} {name:<10} {describe_model(models[name])}  [{origin}]")
            # The other models that can be had the same way, if that is
            # known: whoever offers them is asked (see ``names_offered``).
            others = [other for other in names_offered(models[name]) if other != models[name].model]
            if others:
                # A service may list a hundred models; the first few say enough.
                shown = ", ".join(others[:MOST_NAMES])
                if len(others) > MOST_NAMES:
                    shown += f", and {len(others) - MOST_NAMES} more"
                self.io.show(f"      also: {shown}")
                listed_more = listed_more or name
        for line in self.left_out_lines():
            self.io.show(line)
        if self.config is None:
            self.io.show("Choose one: /model NAME.")
        else:
            self.io.show("Go on with another one: /model NAME.")
        if listed_more:
            self.io.show(f"Use one listed after 'also' with: /model {listed_more} MODEL-ID")
        if self.config is not None and len(settings.chosen_from()) == 1:
            # No settings file declares a second model: say where and how
            # one is added. (The models of the two programs are built in.)
            self.io.show("To add a model, for example a vLLM server, put these lines")
            self.io.show("into one of the files below and start the chat again:")
            self.io.show("")
            self.io.show("  [models.local]")
            self.io.show('  provider = "openai-compatible"')
            self.io.show('  base_url = "http://localhost:8000/v1"')
            self.io.show('  model = "the-name-the-server-uses"')
            self.io.show("")
        self._list_plan_models()
        # Full paths, so that the files can be found.
        if self.workspace.uses_system:
            self.io.show(f"Models for all your work:     {system_models_path()}")
        else:
            self.io.show("Models for all your work:     not used (system_workspace = false)")
        self.io.show(f"Models for this workspace:    {self.workspace.models_file.resolve()}")

    def _list_plan_models(self) -> None:
        """Print the other models of the person's ChatGPT plan, if they are signed in.

        A ChatGPT plan offers several models. The settings name one of them;
        the chat can go on with another (see ``_plan_model``). Somebody who
        is not signed in sees nothing here, and nothing is sent.
        """

        try:
            offered = plan_models()
        except SemanticAgentError as error:
            self.io.show(f"The models of your ChatGPT plan could not be listed: {error}")
            return
        if not offered:
            return

        # Leave out the plan's model this chat is using now, if it is using one.
        if self.config is not None and self.config.provider == "chatgpt":
            in_use = self.config.model
            others = [model_id for model_id, _label in offered if model_id != in_use]
            self.io.show(f"Your ChatGPT plan also offers: {', '.join(others)}")
        else:
            others = [model_id for model_id, _label in offered]
            self.io.show(f"Your ChatGPT plan offers: {', '.join(others)}")
        if others:
            self.io.show(f"Use one with: /model {self._plan_model_name()} {others[0]}")

    def _plan_model_name(self) -> str:
        """Return the name under which the settings declare a ChatGPT plan model.

        Usually that is "chatgpt", the name sign-in gives it. If the settings
        declare none, that name is used too.
        """

        models = self.workspace.settings.models
        for name in sorted(models):
            if models[name].provider == "chatgpt":
                return name
        return PLAN_MODEL_NAME

    def _use_model(self, rest: str) -> None:
        """Go on with another model. It is given the conversation so far.

        In a chat that started without a model, this is how the person
        chooses one.

        ``rest`` is what followed "/model": the name of a model in the
        settings, and optionally the ID of another model that is reached
        the same way (another model of the ChatGPT plan, of the ``codex``
        program, of the same server).
        """

        name, _, model_id = rest.partition(" ")
        model_id = model_id.strip()
        try:
            if model_id:
                config = self._other_model(name, model_id)
            else:
                name, config = self.workspace.model(name)
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        first_choice = self.config is None  # looked at before the switch changes it
        if not self._switch(name, config):
            return
        if self.record.steps:
            # Something was said before, by another model or before any was
            # chosen. The new model is handed that as a record; tell it so.
            # (prompts/chat.md says that such a note may come.)
            self._note(
                "The person changed the model. What was said and done so far is handed "
                "to you as it was recorded; go on from there."
            )
        if first_choice:
            self.io.show(
                f"Now using '{name}': {describe_model(config)}. "
                "/save keeps it as your model for next time."
            )
        else:
            self.io.show(
                f"Now using '{name}': {describe_model(config)}. "
                "It has been given the conversation so far."
            )
        judges = self.who_else_judges()
        if judges:
            self.io.show(judges)
        # A model whose key is not in the shell: said here as at the start of a chat.
        no_key = self.no_key_line()
        if no_key is not None:
            self.io.show(no_key)

    def _other_model(self, name: str, model_id: str) -> ModelConfig:
        """Return the settings for the model ``name`` with another model ID.

        ``name`` is a model of the settings; the result is reached the same
        way and differs only in the model that is asked for. The change is
        for this chat; /save keeps it.

        For a ChatGPT plan the ID is checked against what the plan offers
        (see ``_plan_model``). For every other model it is taken as it is
        written: whoever is asked for the model says whether it exists,
        when the first message is sent.

        Raises:
            SemanticAgentError: if there is no model ``name``, or the plan
                does not offer the model.
        """

        declared = self.workspace.settings.models.get(name)
        if name == PLAN_MODEL_NAME and declared is None:
            return self._plan_model(name, model_id)
        if declared is not None and declared.provider == "chatgpt":
            return self._plan_model(name, model_id)
        # Any other model; if there is none of that name, the workspace
        # says so, with its list.
        name, declared = self.workspace.model(name)
        # `model_copy(update=...)` makes a copy with one setting replaced.
        return declared.model_copy(update={"model": model_id})

    def _plan_model(self, name: str, model_id: str) -> ModelConfig:
        """Return the settings for another model of the person's ChatGPT plan.

        ``name`` is a ChatGPT plan model of the settings (or "chatgpt", if
        the settings declare none), and ``model_id`` a model the plan offers.

        Raises:
            SemanticAgentError: if nobody is signed in, or the plan does
                not offer the model.
        """

        declared = self.workspace.settings.models.get(name)

        # Ask OpenAI what the plan offers, and check the ID against it.
        offered = [offered_id for offered_id, _label in plan_models()]
        if not offered:
            msg = "nobody is signed in with ChatGPT; run 'semantic-agent chatgpt login' first"
            raise ProviderError(msg)
        if model_id not in offered:
            msg = f"your ChatGPT plan does not offer '{model_id}'. It offers: {', '.join(offered)}"
            raise ProviderError(msg)

        if declared is None:
            return ModelConfig(provider="chatgpt", model=model_id)
        # `model_copy(update=...)` makes a copy with one setting replaced.
        return declared.model_copy(update={"model": model_id})

    def _set_effort(self, level: str) -> None:
        """Set how hard the model thinks, for the rest of the chat."""

        if self.model_name is None or self.config is None:
            self.io.show(self.how_to_choose_a_model())
            return
        if level == "off":
            # No level at all: nothing is sent, and a program is handed
            # none. (Not the same as the level "none", which is sent.) A
            # model that never had a level is left as it is.
            if self.config.effort is not None:
                config = self.config.model_copy(update={"effort": None})
                if not self._switch(self.model_name, config):
                    return
            self.io.show(
                "Effort is no longer set: the model's own default holds. "
                "/save keeps it for next time."
            )
            return
        # The levels this model takes (see ``ModelConfig.efforts``).
        levels = self.config.efforts
        if not levels:
            self.io.show("Effort cannot be set for a model of a ChatGPT plan.")
            return
        if level not in levels:
            self.io.show(f"Effort is one of: {', '.join(levels)}.")
            return
        # `model_copy(update=...)` makes a copy with one setting replaced.
        config = self.config.model_copy(update={"effort": level})
        if self._switch(self.model_name, config):
            self.io.show(f"Effort is now {level}. /save keeps it for next time.")

    def _switch(self, name: str, config: ModelConfig) -> bool:
        """Go on with the model ``config`` describes. Returns False if that failed.

        The conversation so far is rebuilt from the record and handed to
        the new provider, so the model sees everything said and done. That
        includes tool calls whose answers the model before never received:
        the new model is handed them as made, and gets their answers.
        """

        try:
            provider = self.make_provider(config)
            conversation = provider.start(self.instructions, self.specs, history_of(self.record))
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")  # the chat goes on as it was
            return False

        # The rebuilt conversation holds the tool calls of the last reply as
        # the record has them, so the answers that are owed are taken from
        # the record as well. They go to the new model with the next message.
        self.owed.take_over(answers_owed(self.record))
        self.model_name, self.config = name, config
        self.provider, self.conversation = provider, conversation
        self.record.model = config.model
        log.debug(
            "the chat goes on with the model '%s' (%s); the %d step(s) so far are handed to it",
            name,
            config.model,
            len(self.record.steps),
        )
        return True

    def _set_steps(self, text: str) -> None:
        """Set how many steps the assistant may take per turn."""

        # Only the plain digits 0 to 9 make a number here. Python's
        # ``isdigit`` alone also says yes to characters such as "²", from
        # which ``int`` cannot make a number.
        is_a_number = text.isascii() and text.isdigit()
        if not is_a_number or not 1 <= int(text) <= 500:
            self.io.show("Give a number of steps between 1 and 500, such as /steps 40.")
            return
        self.limits = Limits(max_steps=int(text), max_seconds=self.limits.max_seconds)
        self.io.show(f"The assistant may now take {text} steps per turn.")

    def _set_auto_memory(self, word: str) -> None:
        """Switch auto memory on or off, or say how it stands.

        Only the person can: a line that starts with "/" is theirs, and the
        assistant has no tool for it. What changes is what the assistant is
        told about when it may verify a block by itself. In manual mode
        that means when it may ask: the question to the person stays, and
        nothing is verified without their yes. In auto mode a block is
        verified at the assistant's judgement, so it means when it does so.
        """

        if word == "":
            self.io.show(self._auto_memory_in_words() + self._how_to_change_auto_memory())
            return
        if word not in ("on", "off"):
            self.io.show("Type /auto-memory on, or /auto-memory off.")
            return

        switched_on = word == "on"
        if switched_on == self.auto_memory:
            self.io.show(f"Auto memory is {word} already.")
            return
        self.auto_memory = switched_on
        # The tools are told too: a note that is written from now on ends
        # with what holds now (see ``tools/block_tools.py``).
        self.context = self._context_for_the_tools()
        self.io.show(self._auto_memory_in_words(changed=True) + " /save keeps it for next time.")
        told = _AUTO_MEMORY_IS_ON if switched_on else _AUTO_MEMORY_IS_OFF
        if self._verifies_without_asking():
            # What holds in auto mode is said last, so that it is what the
            # model read last.
            told += _VERIFIED_WITHOUT_A_QUESTION
        self._note(f"The user switched auto memory {word}. {told}")

    def _auto_memory_in_words(self, *, changed: bool = False) -> str:
        """Say to the person how auto memory stands, and what that means in the chat's mode."""

        now = "now " if changed else ""
        state = "on" if self.auto_memory else "off"
        if self._verifies_without_asking():
            when = "whenever it finds one worth it" if self.auto_memory else "only when you say so"
            return (
                f"Auto memory is {now}{state}, and the chat is in auto mode: the assistant "
                f"verifies a block itself, without asking you, {when}."
            )
        if self.auto_memory:
            return (
                f"Auto memory is {now}on: the assistant may ask to verify a block whenever it "
                "finds one worth it. You are asked each time."
            )
        return (
            f"Auto memory is {now}off: the assistant asks to verify a block only when you "
            "have said so."
        )

    def _how_to_change_auto_memory(self) -> str:
        """Return the sentence that follows the state of auto memory: how to switch it."""

        if self.auto_memory:
            return " /auto-memory off ends that."
        if self._verifies_without_asking():
            return " /auto-memory on lets it verify whenever it finds a block worth it."
        return " /auto-memory on lets it ask whenever it finds a block worth it."

    def _verifies_without_asking(self) -> bool:
        """Say whether the assistant verifies a block at its own judgement: so in auto mode."""

        return self.mode == "auto" and "verify_block" in self._tools_of_the_level("judge", "auto")

    def _set_mode(self, word: str) -> None:
        """Switch the chat to auto mode or back to manual mode, or say which it is in.

        Only the person can: a line that starts with "/" is theirs, and the
        assistant has no tool for it. In auto mode the assistant runs, at
        its own judgement and without a question, most of the tools that it
        asks about in manual mode (``tools/levels.py``; how the judgement is
        given and acted on: ``tools/registry.py``).

        Three things change with the mode. The tools are run by its levels.
        The model is shown the judged tools with the two arguments of a
        judgement, or without them again; for that the conversation is
        handed to the provider anew, with everything said so far, as when
        the model is changed. And the assistant is told, in a note.

        The mode is not kept: every chat starts in manual mode, and /save
        does not save it.
        """

        if not self._is_a_chat():
            self.io.show("There is no mode to choose here.")
            return
        if word == "":
            self.io.show(self.the_mode_in_words())
            return
        if word not in ("auto", "manual"):
            self.io.show("Type /mode auto, or /mode manual.")
            return
        if word == self.mode:
            self.io.show(f"The chat is in {word} mode already.")
            return

        # (`word` is one of the two modes now; mypy is told so.)
        mode: Mode = "auto" if word == "auto" else "manual"
        specs = self._specs_in(mode)
        if self.provider is not None and self.conversation is not None:
            try:
                conversation = self.provider.start(
                    self.instructions, specs, history_of(self.record)
                )
            except SemanticAgentError as error:
                self.io.show(f"Error: {error}")  # the chat goes on in the mode it was in
                return
            self.conversation = conversation
            # The conversation was built from the record, so the answers
            # that are owed are taken from it as well (as in ``_switch``).
            self.owed.take_over(answers_owed(self.record))

        self.mode, self.specs = mode, specs
        self.context = self._context_for_the_tools()
        self._record_the_mode(mode)
        log.debug("chat %s is now in %s mode, chosen with /mode", self.record.id, mode)
        self.io.show(self.the_mode_in_words(changed=True))
        if mode == "auto":
            self._note(f"The user switched auto mode on. {self._about_auto_mode()}")
        else:
            self._note(f"The user switched auto mode off. {_AUTO_MODE_IS_OFF}")

    def the_mode_in_words(self, *, changed: bool = False) -> str:
        """Say to the person which mode the chat is in, and what that means for them."""

        now = "now " if changed else ""
        if self.mode != "auto":
            again = " again" if changed else ""
            return (
                f"The chat is {now}in manual mode{again}: you are asked before the assistant "
                "accepts or rejects a proposal, verifies a block, changes a file, or does "
                "anything else that decides or reaches outside the project. /mode auto lets "
                "it do most of that at its own judgement."
            )
        judged = self._tools_of_the_level("judge", "auto")
        if not judged:
            return (
                f"The chat is {now}in auto mode, which changes nothing here: the settings of "
                "this project leave no tool to the assistant's judgement. /mode manual ends it."
            )
        # What is still the person's: a proposal from elsewhere, where the
        # assistant decides on proposals at all, and the tools that ask.
        still = []
        if "accept_proposal" in judged or "reject_proposal" in judged:
            still.append("about a proposal that was not made in this chat")
        still.append("about anything you were asked before in it and did not say yes to")
        asked = self._tools_of_the_level("ask", "auto")
        if asked:
            still.append("before each of: " + ", ".join(asked))
        # ("a, b, and c"; with two parts "a, and b".)
        still_asked = f"You are still asked {', '.join(still[:-1])}, and {still[-1]}. "
        return (
            f"The chat is {now}in auto mode. The assistant runs these at its own judgement, "
            f"without asking you: {', '.join(judged)}. Each is shown with its reason as it "
            "happens, and recorded as done by the assistant in auto mode. "
            f"{still_asked}/mode manual ends it. Auto mode is not kept: the next chat starts "
            "in manual mode."
        )

    def _back_to_manual_mode(self) -> str:
        """Put the chat into manual mode for a conversation that begins or is reopened.

        Every conversation starts in manual mode: auto mode is chosen for
        one conversation, by the person, and not carried into the next.

        Returns:
            A sentence that says so, to follow what the person is told; ""
            if the chat was in manual mode anyway.
        """

        if self.mode != "auto":
            return ""
        self.mode = "manual"
        self.specs = self._specs_in("manual")
        log.debug("the chat is in manual mode again: a conversation begins or is reopened")
        return " It is in manual mode, as every conversation is at its start; /mode auto switches."

    def _model_lines(self) -> list[str]:
        """Return the lines that say which model is in use, its provider and its effort.

        Both ``/config`` and ``/effort`` begin with them, so that the two
        say the same thing in the same words::

              model:      openai: gpt-4o, at OpenAI
              provider:   openai
              effort:     high

        A chat without a model yet has one line, which says how to choose one.
        """

        if self.model_name is None or self.config is None:
            return ["  model:      none chosen yet; choose one with /model NAME"]
        config = self.config
        if not config.efforts:
            effort = "cannot be set for a model of a ChatGPT plan"
        elif config.effort is None:
            effort = "not set (the model's own default holds)"
        else:
            effort = config.effort
        return [
            # (`location` shows a password in an address as "***".)
            f"  model:      {self.model_name}: {config.model}, at {config.location}",
            f"  provider:   {config.provider}",
            f"  effort:     {effort}",
        ]

    def _show_effort(self) -> None:
        """Print the model in use, its effort, and the levels it can be set to.

        The levels are those of the kind of model (see
        ``ModelConfig.efforts``): the tool keeps no list for each model,
        and says so.
        """

        for line in self._model_lines():
            self.io.show(line)
        if self.config is None or not self.config.efforts:
            return  # no model yet, or one that has no such setting
        levels = ", ".join(self.config.efforts)
        self.io.show(f"  levels:     {levels} (not every model takes every level)")
        self.io.show("Type /effort LEVEL to set one, or /effort off to take it off.")

    def _show_config(self) -> None:
        """Print the settings in use."""

        for line in self._model_lines():
            self.io.show(line)
        if self.config is not None:
            if self.config.provider == "anthropic":
                state = "on" if self.config.fallback else "off"
                self.io.show(
                    f"  fallback:   {state} (another Claude model answers a declined request)"
                )
            limit = self.config.max_tokens or "the usual"
            self.io.show(f"  max tokens: {limit} per reply")
        self.io.show(
            f"  limits:     {self.limits.max_steps} steps and "
            f"{self.limits.max_seconds:g} seconds per turn"
        )
        if self.auto_memory:
            how = "on (the assistant may ask to verify a block whenever it finds one worth it)"
        else:
            how = "off (the assistant asks to verify a block only when you say so)"
        self.io.show(f"  auto memory: {how}")
        if self._is_a_chat():
            self.io.show(f"  mode:       {self.mode} (/mode says what that means)")
        self.io.show(f"  you:        {self.person} (written into what you accept and verify)")
        ontologies = ", ".join(sorted(self.workspace.config.ontologies)) or "none"
        self.io.show(f"  ontologies: {ontologies}")
        kept = self.record.id if self.record.steps else "not kept yet"
        self.io.show(f"  this chat:  {kept}")

    def _save_settings(self, where: str) -> None:
        """Keep the model, effort and steps as the defaults for next time.

        ``where`` is what followed "/save": nothing, for the system settings
        file (all your work); or "project", for this workspace's manifest.
        In a project that has turned the system workspace off, both mean
        the manifest: such a project keeps everything itself.
        """

        if where not in ("", "project"):
            self.io.show(
                "Type /save to keep the settings for all your work, "
                "or /save project for this workspace only."
            )
            return
        if self.model_name is None or self.config is None:
            self.io.show(f"There is no model to keep yet. {self.how_to_choose_a_model()}")
            return
        if not self.workspace.uses_system:
            where = "project"

        try:
            # First read what the file declares under this model's name now.
            # Saving writes the model in use over it, whole; if that was
            # another model, the person is told below. The file is read
            # afresh: it may have changed since the chat was opened.
            declared_before: ModelConfig | None
            if where == "project":
                manifest_now = Workspace.load(self.workspace.root).config
                declared_before = manifest_now.models.get(self.model_name)
                save_settings(
                    self.workspace,
                    model_name=self.model_name,
                    model=self.config,
                    max_steps=self.limits.max_steps,
                    auto_memory=self.auto_memory,
                )
                saved_to = self.workspace.manifest.resolve()
            else:
                declared_before = load_system_config().models.get(self.model_name)
                saved_to = save_system_settings(
                    model_name=self.model_name,
                    model=self.config,
                    max_steps=self.limits.max_steps,
                    auto_memory=self.auto_memory,
                )
            # Read both files again, so that the session sees what it wrote.
            self.workspace = self.workspace.loaded_again()
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        self.context = self._context_for_the_tools()
        self.io.show(
            f"Saved to {saved_to}: model '{self.model_name}', "
            f"{self.limits.max_steps} steps per turn, "
            f"auto memory {'on' if self.auto_memory else 'off'}."
        )

        # The table of this name in the file may have been another model:
        # the same name can be declared in the system's models file and in a
        # project's, as two different models. Say what was written over.
        # (`location` shows a password in an address as "***".)
        if declared_before is not None and _is_another_model(declared_before, self.config):
            self.io.show(
                f"This replaced the model '{self.model_name}' that the file declared before: "
                f"{declared_before.provider}, {declared_before.model}, "
                f"at {declared_before.location}."
            )

        # What a manifest says wins over the system settings file. If this
        # workspace's manifest says something else than what was just saved,
        # the person should know that it still counts here.
        settings = self.workspace.settings
        differs = []
        if settings.agents.model != self.model_name:
            differs.append("the model")
        if settings.agents.max_steps != self.limits.max_steps:
            differs.append("the steps")
        if settings.agents.auto_memory != self.auto_memory:
            differs.append("auto memory")
        if settings.models.get(self.model_name) != self.config:
            differs.append(f"the settings of '{self.model_name}'")
        if differs:
            self.io.show(
                f"This workspace's manifest sets {' and '.join(differs)} itself, "
                "and that is what counts here. /save project changes it."
            )

    # -- the conversation --

    def _attach(self, path_text: str) -> None:
        """Attach a file's text to the person's next message."""

        path = Path(path_text).expanduser()
        try:
            characters = self.attach_file(path)
        except ChatError as error:
            self.io.show(f"Error: {error}")
            return
        self.io.show(
            f"Attached {path.name} ({characters} characters). It goes with your next message."
        )

    def attach_file(self, path: Path) -> int:
        """Put the text of a file in front of the next message. Returns how many characters.

        Raises:
            ChatError: if the file cannot be read, is not text, or is too long.
        """

        # The file is read and checked by the function that the assistant's
        # tools use too (files.py), so that all take the same files. The
        # list of files that are never read for a model does not hold
        # here: what the person attaches themselves is their decision.
        try:
            text = text_of(path, done="attached")
        except FileError as error:
            raise ChatError(str(error)) from error

        # The text goes on as it is: a space or a tab at its end may be
        # part of what it says (the empty last column of a table's last
        # row). Only a line break is added if the file ends without one, so
        # that the line about the file's end stands on its own.
        ends_its_last_line = text.endswith("\n") or not text
        line_break = "" if ends_its_last_line else "\n"
        # Only the file's name is passed on, not where it is on this machine.
        self._add_to_next_message(
            f"[The person attached the file '{path.name}'. Its content:]\n"
            f"{text}{line_break}[End of the file '{path.name}'.]"
        )
        return len(text)

    def _list_chats(self) -> None:
        """Print the earlier chats of the workspace, the one used last first.

        The date of a line is the one the order goes by (see ``_last_used``).
        """

        chats = [run for run in self.store.all() if run.kind == "chat" and run.steps]
        chats.sort(key=_last_used, reverse=True)
        for run in chats[:15]:
            day = _last_used(run).strftime("%Y-%m-%d %H:%M")
            first = next((_words_of_the_person(step) for step in run.steps), "")
            current = "  (this chat)" if run.id == self.record.id else ""
            self.io.show(
                f"  {run.id}  {day}  {len(run.steps):>3} steps  {_one_line(first)}{current}"
            )
        if not chats:
            self.io.show("No earlier chats in this workspace.")
        else:
            self.io.show("Reopen one with /resume ID.")

    def _resume(self, run_id: str) -> None:
        """Close this chat and reopen an earlier one."""

        if run_id == self.record.id:
            self.io.show("That is the chat you are in.")
            return
        try:
            earlier = self.store.get(run_id)
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        if earlier.kind != "chat":
            self.io.show(f"{run_id} is a run of the agent '{earlier.agent}', not a chat.")
            return

        kept = self.close()
        was_in_auto_mode = self._back_to_manual_mode()
        self._begin(earlier)
        was_kept = f" The chat you were in is kept as {kept.id}." if kept is not None else ""
        self.io.show(f"Reopened {earlier.id}.{was_kept}{was_in_auto_mode}")
        self.show_recent()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def latest_chat(workspace: Workspace) -> Run | None:
    """Return the chat of a workspace that was used last and has something in it, or None.

    It is the one ``--continue`` goes on with: not the chat that was
    started last, because an older one may have been reopened since.
    """

    chats = [run for run in RunStore(workspace.runs_dir).all() if run.kind == "chat" and run.steps]
    return max(chats, key=_last_used) if chats else None


def _last_used(chat: Run) -> datetime:
    """Return when a chat was used last: when it was closed last.

    A chat that was never closed (the program was killed, or the chat is
    open at this moment) counts by when it was started.
    """

    return chat.ended_at or chat.started_at


def _log_a_question_left(subject: str) -> None:
    """Write into the debug log that the person left a question about ``subject`` with Ctrl-C."""

    log.debug(
        "the question about %s was left with Ctrl-C: no yes was given, "
        "so it stays written down as not agreed to",
        subject,
    )


def _words_of_the_person(step: StepRecord) -> str:
    """Return what the person typed in a step, or "" if the step sent only tool answers."""

    if step.person:
        return step.person
    # Records made before `person` was kept: the person's words were the
    # last line of what was sent.
    return step.sent.splitlines()[-1] if step.sent else ""


def _is_another_model(first: ModelConfig, second: ModelConfig) -> bool:
    """Return True if two tables declare different models.

    A model is another one if its provider, its address or its model ID
    differs. The same model with another effort, or another length of reply,
    is still the same model.
    """

    return (first.provider, first.base_url, first.model) != (
        second.provider,
        second.base_url,
        second.model,
    )


def _short_arguments(arguments: dict[str, object]) -> str:
    """Write a tool call's arguments in one short line."""

    parts = [f"{key}={value!r}" for key, value in arguments.items()]
    return _one_line(" ".join(parts), 80)


def _one_line(text: str, limit: int = 60) -> str:
    """Squeeze ``text`` onto one line and shorten it to ``limit`` characters."""

    squeezed = " ".join(text.split())
    return squeezed if len(squeezed) <= limit else squeezed[: limit - 1] + "…"
