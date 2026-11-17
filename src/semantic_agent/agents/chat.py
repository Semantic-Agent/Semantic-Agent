"""A chat: a person and a model, talking about the workspace's ontologies.

A chat is made of the same turns as a run (``take_turn`` in ``loop.py``):
one message goes to the model, the model uses tools as long as it needs,
and the turn ends when it answers in words. The difference is who drives:
in a run the program does, in a chat the person does.

What a chat adds
----------------
* **Lines that start with "/" are for the program**, not the model:
  /accept, /reject, /verify, /show, /proposals, /cost, /clear, /help, /quit.
  This is how deciding stays with the person: the model has no tool that
  accepts a proposal or verifies a block.
* **Proposals are put to the person at once.** After every turn, each new
  proposal the model made is shown, with the question "accept this?"
  (yes / no / later).
* **The model is told what the person decided**, in a short note in front of
  their next message, so that it knows when an ontology has changed.
* **Ctrl-C stops the turn, not the chat.** So does a model that cannot be
  reached. Whatever the model was still owed (answers to its tool calls)
  goes with the person's next message, so the conversation can always go on.
* **A chat is kept as a record** in ``runs/``, like a run, from its first
  reply on. A chat in which the model never replied leaves no record.

The session talks to the terminal only through two functions it is given,
``show`` (print text) and ``ask`` (print a question, return the answer).
That is how the tests drive a whole conversation without a terminal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.agents.context import briefing, instructions_for
from semantic_agent.agents.loop import Limits, take_turn
from semantic_agent.agents.provider import ToolAnswer, ToolSpec
from semantic_agent.agents.record import RunStore, new_run
from semantic_agent.blocks import BlockStore, block_as_text, verify_block
from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory import refresh_running_endpoints
from semantic_agent.proposals import (
    ProposalStore,
    accept_proposal,
    proposal_as_text,
    reject_proposal,
)
from semantic_agent.tools import ToolContext, ToolRegistry

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable

    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.provider import Conversation, Provider
    from semantic_agent.agents.record import Run, StepRecord
    from semantic_agent.workspace import Workspace

HELP = """\
Type a message to talk with the assistant. Lines that start with / are for the program:

  /proposals             the proposals waiting for a decision
  /show ID               print a proposal (p-...) or a block (b-...)
  /accept ID             accept a proposal: the ontology changes
  /reject ID [reason]    reject a proposal
  /verify ID             keep a block in long-term memory
  /cost                  tokens used so far in this chat
  /clear                 start a fresh conversation
  /help                  this text
  /quit                  end the chat (Ctrl-D does the same)

Ctrl-C stops the assistant's current turn; the chat goes on."""


@dataclass
class ChatIO:
    """How the session reaches the person."""

    show: Callable[[str], None]  # print text
    ask: Callable[[str], str]  # print a question, return what the person typed


class ChatSession:
    """One chat between a person and the assistant."""

    def __init__(
        self,
        workspace: Workspace,
        agent: Agent,
        provider: Provider,
        registry: ToolRegistry,
        io: ChatIO,
        *,
        person: str,
        limits: Limits | None = None,
    ) -> None:
        self.workspace = workspace
        self.agent = agent
        self.provider = provider
        self.io = io
        self.person = person  # written into decisions the person makes here
        # Per turn: how many steps the assistant may take, and for how long.
        self.limits = limits if limits is not None else Limits()

        # The agent may only use the tools it names.
        self.tools = ToolRegistry(
            [tool for name in agent.tools if (tool := registry.find(name)) is not None]
        )
        self.store = RunStore(workspace.runs_dir)

        # Set by `_begin`, again on /clear.
        self.record: Run
        self.conversation: Conversation
        self.context: ToolContext
        # What goes in front of the person's next message: the briefing at
        # first, later notes about decisions.
        self.pending_text = ""
        # Answers the model is still owed, after a turn was stopped.
        self.pending_answers: list[ToolAnswer] = []
        # Proposals already put to the person, so each is asked about once.
        self.asked: set[str] = set()
        self._begin()

    # ----- the conversation -------------------------------------------------

    def _begin(self) -> None:
        """Start a fresh conversation, with a record of its own."""

        instructions = instructions_for(self.agent.name, ending="chat")
        specs = [ToolSpec(tool.name, tool.description, tool.schema()) for tool in self.tools.all()]
        self.record = new_run(
            self.agent.name, "(chat)", self.provider.model, instructions, [s.name for s in specs]
        )
        self.record.kind = "chat"
        self.context = ToolContext(workspace=self.workspace, caller=self.record.caller)
        self.conversation = self.provider.start(instructions, specs)
        self.pending_text = briefing(self.workspace)
        self.pending_answers = []
        # The record is first saved when the model has replied once: a chat
        # in which nothing was said is not worth keeping.

    def handle(self, line: str) -> bool:
        """Handle one line the person typed. Returns False when the chat should end."""

        line = line.strip()
        if not line:
            return True
        if line.startswith("/"):
            return self._command(line)
        self._talk(line)
        self._put_new_proposals()
        return True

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

    def _talk(self, line: str) -> None:
        """Send what the person said, and let the assistant take its turn."""

        # What goes in front of the person's words: the briefing at first,
        # later notes about what they decided.
        prefix = self.pending_text
        text = f"{prefix}\n\n{line}" if prefix else line
        answers = self.pending_answers

        self.io.show("(working…)")
        turn = take_turn(
            self.conversation,
            self.tools,
            self.context,
            self.record,
            text=text,
            answers=answers,
            max_steps=len(self.record.steps) + self.limits.max_steps,
            deadline=monotonic() + self.limits.max_seconds,
            on_step=self._show_step,
        )

        # Whatever the model has not received yet goes with the next message.
        self.pending_answers = list(turn.unsent)
        # If the person's message never arrived, the prefix is still to be
        # sent; their own words are not repeated, they will type again.
        self.pending_text = prefix if turn.unsent_text else ""

        if turn.ended == "error":
            self.record.problem = turn.problem  # the record keeps the last error
        if self.record.steps:
            self.store.save(self.record)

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
        elif turn.ended in ("step_limit", "time_limit"):
            self.io.show(
                f"(The assistant used all {self.limits.max_steps} steps of this turn. "
                "Type 'continue' to let it go on.)"
            )

    def _show_step(self, step: StepRecord) -> None:
        """Show one step as it happens: the tools used, then any words."""

        for call in step.calls:
            mark = "ok" if call.ok else "failed"
            self.io.show(f"  · {call.name} {_short_arguments(call.arguments)}  {mark}")
        if step.reply:
            self.io.show(step.reply)

    # ----- proposals: put to the person at once --------------------------------

    def _put_new_proposals(self) -> None:
        """Show each new proposal of this chat and ask whether to accept it."""

        for proposal in ProposalStore(self.workspace.proposals_dir).all():
            if proposal.created_by != self.record.caller or proposal.id in self.asked:
                continue
            if proposal.status != "proposed":
                continue
            self.asked.add(proposal.id)

            self.io.show("")
            self.io.show(proposal_as_text(self.workspace, proposal))
            answer = self.io.ask(f"Accept {proposal.id}? [y]es / [n]o / [l]ater: ")
            choice = answer.strip().lower()[:1]
            if choice == "y":
                self._accept(proposal.id)
            elif choice == "n":
                reason = self.io.ask("Why not? (optional, Enter to skip): ").strip()
                self._reject(proposal.id, reason)
            else:
                self.io.show(f"Left for later. Decide with /accept {proposal.id} or /reject.")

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

    def _note(self, text: str) -> None:
        """Add a note for the model, sent in front of the person's next message."""

        note = f"[Note from the program: {text}]"
        self.pending_text = f"{self.pending_text}\n{note}" if self.pending_text else note

    # ----- the person's commands ------------------------------------------------

    def _command(self, line: str) -> bool:
        """Carry out a line that starts with "/". Returns False for /quit."""

        word, _, rest = line[1:].partition(" ")
        rest = rest.strip()

        if word in ("quit", "exit", "q"):
            return False
        if word == "help":
            self.io.show(HELP)
        elif word == "proposals":
            self._list_proposals()
        elif word == "show" and rest:
            self._show(rest)
        elif word == "accept" and rest:
            self._accept(rest)
        elif word == "reject" and rest:
            proposal_id, _, reason = rest.partition(" ")
            self._reject(proposal_id, reason.strip())
        elif word == "verify" and rest:
            self._verify(rest)
        elif word == "cost":
            self._cost()
        elif word == "clear":
            kept = self.close()
            self._begin()
            was_kept = f" The earlier one is kept as {kept.id}." if kept is not None else ""
            self.io.show(f"Started a fresh conversation.{was_kept}")
        else:
            self.io.show(f"Not a command I know: {line}. Type /help.")
        return True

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
            block, version = verify_block(
                BlockStore(self.workspace.blocks_dir), block_ref, by=self.person
            )
        except SemanticAgentError as error:
            self.io.show(f"Error: {error}")
            return
        self.io.show(f"Verified {block.id}@{version.version}; it is kept in long-term memory.")
        self._refresh_endpoints()
        self._note(f"The person verified block {block.id}@{version.version}.")

    def _cost(self) -> None:
        input_tokens, output_tokens, cached_tokens = self.record.tokens()
        last = self.record.steps[-1].input_tokens if self.record.steps else 0
        self.io.show(
            f"Tokens so far: {input_tokens} in ({cached_tokens} of them cached), "
            f"{output_tokens} out. The conversation is now about {last} tokens long; "
            "/clear starts afresh."
        )


def _short_arguments(arguments: dict[str, object]) -> str:
    """Write a tool call's arguments in one short line."""

    parts = [f"{key}={value!r}" for key, value in arguments.items()]
    text = " ".join(parts)
    return text if len(text) <= 80 else text[:79] + "…"
