"""Tools for proposing changes to an ontology.

An agent never changes an ontology by writing into it. It makes a
*proposal* (see the ``proposals/`` folder), which says exactly what would
be taken out and put in, and the proposal is accepted or rejected. That
decision is the user's: the two tools for it are run for a model only as
the user allows (see "accept_proposal and reject_proposal" below).

* ``propose_add``      put new statements into an ontology
* ``propose_remove``   take the statements of a block out
* ``propose_replace``  replace a block by a rewritten version of itself
* ``show_proposal``    read a proposal, and what became of it
* ``accept_proposal``  carry a proposal out; for a model, only as the user allows
* ``reject_proposal``  close a proposal; for a model, only as the user allows
* ``list_proposals``   list the proposals that are kept
* ``show_history``     read the change log: every proposal accepted or rejected

The work of ``show_history`` is done by ``read_change_log`` and
``history_as_text`` (in ``proposals/``), which the chat's ``/history``
prints as well. The terminal command ``semantic-agent proposal history``
runs this tool and prints what it gives (``run_tool`` in ``cli_common.py``),
so the command and the tool cannot come to differ.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory import refresh_running_endpoints
from semantic_agent.proposals import (
    Proposal,
    ProposalStore,
    accept_proposal,
    check_proposal,
    history_as_text,
    proposal_as_text,
    propose_add,
    propose_remove,
    propose_replace,
    read_change_log,
    reject_proposal,
)
from semantic_agent.tools.registry import Arguments, Question, Tool, ToolContext

# Descriptions that several arguments share.
_BLOCK = (
    "The block, by its id, such as b-0d0162bffa. Add @version, as in "
    "b-0d0162bffa@dac37eb2, to say which version you read; without it the "
    "latest is meant."
)
_NOTE = "Why you propose this change. The person who reviews the proposal reads it."


def _made(context: ToolContext, proposal: Proposal) -> str:
    """Write a proposal that was just made as text, and say what happens next.

    What happens next is a person's decision. A person is told the two
    commands that make it; a model is told that it is not its own to make.
    """

    what_next = context.words(
        for_a_person=(
            "Nothing has been changed yet.\n"
            f"  to accept: semantic-agent proposal accept {proposal.id}\n"
            f"  to reject: semantic-agent proposal reject {proposal.id}"
        ),
        for_a_model="Nothing has been changed. A person has to accept this proposal first.",
    )
    return proposal_as_text(context.workspace, proposal) + "\n\n" + what_next


# ---------------------------------------------------------------------------
# propose_add
# ---------------------------------------------------------------------------


class ProposeAddArguments(Arguments):
    ontology: str = Field(description="Name of the ontology to add to.")
    turtle: str = Field(
        description=(
            "The new statements, as Turtle. The prefixes of the ontology may be "
            "used without declaring them. Do not use relative IRIs such as <#Book>."
        )
    )
    note: str = Field(default="", description=_NOTE)


def propose_add_tool(context: ToolContext, arguments: ProposeAddArguments) -> str:
    """Propose to put new statements into an ontology."""

    proposal = propose_add(
        context.workspace,
        arguments.ontology,
        arguments.turtle,
        created_by=context.caller,
        note=arguments.note,
    )
    return _made(context, proposal)


# ---------------------------------------------------------------------------
# propose_remove
# ---------------------------------------------------------------------------


class ProposeRemoveArguments(Arguments):
    block: str = Field(description=_BLOCK)
    cascade: bool = Field(
        default=False,
        description=(
            "Only for a block that holds everything about one thing: also "
            "remove the statements elsewhere that refer to the thing."
        ),
    )
    note: str = Field(default="", description=_NOTE)


def propose_remove_tool(context: ToolContext, arguments: ProposeRemoveArguments) -> str:
    """Propose to take the statements of a block out of its ontology."""

    proposal = propose_remove(
        context.workspace,
        arguments.block,
        cascade=arguments.cascade,
        created_by=context.caller,
        note=arguments.note,
    )
    return _made(context, proposal)


# ---------------------------------------------------------------------------
# propose_replace
# ---------------------------------------------------------------------------


class ProposeReplaceArguments(Arguments):
    block: str = Field(description=_BLOCK)
    turtle: str = Field(
        description=(
            "The whole block, rewritten, as Turtle: every statement that should "
            "be there afterwards, changed or not. Statements you leave out are "
            "removed. The prefixes of the ontology may be used without "
            "declaring them."
        )
    )
    note: str = Field(default="", description=_NOTE)


def propose_replace_tool(context: ToolContext, arguments: ProposeReplaceArguments) -> str:
    """Propose to replace a block by a rewritten version of itself."""

    proposal = propose_replace(
        context.workspace,
        arguments.block,
        arguments.turtle,
        created_by=context.caller,
        note=arguments.note,
    )
    return _made(context, proposal)


# ---------------------------------------------------------------------------
# show_proposal and list_proposals
# ---------------------------------------------------------------------------


class ShowProposalArguments(Arguments):
    proposal: str = Field(description="The id of a proposal, such as p-3f9a1c0b72.")


def show_proposal(context: ToolContext, arguments: ShowProposalArguments) -> str:
    """Return a proposal: what it takes out and puts in, and what became of it.

    Below the proposal, after an empty line:

    * for one that waits, whether it could be accepted right now, and if
      not, why not. Nothing is written to find that out;
    * for one that is decided, who decided and when, the reason if one was
      given, and for an accepted one the ontology's fingerprint before and
      after.
    """

    workspace = context.workspace
    proposal = ProposalStore(workspace.proposals_dir).get(arguments.proposal)
    lines = [proposal_as_text(workspace, proposal), ""]

    if proposal.status == "proposed":
        lines.append(_whether_it_can_be_accepted(context, proposal))
        return "\n".join(lines)

    # The proposal has been decided.
    decided = ""
    if proposal.decided_at is not None:
        decided = proposal.decided_at.strftime("%Y-%m-%d %H:%M")
    if proposal.judgement:
        # The assistant decided, at its own judgement: auto mode.
        line = (
            f"{proposal.status.capitalize()} by the assistant in auto mode "
            f"({proposal.decided_by}), {decided}"
        )
    else:
        line = f"{proposal.status.capitalize()} by {proposal.decided_by}, {decided}"
        if proposal.asked_by:
            # The user decided, at an assistant's asking.
            line += ", asked for by the assistant"
    lines.append(line)
    if proposal.reason:
        lines.append(f"  reason: {proposal.reason}")
    if proposal.judgement:
        lines.append(f"  judgement: {proposal.judgement}")
    if proposal.status == "accepted":
        lines.append(
            "  fingerprint of the ontology: "
            f"{proposal.fingerprint_before[:12]} -> {proposal.fingerprint_after[:12]}"
        )
    return "\n".join(lines)


def _whether_it_can_be_accepted(context: ToolContext, proposal: Proposal) -> str:
    """Say in one line whether a proposal that waits could be accepted right now.

    Accepting is a person's decision. So a person is told the command that
    does it, and a model only that the proposal is in order, or what is
    wrong with it: knowing that, it can make a better proposal.
    """

    try:
        check_proposal(context.workspace, proposal)
    except SemanticAgentError as error:
        # (An error whose advice names a command has the same message in
        # words for a model: see errors.py.)
        return context.words(
            for_a_person=f"Cannot be accepted as it is: {error}",
            for_a_model=(
                f"Not decided yet. Cannot be accepted as it is: {error.for_a_model or error}"
            ),
        )
    return context.words(
        for_a_person=f"To accept it: semantic-agent proposal accept {proposal.id}",
        for_a_model="Not decided yet. It can be accepted as it is.",
    )


class ListProposalsArguments(Arguments):
    status: Literal["proposed", "accepted", "rejected"] | None = Field(
        default=None, description="Only proposals with this status."
    )
    ontology: str | None = Field(default=None, description="Only proposals for this ontology.")


def list_proposals(context: ToolContext, arguments: ListProposalsArguments) -> str:
    """List the proposals that are kept in the workspace, oldest first."""

    lines = []
    for proposal in ProposalStore(context.workspace.proposals_dir).all():
        if arguments.status is not None and proposal.status != arguments.status:
            continue
        if arguments.ontology is not None and proposal.ontology != arguments.ontology:
            continue
        # The status and the kind of change are filled out to the longest
        # of their words, so that the columns stand below each other.
        made = proposal.created_at.strftime("%Y-%m-%d %H:%M")
        line = (
            f"{proposal.id}  {proposal.status:<8}  {proposal.ontology}  "
            f"{proposal.kind:<7}  {made}  {proposal.note}"
        )
        # (`rstrip` takes off the spaces left at the end when there is no note.)
        lines.append(line.rstrip())

    if not lines:
        return "No proposals."
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# accept_proposal and reject_proposal
# ---------------------------------------------------------------------------
#
# These two decide. Deciding is the user's: a model that calls one of them
# is run only after the user's yes (the level "ask", see ``levels.py`` and
# ``registry.py``), and where nobody can be asked it is not run at all. The
# user's own commands, ``proposal accept`` and ``proposal reject``, run the
# same tools without a question: typing the command is the decision.
#
# In auto mode, which only the user switches on, the assistant decides at
# its own judgement (the level "judge"), and the decision is written down
# as the assistant's, with its reason. That holds for a proposal made in
# the same chat. Any other proposal is put to the user whatever the
# assistant judges (``_not_of_this_chat``): the program holds that rule.


class AcceptProposalArguments(Arguments):
    proposal: str = Field(description="The id of the proposal, such as p-3f9a1c0b72.")


class RejectProposalArguments(Arguments):
    proposal: str = Field(description="The id of the proposal, such as p-3f9a1c0b72.")
    reason: str = Field(default="", description="Why it should be turned down. Kept with it.")


def _reached_the_endpoints(context: ToolContext, changed_ontology: str | None = None) -> str:
    """Bring every running endpoint up to date after a decision, and say so in a few lines.

    A decided proposal is long-term memory, and an accepted one has changed
    an ontology, so both have to reach the endpoint.
    """

    try:
        reports = refresh_running_endpoints(context.workspace, changed_ontology)
    except SemanticAgentError as error:
        # The decision is saved; only the copy in the endpoint is behind.
        return f"The endpoint could not be updated ({error}); run 'endpoint up' later."
    if not reports:
        return "No endpoint is running; it is brought up to date by 'endpoint up'."
    return "\n".join(f"Endpoint '{name}' is up to date." for name in reports)


def _not_of_this_chat(
    context: ToolContext, arguments: AcceptProposalArguments | RejectProposalArguments
) -> str | None:
    """Say why the user is asked about this proposal in auto mode too, or None if they are not.

    The assistant decides at its own judgement only on a proposal that was
    made in the chat it works in: by itself, at the user's asking. One made
    by a person at the terminal, by a specialist's run or in an earlier
    chat is the user's to decide.

    Raises:
        ProposalError: if there is no such proposal.
    """

    proposal = ProposalStore(context.workspace.proposals_dir).get(arguments.proposal)
    if proposal.created_by == context.caller:
        return None
    return f"{proposal.id} was not made in this chat"


def _to_accept(context: ToolContext, arguments: AcceptProposalArguments) -> Question:
    """Say what accepting the proposal would do, as a question for the user."""

    proposal = ProposalStore(context.workspace.proposals_dir).get(arguments.proposal)
    return Question(
        shown=proposal_as_text(context.workspace, proposal),
        line=f"The assistant asks to accept {proposal.id}.",
        not_done=f"{proposal.id} was not accepted, and is still open.",
        undecided=f"{proposal.id} is still open.",
        subject=proposal.id,
    )


def _to_reject(context: ToolContext, arguments: RejectProposalArguments) -> Question:
    """Say what rejecting the proposal would do, as a question for the user."""

    proposal = ProposalStore(context.workspace.proposals_dir).get(arguments.proposal)
    shown = proposal_as_text(context.workspace, proposal)
    if arguments.reason:
        shown += f"\nIts reason: {arguments.reason}"
    return Question(
        shown=shown,
        line=f"The assistant asks to reject {proposal.id}.",
        not_done=f"{proposal.id} was not rejected, and is still open.",
        undecided=f"{proposal.id} is still open.",
        subject=proposal.id,
    )


def accept_proposal_tool(context: ToolContext, arguments: AcceptProposalArguments) -> str:
    """Accept a proposal: carry its change out on the ontology."""

    workspace = context.workspace
    asked_by, mode = context.who_asked()
    accepted = accept_proposal(
        workspace,
        arguments.proposal,
        decided_by=context.who_decides(),
        asked_by=asked_by,
        mode=mode,
        judgement=context.judgement,
    )
    reached = _reached_the_endpoints(context, accepted.ontology)

    # A person is told where the change is; a model what to do next.
    lines = [
        f"Accepted {accepted.id}. Ontology '{accepted.ontology}' has changed:",
        f"  fingerprint: {accepted.fingerprint_before[:12]} -> {accepted.fingerprint_after[:12]}",
    ]
    if accepted.removals:
        lines.append(f"  removed statements: {workspace.ontology_removed(accepted.ontology)}")
    if accepted.additions:
        lines.append(f"  added statements:   {workspace.ontology_overlay(accepted.ontology)}")
    lines.append(reached)
    return context.words(
        for_a_person="\n".join(lines),
        for_a_model=(
            f"Accepted {accepted.id}. Ontology '{accepted.ontology}' has changed: "
            "take the blocks you need again before you rely on them."
        ),
    )


def reject_proposal_tool(context: ToolContext, arguments: RejectProposalArguments) -> str:
    """Reject a proposal. The ontology is not touched."""

    asked_by, mode = context.who_asked()
    rejected = reject_proposal(
        context.workspace,
        arguments.proposal,
        decided_by=context.who_decides(),
        reason=arguments.reason,
        asked_by=asked_by,
        mode=mode,
        judgement=context.judgement,
    )
    reached = _reached_the_endpoints(context)
    return context.words(
        for_a_person=(
            f"Rejected {rejected.id}. Ontology '{rejected.ontology}' is unchanged.\n{reached}"
        ),
        for_a_model=f"Rejected {rejected.id}. Nothing has changed.",
    )


# ---------------------------------------------------------------------------
# show_history
# ---------------------------------------------------------------------------


class ShowHistoryArguments(Arguments):
    """``show_history`` takes no arguments."""


def show_history(context: ToolContext, _arguments: ShowHistoryArguments) -> str:
    """Return the change log: every accepted and rejected proposal, oldest first.

    One decision per line, or "No changes yet." if nothing has been decided.
    A change log that cannot be read raises a ProposalError, whose message
    names the file and says what is wrong with it.
    """

    decisions = read_change_log(context.workspace.change_log)
    return history_as_text(decisions)


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

# What a model needs to know about every proposal it makes.
_ABOUT_PROPOSALS = (
    "This does not change the ontology: it makes a proposal that a person "
    "accepts or rejects. The result lists exactly which statements would be "
    "taken out and put in. "
)

TOOLS = [
    Tool(
        name="propose_add",
        group="proposals",
        effect="propose",
        command="propose add",
        description=(
            "Propose to add new statements to an ontology, written as Turtle: "
            "a new class, a new property, a label, a parent link. "
            + _ABOUT_PROPOSALS
            + "Statements the ontology already makes are left out. To change "
            "or remove existing statements, use propose_replace or "
            "propose_remove."
        ),
        parameters=ProposeAddArguments,
        handler=propose_add_tool,
    ),
    Tool(
        name="propose_remove",
        group="proposals",
        effect="propose",
        command="propose remove",
        description=(
            "Propose to remove the statements of a block from its ontology. "
            + _ABOUT_PROPOSALS
            + "Removing a block from get_block_about deletes that thing; this "
            "is refused while other statements still refer to it, unless "
            "cascade is true, which removes those as well. Read "
            "get_block_mentions first to see what a cascade would take with it."
        ),
        parameters=ProposeRemoveArguments,
        handler=propose_remove_tool,
    ),
    Tool(
        name="propose_replace",
        group="proposals",
        effect="propose",
        command="propose replace",
        description=(
            "Propose to replace a block by a rewritten version of it. Take the "
            "block first, edit its Turtle, and pass the whole edited Turtle "
            "here. Only the difference between the block and your rewrite is "
            "proposed. " + _ABOUT_PROPOSALS + "The rewrite may only make statements "
            "about the things the block describes; new things go through "
            "propose_add. It is refused if the ontology has changed since you "
            "read the block; take the block again and redo the rewrite."
        ),
        parameters=ProposeReplaceArguments,
        handler=propose_replace_tool,
    ),
    Tool(
        name="show_proposal",
        group="proposals",
        effect="read",
        command="proposal show",
        description=(
            "Return a proposal: which statements it takes out and puts in, and "
            "below them what became of it. For one that is still waiting, the last "
            "line says whether it could be accepted as it is, and if not, why not: "
            "use that to make a better proposal. For one that was decided, the last "
            "lines say who accepted or rejected it and when, the reason if one was "
            "given, and for an accepted one the ontology's fingerprint before and "
            "after. Nothing is changed."
        ),
        parameters=ShowProposalArguments,
        handler=show_proposal,
    ),
    Tool(
        name="list_proposals",
        group="proposals",
        effect="read",
        command="proposal list",
        description=(
            "List the proposals kept in the workspace, oldest first, one per line: "
            "id, status (proposed, accepted or rejected), ontology, kind of change "
            "(add, remove or replace), when it was made, and the note of who made it."
        ),
        parameters=ListProposalsArguments,
        handler=list_proposals,
    ),
    Tool(
        name="accept_proposal",
        group="proposals",
        effect="decide",
        command="proposal accept",
        description=(
            "Ask the user to accept a proposal, so that its change is carried out on the "
            "ontology. The user is shown the proposal and says yes or no; nothing changes "
            "without their yes, and each call is asked about by itself. Use it only when the "
            "user has said that they want the change carried out, or has asked you to "
            "decide. Otherwise make the proposal and leave it: the program puts it to the "
            "user when your turn is over. After a yes the ontology has changed: take the "
            "blocks you need again before you rely on them. If the user says no, or writes "
            "something else, the proposal stays open and you are told what they said."
        ),
        parameters=AcceptProposalArguments,
        handler=accept_proposal_tool,
        question=_to_accept,
        asked_all_the_same=_not_of_this_chat,
    ),
    Tool(
        name="reject_proposal",
        group="proposals",
        effect="decide",
        command="proposal reject",
        description=(
            "Ask the user to reject a proposal, so that it is closed without changing "
            "anything. The user is shown the proposal and your reason, and says yes or no. "
            "Use it only when the user has said that they do not want the change, or to "
            "take back a proposal of your own that turned out to be wrong. If the user "
            "says no, or writes something else, the proposal stays open and you are told "
            "what they said."
        ),
        parameters=RejectProposalArguments,
        handler=reject_proposal_tool,
        question=_to_reject,
        asked_all_the_same=_not_of_this_chat,
    ),
    Tool(
        name="show_history",
        group="proposals",
        effect="read",
        command="proposal history",
        description=(
            "Return the change log: every proposal a person has accepted or rejected, "
            "oldest first, one per line: when it was decided, the proposal's id, accepted "
            "or rejected, the ontology, and who decided. The line of an accepted proposal "
            "ends with the ontology's fingerprint before and after the change; a reason "
            "given for the decision follows in brackets. Proposals still waiting are not in "
            "it; list_proposals lists those. Use it to see what has been decided and in what "
            "order: whether a proposal you made was accepted, or how an ontology came to be "
            "as it is. show_proposal gives what one of them changed."
        ),
        parameters=ShowHistoryArguments,
        handler=show_history,
    ),
]
