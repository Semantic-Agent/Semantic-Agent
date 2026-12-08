"""Tools for proposing changes to an ontology.

An agent never changes an ontology. It makes a *proposal* (see the
``proposals/`` folder), which says exactly what would be taken out and put
in, and a person accepts or rejects it. So there are tools for making and
reading proposals, and none for accepting one.

* ``propose_add``      put new statements into an ontology
* ``propose_remove``   take the statements of a block out
* ``propose_replace``  replace a block by a rewritten version of itself
* ``show_proposal``    read a proposal, and what became of it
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

from semantic_agent.proposals import (
    Proposal,
    ProposalStore,
    history_as_text,
    proposal_as_text,
    propose_add,
    propose_remove,
    propose_replace,
    read_change_log,
)
from semantic_agent.tools.registry import Arguments, Tool, ToolContext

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
    """Return a proposal: what it takes out and puts in, and what became of it."""

    proposal = ProposalStore(context.workspace.proposals_dir).get(arguments.proposal)
    text = proposal_as_text(context.workspace, proposal)

    if proposal.status == "proposed":
        return text + "\n\nNot decided yet."

    text += f"\n\n{proposal.status.capitalize()} by {proposal.decided_by}."
    if proposal.reason:
        text += f" Reason: {proposal.reason}"
    return text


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
        line = f"{proposal.id}  {proposal.status}  {proposal.ontology}  {proposal.kind}"
        if proposal.note:
            line += f"  {proposal.note}"
        lines.append(line)

    if not lines:
        return "No proposals."
    return "\n".join(lines)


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
            "Return a proposal: which statements it takes out and puts in, "
            "and whether it is still waiting, was accepted, or was rejected "
            "and why."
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
            "List the proposals kept in the workspace, oldest first: id, "
            "status, ontology, kind of change, and the note of who made it."
        ),
        parameters=ListProposalsArguments,
        handler=list_proposals,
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
