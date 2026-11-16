"""The ``semantic-agent propose ...`` and ``semantic-agent proposal ...`` commands.

Nothing changes an ontology directly. A change is first a *proposal* (see
the ``proposals/`` folder); a person reads it and accepts or rejects it.

Making a proposal::

    semantic-agent propose add NAME FILE          put the statements in FILE into ontology NAME
    semantic-agent propose remove BLOCK           take the statements of a block out
    semantic-agent propose remove BLOCK --cascade ... and everything that refers to the thing
    semantic-agent propose replace BLOCK FILE     replace a block by the rewritten Turtle in FILE

Looking at proposals and deciding::

    semantic-agent proposal list                  list the proposals that are kept
    semantic-agent proposal show ID               print what a proposal would change
    semantic-agent proposal accept ID             carry the change out
    semantic-agent proposal reject ID             turn it down
    semantic-agent proposal history               print the change log

FILE is a Turtle file; write ``-`` to read the text from standard input.
Only ``proposal accept`` changes an ontology, and even then the original
file is never modified.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rdflib import Graph

from semantic_agent.cli_common import WorkspaceDir, fail, load_workspace
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology import OntologyError, read_turtle, statements_of
from semantic_agent.proposals import (
    Proposal,
    ProposalError,
    ProposalStore,
    accept_proposal,
    check_proposal,
    current_graph,
    propose_add,
    propose_remove,
    propose_replace,
    read_change_log,
    reject_proposal,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.workspace import Workspace

# The two groups of sub-commands. `cli.py` attaches them to the main application.
propose_app = typer.Typer(
    help="Propose a change to an ontology: add, remove or replace statements.",
    no_args_is_help=True,
)
proposal_app = typer.Typer(
    help="Show, accept and reject proposed changes.",
    no_args_is_help=True,
)

# Everything that can go wrong while making or deciding on a proposal: a
# block that is missing, Turtle that cannot be read, a proposal that is out
# of date. These errors all derive from SemanticAgentError and carry a
# message written for the user (see errors.py).
_ERRORS = SemanticAgentError

# Options and arguments that several commands share.
BlockRef = Annotated[
    str,
    typer.Argument(help="The id of a block, such as b-0d0162bffa, or id@version."),
]
TurtleFile = Annotated[
    str,
    typer.Argument(help="A Turtle file; '-' reads the text from standard input."),
]
Note = Annotated[str, typer.Option("--note", help="Why this change is proposed.")]
ProposalId = Annotated[str, typer.Argument(help="The id of a proposal, such as p-3f9a1c0b72.")]

# What each kind of proposal does, in plain words.
_KIND_IN_WORDS = {
    "add": "add new statements",
    "remove": "remove the statements of a block",
    "replace": "replace a block by a rewritten version",
}


# ---------------------------------------------------------------------------
# "semantic-agent propose ..." commands
# ---------------------------------------------------------------------------


@propose_app.command("add")
def propose_add_command(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    file: TurtleFile,
    note: Note = "",
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Propose to add the statements in a Turtle file to an ontology.

    The prefixes of the ontology may be used without declaring them.
    Statements that the ontology already makes are left out.
    """

    ws = load_workspace(workspace)
    turtle = _read_text(file)
    try:
        proposal = propose_add(ws, name, turtle, note=note)
    except _ERRORS as error:
        fail(str(error))
    _print_new_proposal(ws, proposal)


@propose_app.command("remove")
def propose_remove_command(
    block: BlockRef,
    cascade: Annotated[
        bool,
        typer.Option(
            "--cascade",
            help="Also remove the statements elsewhere that refer to the thing.",
        ),
    ] = False,
    note: Note = "",
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Propose to take the statements of a block out of its ontology.

    Removing a block that holds everything about one thing deletes the
    thing. That is refused while other statements still refer to it, unless
    --cascade is given.
    """

    ws = load_workspace(workspace)
    try:
        proposal = propose_remove(ws, block, cascade=cascade, note=note)
    except _ERRORS as error:
        fail(str(error))
    _print_new_proposal(ws, proposal)


@propose_app.command("replace")
def propose_replace_command(
    block: BlockRef,
    file: TurtleFile,
    note: Note = "",
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Propose to replace a block by the rewritten Turtle in a file.

    Only the difference between the block and the rewrite becomes the
    proposal. The rewrite may only make statements about the things the
    block describes.
    """

    ws = load_workspace(workspace)
    turtle = _read_text(file)
    try:
        proposal = propose_replace(ws, block, turtle, note=note)
    except _ERRORS as error:
        fail(str(error))
    _print_new_proposal(ws, proposal)


# ---------------------------------------------------------------------------
# "semantic-agent proposal ..." commands
# ---------------------------------------------------------------------------


@proposal_app.command("list")
def proposal_list(
    status: Annotated[
        str | None,
        typer.Option("--status", help="Only proposals that are proposed, accepted or rejected."),
    ] = None,
    ontology: Annotated[
        str | None, typer.Option("--ontology", help="Only proposals for this ontology.")
    ] = None,
    workspace: WorkspaceDir = Path("."),
) -> None:
    """List the proposals that are kept in the workspace, oldest first."""

    ws = load_workspace(workspace)
    try:
        proposals = ProposalStore(ws.proposals_dir).all()
    except ProposalError as error:
        fail(str(error))

    shown = 0
    for proposal in proposals:
        if status is not None and proposal.status != status:
            continue
        if ontology is not None and proposal.ontology != ontology:
            continue
        made = proposal.created_at.strftime("%Y-%m-%d %H:%M")
        typer.echo(
            f"{proposal.id}  {proposal.status:<8}  {proposal.ontology}  "
            f"{proposal.kind:<7}  {made}  {proposal.note}".rstrip()
        )
        shown += 1

    if shown == 0:
        typer.echo("No proposals.")


@proposal_app.command("show")
def proposal_show(proposal_id: ProposalId, workspace: WorkspaceDir = Path(".")) -> None:
    """Print a proposal: what it would take out and put in, and what became of it."""

    ws = load_workspace(workspace)
    try:
        proposal = ProposalStore(ws.proposals_dir).get(proposal_id)
    except ProposalError as error:
        fail(str(error))

    _print_proposal(ws, proposal)
    typer.echo("")

    if proposal.status == "proposed":
        # Find out whether it could be accepted right now.
        try:
            check_proposal(ws, proposal)
        except _ERRORS as error:
            typer.echo(f"Cannot be accepted as it is: {error}")
        else:
            typer.echo(f"To accept it: semantic-agent proposal accept {proposal.id}")
        return

    # The proposal has been decided.
    decided = ""
    if proposal.decided_at is not None:
        decided = proposal.decided_at.strftime("%Y-%m-%d %H:%M")
    typer.echo(f"{proposal.status.capitalize()} by {proposal.decided_by}, {decided}")
    if proposal.reason:
        typer.echo(f"  reason: {proposal.reason}")
    if proposal.status == "accepted":
        typer.echo(
            "  fingerprint of the ontology: "
            f"{proposal.fingerprint_before[:12]} -> {proposal.fingerprint_after[:12]}"
        )


@proposal_app.command("accept")
def proposal_accept(proposal_id: ProposalId, workspace: WorkspaceDir = Path(".")) -> None:
    """Accept a proposal: carry its change out on the ontology.

    Removed statements are recorded in the removed list and added ones in
    the overlay, both next to the original file, which is not modified.
    """

    ws = load_workspace(workspace)
    try:
        proposal = accept_proposal(ws, proposal_id)
    except _ERRORS as error:
        fail(str(error))

    typer.echo(f"Accepted {proposal.id}. Ontology '{proposal.ontology}' has changed:")
    typer.echo(
        f"  fingerprint: {proposal.fingerprint_before[:12]} -> {proposal.fingerprint_after[:12]}"
    )
    if proposal.removals:
        typer.echo(f"  removed statements: {ws.ontology_removed(proposal.ontology)}")
    if proposal.additions:
        typer.echo(f"  added statements:   {ws.ontology_overlay(proposal.ontology)}")
    typer.echo("A running endpoint still holds the old ontology; 'endpoint up' loads the new one.")


@proposal_app.command("reject")
def proposal_reject(
    proposal_id: ProposalId,
    reason: Annotated[str, typer.Option("--reason", help="Why it is turned down.")] = "",
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Reject a proposal. The ontology is not touched."""

    ws = load_workspace(workspace)
    try:
        proposal = reject_proposal(ws, proposal_id, reason=reason)
    except _ERRORS as error:
        fail(str(error))
    typer.echo(f"Rejected {proposal.id}. Ontology '{proposal.ontology}' is unchanged.")


@proposal_app.command("history")
def proposal_history(workspace: WorkspaceDir = Path(".")) -> None:
    """Print the change log: every accepted and rejected proposal, oldest first."""

    ws = load_workspace(workspace)
    try:
        decisions = read_change_log(ws.change_log)
    except ProposalError as error:
        fail(str(error))

    for decision in decisions:
        line = (
            f"{decision.time.strftime('%Y-%m-%d %H:%M')}  {decision.proposal}  "
            f"{decision.decision}  {decision.ontology}  by {decision.by}"
        )
        if decision.decision == "accepted":
            line += f"  {decision.fingerprint_before[:12]} -> {decision.fingerprint_after[:12]}"
        if decision.reason:
            line += f"  ({decision.reason})"
        typer.echo(line)

    if not decisions:
        typer.echo("No changes yet.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_text(file: str) -> str:
    """Return the text of a file, or of standard input if ``file`` is "-"."""

    if file == "-":
        return sys.stdin.read()
    try:
        return Path(file).read_text(encoding="utf-8")
    except OSError as error:
        fail(f"cannot read {file}: {error.strerror or error}")


def _print_new_proposal(workspace: Workspace, proposal: Proposal) -> None:
    """Print a proposal that was just made, and say how to decide on it."""

    _print_proposal(workspace, proposal)
    typer.echo("")
    typer.echo("Nothing has been changed yet.")
    typer.echo(f"  to accept: semantic-agent proposal accept {proposal.id}")
    typer.echo(f"  to reject: semantic-agent proposal reject {proposal.id}")


def _print_proposal(workspace: Workspace, proposal: Proposal) -> None:
    """Print a proposal: a few lines about it, then what it takes out and puts in."""

    typer.echo(f"Proposal {proposal.id}  ({proposal.status})")
    typer.echo(f"  ontology: {proposal.ontology}")
    typer.echo(f"  change:   {_KIND_IN_WORDS[proposal.kind]}")
    if proposal.based_on:
        typer.echo("  based on: " + ", ".join(proposal.based_on))
    made = proposal.created_at.strftime("%Y-%m-%d %H:%M")
    typer.echo(f"  made by:  {proposal.created_by}, {made}")
    if proposal.note:
        typer.echo(f"  note:     {proposal.note}")

    # The ontology is only needed for its prefixes, so that statements are
    # printed with short names (":Margherita"). If it cannot be read any
    # more, we print full IRIs instead.
    try:
        ontology, _fingerprint = current_graph(workspace, proposal.ontology)
    except _ERRORS:
        ontology = Graph()

    # What is taken out: the statements, then the groups that are shortened.
    taken_out = statements_of(list(proposal.removals))
    if len(taken_out) > 0:
        for prefix, namespace in ontology.namespaces():
            taken_out.bind(prefix, namespace)
        typer.echo("")
        typer.echo(f"Takes out {len(taken_out)} statements:")
        typer.echo("")
        typer.echo(taken_out.serialize(format="turtle").strip())
    for removal in proposal.removals:
        if removal.kind == "member":
            typer.echo("")
            typer.echo(
                f"Takes <{removal.member}> out of every group it is a member of "
                "(such as a group of disjoint classes); the rest of each group stays."
            )

    # What is put in.
    if proposal.additions:
        try:
            count = len(read_turtle(proposal.additions, ontology))
        except OntologyError:
            count = 0
        typer.echo("")
        typer.echo(f"Puts in {count} statements:")
        typer.echo("")
        typer.echo(proposal.additions.strip())
