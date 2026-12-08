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

All of these commands but ``proposal accept`` and ``proposal reject`` do no
work of their own: each runs its tool (``tools/proposal_tools.py``) and
prints what it gives (``run_tool`` in ``cli_common.py``), so a command and
its tool cannot come to differ. What a ``propose`` command adds is to read
FILE: the tool takes the statements as text.

``proposal accept`` and ``proposal reject`` have no tool: deciding on a
proposal is a person's. They are written out here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.cli_common import (
    ByName,
    ProjectDir,
    fail,
    load_workspace,
    person_name,
    run_tool,
)
from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory import refresh_running_endpoints
from semantic_agent.ontology.formats import NOT_UTF_8
from semantic_agent.proposals import (
    accept_proposal,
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


# ---------------------------------------------------------------------------
# "semantic-agent propose ..." commands
# ---------------------------------------------------------------------------


@propose_app.command("add")
def propose_add_command(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    file: TurtleFile,
    note: Note = "",
    workspace: ProjectDir = None,
) -> None:
    """Propose to add the statements in a Turtle file to an ontology.

    The prefixes of the ontology may be used without declaring them.
    Statements that the ontology already makes are left out.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/proposal_tools.py). What the command
    # adds is a person's convenience: the statements are given as a file,
    # which is read here, where the tool takes them as text.
    run_tool(ws, "propose_add", ontology=name, turtle=_read_text(file), note=note)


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
    workspace: ProjectDir = None,
) -> None:
    """Propose to take the statements of a block out of its ontology.

    Removing a block that holds everything about one thing deletes the
    thing. That is refused while other statements still refer to it, unless
    --cascade is given.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/proposal_tools.py).
    run_tool(ws, "propose_remove", block=block, cascade=cascade, note=note)


@propose_app.command("replace")
def propose_replace_command(
    block: BlockRef,
    file: TurtleFile,
    note: Note = "",
    workspace: ProjectDir = None,
) -> None:
    """Propose to replace a block by the rewritten Turtle in a file.

    Only the difference between the block and the rewrite becomes the
    proposal. The rewrite may only make statements about the things the
    block describes.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/proposal_tools.py). As for "propose
    # add", the rewritten statements are read from the file here.
    run_tool(ws, "propose_replace", block=block, turtle=_read_text(file), note=note)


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
    workspace: ProjectDir = None,
) -> None:
    """List the proposals that are kept in the workspace, oldest first."""

    # A word that is no status would find nothing, and look like "none".
    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if status is not None and status not in ("proposed", "accepted", "rejected"):
        fail(f"--status must be proposed, accepted or rejected, not '{status}'")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/proposal_tools.py).
    run_tool(ws, "list_proposals", status=status, ontology=ontology)


@proposal_app.command("show")
def proposal_show(proposal_id: ProposalId, workspace: ProjectDir = None) -> None:
    """Print a proposal: what it would take out and put in, and what became of it."""

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/proposal_tools.py). A proposal that
    # is not there is printed as an error and ends the command with status 1.
    run_tool(ws, "show_proposal", proposal=proposal_id)


@proposal_app.command("accept")
def proposal_accept(
    proposal_id: ProposalId, by: ByName = None, workspace: ProjectDir = None
) -> None:
    """Accept a proposal: carry its change out on the ontology.

    Removed statements are recorded in the removed list and added ones in
    the overlay, both in the workspace. The original file is not modified.
    """

    ws = load_workspace(workspace)
    try:
        who = person_name(ws, by, otherwise="command line")
        proposal = accept_proposal(ws, proposal_id, decided_by=who)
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
    _refresh_and_report(ws, changed_ontology=proposal.ontology)


@proposal_app.command("reject")
def proposal_reject(
    proposal_id: ProposalId,
    reason: Annotated[str, typer.Option("--reason", help="Why it is turned down.")] = "",
    by: ByName = None,
    workspace: ProjectDir = None,
) -> None:
    """Reject a proposal. The ontology is not touched."""

    ws = load_workspace(workspace)
    try:
        who = person_name(ws, by, otherwise="command line")
        proposal = reject_proposal(ws, proposal_id, decided_by=who, reason=reason)
    except _ERRORS as error:
        fail(str(error))
    typer.echo(f"Rejected {proposal.id}. Ontology '{proposal.ontology}' is unchanged.")
    _refresh_and_report(ws)


@proposal_app.command("history")
def proposal_history(workspace: ProjectDir = None) -> None:
    """Print the change log: every accepted and rejected proposal, oldest first."""

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/proposal_tools.py). The chat's
    # /history prints the same text. A change log that cannot be read is
    # printed as an error, and ends the command with status 1.
    run_tool(ws, "show_history")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _refresh_and_report(workspace: Workspace, changed_ontology: str | None = None) -> None:
    """Bring every running endpoint up to date after a decision, and say so.

    A decided proposal is long-term memory, and an accepted one has changed
    an ontology, so both have to reach the endpoint.
    """

    try:
        reports = refresh_running_endpoints(workspace, changed_ontology)
    except SemanticAgentError as error:
        # The decision is saved; only the copy in the endpoint is behind.
        typer.echo(f"The endpoint could not be updated ({error}); run 'endpoint up' later.")
        return

    if not reports:
        typer.echo("No endpoint is running; it is brought up to date by 'endpoint up'.")
    for name in reports:
        typer.echo(f"Endpoint '{name}' is up to date.")


def _read_text(file: str) -> str:
    """Return the text of a file, or of standard input if ``file`` is "-"."""

    if file == "-":
        return sys.stdin.read()
    try:
        return Path(file).read_text(encoding="utf-8")
    except OSError as error:
        fail(f"cannot read {file}: {error.strerror or error}")
    except UnicodeDecodeError:
        fail(f"cannot read {file}: {NOT_UTF_8}")
