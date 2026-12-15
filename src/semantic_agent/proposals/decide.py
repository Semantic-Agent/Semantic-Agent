"""Decide on a proposal: accept it or reject it.

Accepting is the only thing in the program that changes an ontology. The
steps are:

1. Check that the proposal still fits. The ontology may have changed since
   the proposal was made; if a block it was based on no longer says the
   same, or holds statements the ontology no longer makes, the proposal
   is refused and has to be made again. So is the removal of a thing that
   a statement refers to by now, an addition of statements that the
   ontology makes by now, and an addition that refers to a thing which
   was deleted since.
2. Carry the change out (``ontology/changes.py``): removed statements go to
   the removed list, added statements to the overlay. The original file is
   never modified.
3. Record the decision in the proposal and in the change log.
4. Write where the ontology now stands into ``state.json`` (``state.py``).

If one of the steps 2 to 4 fails, what the earlier ones wrote is put back.

Rejecting only does step 3. It writes two files, and puts the first back if
the second cannot be written.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from rdflib import RDF, URIRef

from semantic_agent.debug import DETAIL
from semantic_agent.lock import project_lock
from semantic_agent.ontology import (
    OntologyError,
    read_turtle,
    statements_of,
    try_change,
    write_change,
)
from semantic_agent.ontology.changes import contents_of, put_back
from semantic_agent.ontology.formulas import as_graph, has_unit, units_of
from semantic_agent.proposals.make import fresh_block, require_nothing_left_of
from semantic_agent.proposals.model import Decision, Proposal, ProposalError
from semantic_agent.proposals.store import (
    ProposalStore,
    append_to_change_log,
    read_change_log,
)
from semantic_agent.state import STATE_FILE, read_state, record_state
from semantic_agent.workspace import Workspace

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from rdflib import Graph

    from semantic_agent.ontology.formulas import Triple

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def check_proposal(workspace: Workspace, proposal: Proposal) -> None:
    """Check that a proposal could be accepted right now. Nothing is written.

    Raises:
        ProposalError: if it could not; the message says why.
    """

    _checked_graph(workspace, proposal, save_blocks=False)


def accept_proposal(
    workspace: Workspace,
    proposal_id: str,
    *,
    decided_by: str = "command line",
    asked_by: str = "",
    mode: str = "",
    judgement: str = "",
) -> Proposal:
    """Accept a proposal: carry its change out on the ontology.

    ``decided_by`` is the person who decided. If an assistant asked them
    for the decision, ``asked_by`` names it and ``mode`` the mode it works in.
    If the assistant decided at its own judgement (auto mode), ``decided_by``
    names the assistant and ``judgement`` is the reason it gave.

    The change is made whole or not at all. If it cannot be written or
    recorded, whatever the error, the files written so far are put back:
    the ontology's files, the proposal, the change log and ``state.json``
    are then as they were before, and the proposal can be accepted again.
    (This holds for a step that fails. If the program is killed half-way,
    the files stay as they are at that moment; ``check`` then reports it.)

    Returns:
        The proposal, now with the status "accepted".

    Raises:
        ProposalError: if there is no such proposal, it was already decided,
            or it no longer fits the ontology; or if the change log cannot
            be read, or the decision cannot be recorded.
        OntologyError: if the change could not be written.
        ManifestError: if the manifest cannot be read, or no longer declares
            the proposal's ontology.
        StateError: if ``state.json`` cannot be read or written.
        LockError: if another program is changing the project right now.
    """

    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        # Read the manifest again: another program may have changed it since
        # `workspace` was loaded. A chat keeps its workspace for as long as
        # it is open.
        workspace = Workspace.load(workspace.root)
        store = ProposalStore(workspace.proposals_dir)
        proposal = store.get(proposal_id)

        # Read state.json and the change log before anything is written.
        # Both are written after the ontology (steps 3 and 4); a fault in
        # either must stop the change now, not once the ontology has changed.
        read_state(workspace)
        read_change_log(workspace.change_log)

        # Step 1: does it still fit?
        graph, fingerprint_before = _checked_graph(workspace, proposal, save_blocks=True)

        # Steps 2 to 4 write five files, one after the other. Remember what
        # each of them holds now, so that all can be put back if one of the
        # steps fails.
        written = [
            workspace.ontology_overlay(proposal.ontology),
            workspace.ontology_removed(proposal.ontology),
            store.path_of(proposal.id),
            workspace.change_log,
            workspace.space / STATE_FILE,
        ]
        old_contents = {path: contents_of(path) for path in written}

        try:
            # Step 2: carry the change out. Every entry of the removed list is
            # stamped with the id of this proposal, so that the list says why
            # each entry is there.
            removals = [
                removal.model_copy(update={"proposal": proposal.id})
                for removal in proposal.removals
            ]
            fingerprint_after = write_change(
                workspace.ontology_source(proposal.ontology),
                workspace.ontology_overlay(proposal.ontology),
                workspace.ontology_removed(proposal.ontology),
                removals,
                read_turtle(proposal.additions, graph),
            )

            log.debug(
                "accepting %s: the ontology '%s' goes from fingerprint %s to %s",
                proposal.id,
                proposal.ontology,
                fingerprint_before[:12],
                fingerprint_after[:12],
            )

            # Step 3: record the decision.
            accepted = _record(
                workspace,
                store,
                proposal,
                "accepted",
                decided_by,
                asked_by=asked_by,
                mode=mode,
                judgement=judgement,
                fingerprint_before=fingerprint_before,
                fingerprint_after=fingerprint_after,
            )

            # Step 4: write the summary of where the ontology now stands. The
            # base is not what has changed, so its fingerprint is kept.
            record_state(
                workspace,
                proposal.ontology,
                changes=accepted_changes(workspace, proposal.ontology),
                keep_base=True,
            )
        except BaseException:
            # A step failed, or the person pressed Ctrl-C (`BaseException`
            # covers both). Put back every file that is no longer what it
            # was; a file that the failed step never reached is left alone.
            for path, contents in old_contents.items():
                if contents_of(path) != contents:
                    put_back(path, contents)
            log.debug(
                "accepting %s failed: the ontology's files, the proposal, the change log and "
                "state.json are put back as they were",
                proposal.id,
            )
            raise  # pass the same error on to the caller
        return accepted


def reject_proposal(
    workspace: Workspace,
    proposal_id: str,
    *,
    decided_by: str = "command line",
    reason: str = "",
    asked_by: str = "",
    mode: str = "",
    judgement: str = "",
) -> Proposal:
    """Reject a proposal. The ontology is not touched.

    ``asked_by``, ``mode`` and ``judgement`` are as for ``accept_proposal``.

    The rejection is recorded whole or not at all. If the change log cannot
    be written, the proposal is put back as it was: it does not say
    "rejected" while the log has no line for it, and it can be rejected
    again.

    Returns:
        The proposal, now with the status "rejected".

    Raises:
        ProposalError: if there is no such proposal or it was already
            decided; or if the change log cannot be read, or the decision
            cannot be recorded.
    """

    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        store = ProposalStore(workspace.proposals_dir)
        proposal = store.get(proposal_id)
        _require_undecided(proposal)
        # Read the change log before anything is written, as accepting does.
        # The decision is added to its end: after a line that was cut off, it
        # would be glued onto that line, and the log could not be read again.
        read_change_log(workspace.change_log)
        log.debug("rejecting %s: the ontology '%s' is not touched", proposal.id, proposal.ontology)

        # Recording writes two files, one after the other. Remember what
        # each holds now, so that both can be put back if one of them fails
        # (as accepting does for its five files).
        written = [store.path_of(proposal.id), workspace.change_log]
        old_contents = {path: contents_of(path) for path in written}
        try:
            return _record(
                workspace,
                store,
                proposal,
                "rejected",
                decided_by,
                reason=reason,
                asked_by=asked_by,
                mode=mode,
                judgement=judgement,
            )
        except BaseException:
            # A write failed, or the person pressed Ctrl-C.
            for path, contents in old_contents.items():
                if contents_of(path) != contents:
                    put_back(path, contents)
            log.debug(
                "rejecting %s failed: the proposal and the change log are put back as they were",
                proposal.id,
            )
            raise  # pass the same error on to the caller


def accepted_changes(workspace: Workspace, ontology_name: str) -> int:
    """Return how many proposals have been accepted on an ontology, by the change log."""

    decisions = read_change_log(workspace.change_log)
    return sum(
        1
        for decision in decisions
        if decision.ontology == ontology_name and decision.decision == "accepted"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_undecided(proposal: Proposal) -> None:
    """Raise ProposalError if the proposal was already accepted or rejected."""

    if proposal.status != "proposed":
        msg = f"proposal {proposal.id} was already {proposal.status}"
        raise ProposalError(msg)


def _checked_graph(
    workspace: Workspace, proposal: Proposal, *, save_blocks: bool
) -> tuple[Graph, str]:
    """Check that a proposal can be accepted now; return the ontology it applies to.

    The blocks the proposal was based on are taken again and compared.
    ``save_blocks`` says whether a block that has changed gets what it says
    now as a new version (see ``fresh_block``). Accepting does that;
    looking at a proposal must not write, and passes False.

    Returns:
        The ontology as it is now (its statements and its fingerprint).

    Raises:
        ProposalError: if the proposal cannot be accepted; the message says why.
    """

    _require_undecided(proposal)
    graph, fingerprint = workspace.load_graph(proposal.ontology)

    # Every block the proposal was based on must still say the same.
    blocks = [
        fresh_block(workspace, graph, fingerprint, block_ref, save=save_blocks)
        for block_ref in proposal.based_on
    ]

    # And the ontology must still make all of its statements. A proposal can
    # only be made from a block that can be rewritten (see `_open_block` in
    # make.py). Lines of the file, or the result of a query, go on saying
    # the same after their statements were taken out of the ontology; what
    # shows it is that such a block can no longer be rewritten.
    for block in blocks:
        if not block.latest.editable:
            msg = (
                f"block {block.id} is out of date: the ontology no longer makes all of its "
                "statements, so it has changed since the proposal was made. Take a block "
                "of what the ontology says now, and make the proposal from that"
            )
            raise ProposalError(msg)

    # The change must still work on the ontology as it is now.
    try:
        additions = read_turtle(proposal.additions, graph)
        changed = try_change(graph, list(proposal.removals), additions)
    except OntologyError as error:
        msg = f"proposal {proposal.id} no longer fits the ontology: {error}"
        raise ProposalError(msg) from error

    # An addition holds only what the ontology did not say when it was
    # proposed (see `propose_add`). The ontology may say some of it by now:
    # the same addition may have been proposed twice, and one of the two
    # accepted. Putting a formula in a second time would leave two of it.
    if proposal.kind == "add":
        # The pieces of the proposal that the ontology makes by now. A piece
        # is a plain statement, or a formula with all of its statements.
        already_there = [unit for unit in units_of(additions) if has_unit(graph, unit)]
        if already_there:
            already_said = sum(len(unit) for unit in already_there)
            # The message names them, so that it is clear at once what is
            # left to propose.
            msg = (
                f"proposal {proposal.id} no longer fits the ontology: '{proposal.ontology}' "
                f"already says {already_said} of the {len(additions)} statements it would "
                f"put in. Already there: {_units_in_short(already_there, graph)}. Make the "
                "proposal again if something is still to be added; what the ontology "
                "already says is then left out"
            )
            raise ProposalError(msg)

    # What a proposal puts in may refer to a thing that was deleted after
    # it was proposed: a new subclass of a class that another proposal has
    # taken out since. Put in now, it would hang from nothing. That holds
    # for an addition, and for a rewrite as well, which puts statements in
    # too. The block a rewrite is based on does not show it: the block is
    # about another thing, and says the same as before.
    if proposal.kind in ("add", "replace"):
        deleted = _deleted_since(workspace, proposal, additions, changed)
        if deleted:
            named = [f"<{thing}>, which proposal {remover} took out" for thing, remover in deleted]
            shown = "; ".join(named[:3])
            if len(named) > 3:
                shown += f"; and {len(named) - 3} more"
            msg = (
                f"proposal {proposal.id} no longer fits the ontology: it refers to {shown} "
                f"of '{proposal.ontology}' after this one was made. Make the proposal again "
                "without what refers to it, or put it back first"
            )
            raise ProposalError(msg)

    # A removal that deletes a thing must leave nothing behind that refers
    # to it. That was so when it was proposed, but a statement that refers
    # to the thing may have been accepted since. (The first block a removal
    # is based on is the block it removes; see `propose_remove`.)
    if proposal.kind == "remove" and blocks and blocks[0].selector.kind == "entity":
        try:
            require_nothing_left_of(blocks[0].selector.iri, changed)
        except ProposalError as error:
            msg = f"proposal {proposal.id} no longer fits the ontology: {error}"
            raise ProposalError(msg) from error

    log.log(
        DETAIL,
        "the proposal %s still fits: its %d block(s) say the same, and its change works on "
        "the ontology '%s' as it is now",
        proposal.id,
        len(proposal.based_on),
        proposal.ontology,
    )
    return graph, fingerprint


def _deleted_since(
    workspace: Workspace, proposal: Proposal, additions: Graph, changed: Graph
) -> list[tuple[str, str]]:
    """Find the things a proposal newly refers to that were deleted after it was proposed.

    The proposal is an addition or a rewrite: both put statements in.
    ``additions`` are the statements the proposal puts in, and ``changed`` is
    the ontology with them put in (what ``try_change`` returns).

    An addition may name a thing that the ontology does not declare: a
    parent class from another ontology is an ordinary case. So "is not
    declared" is not enough. What is looked for is a thing that *was*
    declared (it had a statement saying what sort of thing it is, such as
    ``a owl:Class``) and whose declaration an accepted proposal took out
    after this proposal was made. Every accepted proposal keeps what it took
    out, and the change log says when it was accepted: no other record is
    needed.

    Returns:
        A pair for each such thing, in order of IRI: the IRI, and the id of
        the proposal that took its declaration out.

    Raises:
        ProposalError: if the change log, or an accepted proposal, cannot be read.
    """

    # The named things the addition mentions that are not declared, even
    # with the addition put in.
    mentioned = {term for statement in additions for term in statement if isinstance(term, URIRef)}
    undeclared = {thing for thing in mentioned if (thing, RDF.type, None) not in changed}
    if not undeclared:
        return []

    # Go through the changes accepted on this ontology since the proposal was
    # made, and see whether one of them took the declaration of such a thing out.
    store = ProposalStore(workspace.proposals_dir)
    taken_out_by: dict[str, str] = {}
    for decision in read_change_log(workspace.change_log):
        if decision.ontology != proposal.ontology or decision.decision != "accepted":
            continue
        if decision.time <= proposal.created_at:
            continue  # accepted before this proposal was made
        taken_out = statements_of(list(store.get(decision.proposal).removals))
        for thing in undeclared:
            if (thing, RDF.type, None) in taken_out:
                taken_out_by[str(thing)] = decision.proposal
    return sorted(taken_out_by.items())


def _units_in_short(units: list[list[Triple]], ontology: Graph) -> str:
    """Name a few pieces of an ontology in one line: the first three, then how many more.

    Example: ``:Essay a owl:Class; :Essay rdfs:label "Essay"@en; and 2 more``.
    """

    in_words = sorted(_unit_in_short(unit, ontology) for unit in units)
    shown = "; ".join(in_words[:3])
    if len(in_words) > 3:
        shown += f"; and {len(in_words) - 3} more"
    return shown


def _unit_in_short(unit: list[Triple], ontology: Graph) -> str:
    """Write one plain statement, or one formula, the way a block shows it, on one line.

    Example: ``:Poem rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :writes ]``.
    """

    # Write the statements as Turtle, with the short names of the ontology.
    statements = as_graph(unit)
    for prefix, namespace in ontology.namespaces():
        statements.bind(prefix, namespace)
    turtle = statements.serialize(format="turtle")

    # Turtle begins with "@prefix" lines and spreads a formula over several
    # lines. Leave the first out, put the rest on one line, and drop the full
    # stop at the end. (A text of several lines comes out on one line too:
    # this is for a message, not for reading back.)
    lines = [
        line.strip()
        for line in turtle.splitlines()
        if line.strip() and not line.startswith("@prefix")
    ]
    return " ".join(lines).removesuffix(".").rstrip()


def _record(
    workspace: Workspace,
    store: ProposalStore,
    proposal: Proposal,
    decision: Literal["accepted", "rejected"],
    decided_by: str,
    *,
    reason: str = "",
    asked_by: str = "",
    mode: str = "",
    judgement: str = "",
    fingerprint_before: str = "",
    fingerprint_after: str = "",
) -> Proposal:
    """Write a decision into the proposal and add a line to the change log."""

    now = datetime.now(UTC)

    # `model_copy(update=...)` makes a copy with some fields replaced; the
    # record itself cannot be changed.
    decided = proposal.model_copy(
        update={
            "status": decision,
            "decided_by": decided_by,
            "decided_at": now,
            "reason": reason,
            "asked_by": asked_by,
            "mode": mode,
            "judgement": judgement,
            "fingerprint_before": fingerprint_before,
            "fingerprint_after": fingerprint_after,
        }
    )
    store.save(decided)

    append_to_change_log(
        workspace.change_log,
        Decision(
            time=now,
            proposal=proposal.id,
            ontology=proposal.ontology,
            decision=decision,
            by=decided_by,
            reason=reason,
            asked_by=asked_by,
            mode=mode,
            judgement=judgement,
            fingerprint_before=fingerprint_before,
            fingerprint_after=fingerprint_after,
        ),
    )
    return decided
