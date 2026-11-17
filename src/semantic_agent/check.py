"""Check that the files of a project say what its records say. Nothing is changed.

An ontology in a project is the file it is read from, plus every change that
was accepted since. The accepted changes are written out in two files, the
removed list and the overlay. But the *record* of them is elsewhere: each
accepted proposal keeps exactly what it took out and put in, and the change
log keeps their order. So the two files can be worked out again from the
record, and compared with what is on disk::

    the file the ontology is read from
      + accepted proposal 1, 2, 3 ... in the order of the change log   (``replay``)
      = what the removed list and the overlay should hold
      compared with what they do hold                                  (``check_ontology``)

A difference means a file was edited by hand, a change was interrupted, or a
record is missing. ``check_ontology`` also compares the ontology with its
entry in ``state.json`` (see ``state.py``).

This module only looks. It returns its findings as sentences; the command
``semantic-agent check`` prints them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from rdflib import Graph
from rdflib.compare import isomorphic

from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology import (
    OntologyError,
    carry_out,
    load_graph,
    read_removals,
    read_turtle,
)
from semantic_agent.proposals.decide import accepted_changes
from semantic_agent.proposals.store import ProposalStore, read_change_log
from semantic_agent.state import read_state, shown_path, state_of

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology import Removal
    from semantic_agent.workspace import Workspace


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Finding:
    """One thing the check found out about an ontology."""

    ok: bool  # False for a problem
    text: str  # the finding, in words


def check_ontology(workspace: Workspace, name: str) -> list[Finding]:
    """Check the ontology called ``name`` and return what was found, in order."""

    findings = []

    # 1. Which file is it read from, and is that file there?
    source = workspace.ontology_source(name)
    if not source.is_file():
        return [Finding(False, f"its file {shown_path(source, workspace)} is not there")]
    if source == workspace.ontology_base(name):
        findings.append(
            Finding(True, f"read from the tool's own copy, {shown_path(source, workspace)}")
        )
    else:
        findings.append(
            Finding(
                True,
                f"read from your file {shown_path(source, workspace)} directly; "
                "'semantic-agent add' is what takes a copy",
            )
        )

    # 2. Do the two change files hold what the accepted proposals say?
    try:
        findings.extend(_compare_with_the_record(workspace, name))
    except SemanticAgentError as error:
        # A file or a record cannot be read at all.
        findings.append(Finding(False, str(error)))

    # 3. Is the ontology as state.json recorded it?
    try:
        findings.extend(_compare_with_the_summary(workspace, name))
    except SemanticAgentError as error:
        findings.append(Finding(False, str(error)))

    return findings


def replay(workspace: Workspace, name: str) -> tuple[list[Removal], Graph, list[str]]:
    """Carry every accepted change of an ontology out again, in memory.

    Starts from the file the ontology is read from, with nothing removed and
    nothing added, and goes through the accepted proposals in the order of
    the change log.

    Returns:
        What the removed list should hold, what the overlay should hold, and
        a sentence for every proposal that could not be carried out again.

    Raises:
        OntologyError: if the ontology's file cannot be read.
        ProposalError: if the change log cannot be read.
    """

    # The three parts of the ontology, as they were before any change.
    original, _fingerprint = load_graph(workspace.ontology_source(name))
    added = Graph()
    removed_list: list[Removal] = []

    troubles = []
    store = ProposalStore(workspace.proposals_dir)
    for decision in read_change_log(workspace.change_log):
        if decision.ontology != name or decision.decision != "accepted":
            continue

        try:
            proposal = store.get(decision.proposal)
            # As when it was accepted: every removal carries the proposal's
            # id, and the Turtle may use the ontology's prefixes.
            removals = [
                removal.model_copy(update={"proposal": proposal.id})
                for removal in proposal.removals
            ]
            additions = read_turtle(proposal.additions, original)
        except SemanticAgentError as error:
            troubles.append(f"accepted proposal {decision.proposal} cannot be read: {error}")
            continue

        matched_nothing = carry_out(original, added, removed_list, removals, additions)
        if matched_nothing:
            troubles.append(
                f"accepted proposal {proposal.id} removes {len(matched_nothing)} thing(s) "
                "that the ontology does not hold at that point"
            )

    return removed_list, added, troubles


def _compare_with_the_record(workspace: Workspace, name: str) -> list[Finding]:
    """Compare the removed list and the overlay with what the accepted proposals give."""

    expected_removed, expected_added, troubles = replay(workspace, name)
    findings = [Finding(False, trouble) for trouble in troubles]
    count = accepted_changes(workspace, name)

    # The removed list. Two lists are the same if they hold the same
    # entries; the order does not matter. An entry is compared as its JSON
    # text, which says everything about it.
    removed_file = workspace.ontology_removed(name)
    actual_removed = read_removals(removed_file) if removed_file.exists() else []
    expected_entries = {entry.model_dump_json() for entry in expected_removed}
    actual_entries = {entry.model_dump_json() for entry in actual_removed}
    unexplained = len(actual_entries - expected_entries)
    missing = len(expected_entries - actual_entries)
    if unexplained:
        findings.append(
            Finding(
                False,
                f"the removed list holds {unexplained} entr{'y' if unexplained == 1 else 'ies'} "
                "that no accepted proposal explains",
            )
        )
    if missing:
        findings.append(
            Finding(
                False,
                f"the removed list lacks {missing} entr{'y' if missing == 1 else 'ies'} "
                "that accepted proposals call for",
            )
        )

    # The overlay. `isomorphic` compares two sets of statements and treats
    # nameless nodes correctly: their made-up labels differ from one reading
    # to the next, so a plain comparison would not do.
    overlay_file = workspace.ontology_overlay(name)
    actual_added = Graph()
    if overlay_file.exists():
        try:
            actual_added.parse(overlay_file, format="turtle")
        except Exception as error:
            # rdflib raises several different error types for bad Turtle.
            msg = f"cannot parse {overlay_file}: {error}"
            raise OntologyError(msg) from error
    overlay_differs = not isomorphic(actual_added, expected_added)
    if overlay_differs:
        findings.append(
            Finding(
                False,
                f"the overlay holds {len(actual_added)} statement(s); the accepted proposals "
                f"give {len(expected_added)}, and they are not the same statements",
            )
        )

    if not troubles and not unexplained and not missing and not overlay_differs:
        findings.append(
            Finding(
                True,
                f"{count} accepted change(s); carried out again, they give exactly the "
                "removed list and the overlay that are there",
            )
        )
    return findings


def _compare_with_the_summary(workspace: Workspace, name: str) -> list[Finding]:
    """Compare the ontology with its entry in ``state.json``."""

    state = read_state(workspace)
    recorded = None if state is None else state.ontologies.get(name)
    if recorded is None:
        # Nothing was recorded, so nothing can differ. This is the case for
        # an ontology declared by hand on which no change was accepted yet.
        return [Finding(True, "nothing is recorded about it in state.json yet")]

    now = state_of(workspace, name, changes=accepted_changes(workspace, name))
    findings = []
    if now.base != recorded.base:
        findings.append(
            Finding(False, "the file it is read from is not the one recorded in state.json")
        )
    elif now.current != recorded.current:
        findings.append(
            Finding(False, "its removed list or overlay is not as recorded in state.json")
        )
    if now.changes != recorded.changes:
        findings.append(
            Finding(
                False,
                f"the change log has {now.changes} accepted change(s) for it; "
                f"state.json recorded {recorded.changes}",
            )
        )
    if not findings:
        findings.append(Finding(True, "as recorded in state.json"))
    return findings
