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

The check also looks for copies that a sync program left among the files of
the project (``copies_left_by_a_sync``). Such a copy is not read as a record,
but it may hold a change that the file beside it lacks.

This module only looks. It returns its findings as sentences.
``check_as_text`` puts the findings of every ontology of a project into one
text; the command ``semantic-agent check`` and the chat's ``/check`` both
print it.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from rdflib import Graph
from rdflib.compare import isomorphic

from semantic_agent.alignments import AlignmentStore
from semantic_agent.debug import DETAIL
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
from semantic_agent.state import read_state, shown_path, state_in_short, state_of

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology import Removal
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


# What Syncthing puts into the name of a copy, between the name and the
# ending: "b-98a5653ef1.sync-conflict-20261129-101500-ABCDEFG.json". It keeps
# such a copy when the same file was changed on two machines.
_SYNC_COPY_MARK = re.compile(r"\.sync-conflict-[A-Za-z0-9-]+")


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Finding:
    """One thing the check found out about an ontology."""

    ok: bool  # False for a problem
    text: str  # the finding, in words


def check_ontology(workspace: Workspace, name: str) -> list[Finding]:
    """Check the ontology called ``name`` and return what was found, in order."""

    findings = []
    started = monotonic()  # for the debug log: how long the check takes

    # 1. Which file is it read from, and is that file there?
    source = workspace.ontology_source(name)
    if not source.is_file():
        log.debug("'%s': its file %s is not there; nothing else can be checked", name, source)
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

    problems = sum(1 for finding in findings if not finding.ok)
    log.debug(
        "checked '%s': %d finding(s), %d of them a problem (%.2f s)",
        name,
        len(findings),
        problems,
        monotonic() - started,
    )
    return findings


def check_as_text(workspace: Workspace) -> tuple[str, str | None]:
    """Check every ontology of a project and write what was found as text.

    The command ``check`` and the chat's ``/check`` both print this, so that
    the two cannot drift apart. The text looks like this::

        library
          ok       read from the tool's own copy, .semantic-space/ontologies/library/base.ttl
          PROBLEM  the removed list lacks 1 entry that accepted proposals call for

    Returns:
        Two things.

        The text: the name of each ontology with its findings below it and,
        when nothing is wrong, a closing sentence that says so.

        The problem: ``None`` when nothing is wrong, otherwise one sentence
        that says how many problems were found. It is kept apart from the
        text because it is an error: the command prints it as one, and ends
        with status 1.
    """

    lines = []
    problems = 0

    if not workspace.config.ontologies:
        lines.append("The project has no ontologies yet.")
        # There is no ontology to compare with state.json. But every command
        # reads that file, so one that cannot be read is still a problem.
        try:
            read_state(workspace)
        except SemanticAgentError as error:
            lines.append(f"  PROBLEM  {error}")
            problems += 1

    for name in sorted(workspace.config.ontologies):
        lines.append(name)
        for finding in check_ontology(workspace, name):
            mark = "ok     " if finding.ok else "PROBLEM"
            lines.append(f"  {mark}  {finding.text}")
            if not finding.ok:
                problems += 1

    # The alignments, under a heading of their own: an alignment is between
    # two ontologies, not of one. Nothing is said while all can be read.
    try:
        AlignmentStore(workspace.alignments_dir).all()
    except SemanticAgentError as error:
        lines.append("alignments")
        lines.append(f"  PROBLEM  {error}")
        problems += 1

    # Copies that a sync program left, under a heading of their own: they
    # belong to the project, not to one ontology.
    copies = copies_left_by_a_sync(workspace)
    if copies:
        lines.append("copies left by a sync program")
        for finding in copies:
            lines.append(f"  PROBLEM  {finding.text}")
            problems += 1

    if problems > 0:
        return "\n".join(lines), f"{problems} problem(s) found; nothing was changed"

    if workspace.config.ontologies:
        lines.append("Everything is as recorded.")
    return "\n".join(lines), None


def copies_left_by_a_sync(workspace: Workspace) -> list[Finding]:
    """Find the copies that a sync program left among the files of a project.

    When the same file was changed on two machines, Syncthing keeps both:
    the file, and a copy with ".sync-conflict-..." in its name. The tool
    does not read such a copy as a block, a proposal or anything else. But
    the copy may hold what one machine wrote, a verification for example,
    and the file beside it may lack that. So each copy is a problem for a
    person to look at.

    Every folder of the project's workspace is searched but the cache, which
    is one machine's own state and is made anew when needed.

    Returns:
        One finding for each copy, in order of path. Each says which file to
        compare the copy with.
    """

    findings = []
    for copy in sorted(workspace.space.rglob("*.sync-conflict-*")):
        if not copy.is_file() or workspace.cache_dir in copy.parents:
            continue
        # The name of the file it is a copy of: the same name without the mark.
        original = copy.with_name(_SYNC_COPY_MARK.sub("", copy.name))
        shown = shown_path(copy, workspace)
        if original.is_file():
            text = f"{shown}: compare it with {original.name}, then remove it"
        else:
            text = (
                f"{shown}: {original.name}, which it is a copy of, is not there. "
                "Look at the copy, then rename it or remove it"
            )
        findings.append(Finding(False, text))

    log.log(DETAIL, "looked for copies left by a sync program: %d found", len(findings))
    return findings


def replay(workspace: Workspace, name: str) -> tuple[list[Removal], Graph, list[str]]:
    """Carry every accepted change of an ontology out again, in memory.

    Starts from the file the ontology is read from, with nothing removed and
    nothing added, and goes through the accepted proposals in the order of
    the change log.

    Returns:
        What the removed list should hold, what the overlay should hold, and
        a sentence for every proposal that could not be carried out again,
        or whose own record does not say what the change log says of it.

    Raises:
        OntologyError: if the ontology's file cannot be read.
        ProposalError: if the change log cannot be read.
    """

    # The three parts of the ontology, as they were before any change.
    original, _fingerprint = load_graph(workspace.ontology_source(name))
    added = Graph()
    removed_list: list[Removal] = []

    troubles = []
    carried_out = 0  # for the debug log: how many accepted proposals there were
    store = ProposalStore(workspace.proposals_dir)
    for decision in read_change_log(workspace.change_log):
        if decision.ontology != name or decision.decision != "accepted":
            continue
        carried_out += 1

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

        # The proposal's own record must say what the change log says of it.
        # The change is carried out all the same: the log is what gives the
        # order of the changes, and so only this disagreement is reported.
        if proposal.status != "accepted" or proposal.ontology != name:
            troubles.append(
                f"the change log says that proposal {proposal.id} was accepted on '{name}'; "
                f"the proposal itself says: {proposal.status}, on '{proposal.ontology}'"
            )

        matched_nothing = carry_out(original, added, removed_list, removals, additions)
        if matched_nothing:
            troubles.append(
                f"accepted proposal {proposal.id} removes {len(matched_nothing)} thing(s) "
                "that the ontology does not hold at that point"
            )

    log.log(
        DETAIL,
        "'%s': carried its %d accepted proposal(s) out again, from the file alone: they give "
        "a removed list of %d entries and an overlay of %d statements; %d gave trouble",
        name,
        carried_out,
        len(removed_list),
        len(added),
        len(troubles),
    )
    return removed_list, added, troubles


def _compare_with_the_record(workspace: Workspace, name: str) -> list[Finding]:
    """Compare the removed list and the overlay with what the accepted proposals give."""

    expected_removed, expected_added, troubles = replay(workspace, name)
    findings = [Finding(False, trouble) for trouble in troubles]
    count = accepted_changes(workspace, name)

    # The removed list. Two lists are the same if they hold the same
    # entries in the same order. The order matters: entries are applied one
    # after the other, and an entry that takes a thing out of every group
    # has to come after the entries that remove a group whole (see
    # `_removals_for_mentions` in proposals/make.py). An entry is compared
    # as its JSON text, which says everything about it.
    removed_file = workspace.ontology_removed(name)
    actual_removed = read_removals(removed_file) if removed_file.exists() else []
    expected_entries = [entry.model_dump_json() for entry in expected_removed]
    actual_entries = [entry.model_dump_json() for entry in actual_removed]
    # First, which entries each list holds. A `Counter` counts how often
    # each entry occurs, so an entry that is there twice is noticed too;
    # subtracting one counter from another leaves what the first has more of.
    unexplained = sum((Counter(actual_entries) - Counter(expected_entries)).values())
    missing = sum((Counter(expected_entries) - Counter(actual_entries)).values())
    # Then, if both hold the same entries, their order.
    wrong_order = not unexplained and not missing and actual_entries != expected_entries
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
    if wrong_order:
        findings.append(
            Finding(
                False,
                "the removed list holds its entries in another order than the accepted "
                "proposals give them",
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
    log.log(
        DETAIL,
        "'%s': the removed list holds %d entries, %d of them unexplained, and lacks %d; "
        "the overlay holds %d statements, which are %s the accepted proposals give",
        name,
        len(actual_entries),
        unexplained,
        missing,
        len(actual_added),
        "not the ones" if overlay_differs else "the ones",
    )
    if overlay_differs:
        findings.append(
            Finding(
                False,
                f"the overlay holds {len(actual_added)} statement(s); the accepted proposals "
                f"give {len(expected_added)}, and they are not the same statements",
            )
        )

    removed_list_differs = unexplained > 0 or missing > 0 or wrong_order
    if not troubles and not removed_list_differs and not overlay_differs:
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
    count = accepted_changes(workspace, name)
    if recorded is None and count > 0:
        # Every accepted change writes the entry, so it has gone missing.
        return [
            Finding(
                False,
                f"nothing is recorded about it in state.json, though {count} change(s) "
                "were accepted on it",
            )
        ]
    if recorded is None:
        # Nothing was recorded, so nothing can differ. This is the case for
        # an ontology declared by hand on which no change was accepted yet.
        return [Finding(True, "nothing is recorded about it in state.json yet")]

    now = state_of(workspace, name, changes=count)
    log.log(
        DETAIL,
        "'%s': state.json recorded %s; the files and the change log give %s",
        name,
        state_in_short(recorded),
        state_in_short(now),
    )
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
