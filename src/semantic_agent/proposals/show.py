"""Show a proposal, and the change log, as text.

``proposal_as_text``: the command line (``cli_proposal.py``) and the agent
tools (``tools/proposal_tools.py``) both use it, so that a person and a
language model are shown a proposal in exactly the same way: what it takes
out, and what it puts in.

``history_as_text``: the change log, one decision per line. The command
``proposal history`` and the chat's ``/history`` both print it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rdflib import Graph

from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology import OntologyError, read_turtle, statements_of

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.proposals.model import Decision, Proposal
    from semantic_agent.workspace import Workspace

# What each kind of proposal does, in plain words.
_KIND_IN_WORDS = {
    "add": "add new statements",
    "remove": "remove the statements of a block",
    "replace": "replace a block by a rewritten version",
}


def proposal_as_text(workspace: Workspace, proposal: Proposal) -> str:
    """Write a proposal as text: a few lines about it, then what it takes out and puts in."""

    lines = [
        f"Proposal {proposal.id}  ({proposal.status})",
        f"  ontology: {proposal.ontology}",
        f"  change:   {_KIND_IN_WORDS[proposal.kind]}",
    ]
    if proposal.based_on:
        lines.append("  based on: " + ", ".join(proposal.based_on))
    made = proposal.created_at.strftime("%Y-%m-%d %H:%M")
    lines.append(f"  made by:  {proposal.created_by}, {made}")
    if proposal.note:
        lines.append(f"  note:     {proposal.note}")

    # The ontology is only needed for its prefixes, so that statements are
    # written with short names (":Margherita"). If it cannot be read any
    # more, full IRIs are written instead.
    try:
        ontology, _fingerprint = workspace.load_graph(proposal.ontology)
    except SemanticAgentError:
        ontology = Graph()

    # What is taken out: the statements, then the groups that are shortened.
    taken_out = statements_of(list(proposal.removals))
    if len(taken_out) > 0:
        for prefix, namespace in ontology.namespaces():
            taken_out.bind(prefix, namespace)
        lines += ["", f"Takes out {len(taken_out)} statements:", ""]
        lines.append(taken_out.serialize(format="turtle").strip())
    for removal in proposal.removals:
        if removal.kind == "member":
            lines.append("")
            lines.append(
                f"Takes <{removal.member}> out of every group it is a member of "
                "(such as a group of disjoint classes); the rest of each group stays."
            )

    # What is put in.
    if proposal.additions:
        try:
            count = len(read_turtle(proposal.additions, ontology))
        except OntologyError:
            count = 0
        lines += ["", f"Puts in {count} statements:", ""]
        lines.append(proposal.additions.strip())

    return "\n".join(lines)


def history_as_text(decisions: Sequence[Decision]) -> str:
    """Write the change log as text: one decision per line, oldest first.

    ``decisions`` are the lines of the change log, as ``read_change_log``
    returns them. A line looks like this::

        2026-11-18 10:32  p-0d0162bffa  accepted  library  by ann  e461193e0971 -> 7c2f9a41b0de

    An accepted proposal changed the ontology, so its line ends with the
    ontology's fingerprint before and after. A reason is added in brackets.
    A decision the assistant made at its own judgement, in auto mode, says
    so in place of a person's name, and its reason follows as "judged: ...".
    """

    lines = []
    for decision in decisions:
        who = "the assistant in auto mode" if decision.judgement else decision.by
        line = (
            f"{decision.time.strftime('%Y-%m-%d %H:%M')}  {decision.proposal}  "
            f"{decision.decision}  {decision.ontology}  by {who}"
        )
        if decision.decision == "accepted":
            # The fingerprints are long; their first 12 characters are enough to compare.
            line += f"  {decision.fingerprint_before[:12]} -> {decision.fingerprint_after[:12]}"
        if decision.reason:
            line += f"  ({decision.reason})"
        if decision.judgement:
            line += f"  (judged: {decision.judgement})"
        lines.append(line)

    if not lines:
        return "No changes yet."
    return "\n".join(lines)
