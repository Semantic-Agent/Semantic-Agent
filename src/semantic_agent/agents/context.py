"""The context builder: what a model is told before it starts.

A model knows only what it is sent. This file decides what that is. There
are two parts, kept apart on purpose:

* **The instructions** are the same for every run of an agent: the base
  text every model gets, the agent's own text, and how to end. They are
  plain Markdown files in ``prompts/``. Because they never change from run
  to run, a provider can keep them and charge less for sending them again.
* **The briefing** is about this workspace: notes the user wrote, a short
  outline of each ontology, and what the memories hold. It goes in front
  of the goal, in the first message.

Everything here is short on purpose. The model can ask for more with its
tools; what it is handed up front is only enough to know where to look.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.blocks import BlockStore
from semantic_agent.ontology.records import short_name
from semantic_agent.prompts import read_prompt
from semantic_agent.proposals import ProposalStore

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology import Ontology
    from semantic_agent.workspace import Workspace

# The file in a workspace that the user may write for the agents: what the
# ontologies are for, which language to answer in, house rules.
NOTES_FILE = "NOTES.md"

# How much of the notes file is passed on, in characters. The briefing is
# sent with every run and chat, so it has to stay short.
_NOTES_LIMIT = 4000

# How many top classes and properties an outline names at most.
_OUTLINE_ITEMS = 8


def instructions_for(agent_name: str, ending: str = "ending-run") -> str:
    """Return the instructions of an agent: base text, the agent's own text, how to end.

    ``ending`` names the prompt file that says how the work ends; a run and
    a chat end differently.
    """

    return "\n\n".join([read_prompt("base"), read_prompt(agent_name), read_prompt(ending)])


def briefing(workspace: Workspace) -> str:
    """Return the text about this workspace that goes in front of the goal."""

    parts = []

    # 1. What the user wrote for the agents, if anything.
    notes = workspace.root / NOTES_FILE
    if notes.exists():
        text = notes.read_text(encoding="utf-8").strip()
        if len(text) > _NOTES_LIMIT:
            text = text[:_NOTES_LIMIT] + f"\n(The notes go on; {NOTES_FILE} is cut here.)"
        if text:
            parts.append("Notes from the user:\n" + text)

    # 2. A short outline of each ontology.
    for name in sorted(workspace.config.ontologies):
        snapshot = workspace.load_snapshot(name)
        parts.append(outline(snapshot.ontology, name))
    if not workspace.config.ontologies:
        parts.append("The workspace has no ontologies yet.")

    # 3. What the two memories hold.
    parts.append(memory_summary(workspace))

    return "\n\n".join(parts)


def outline(ontology: Ontology, name: str) -> str:
    """Describe an ontology in a few lines: its size, top classes and main properties."""

    lines = [
        f"Ontology {name}  <{ontology.iri or 'no IRI'}>  fingerprint {ontology.content_hash[:8]}",
        f"  {len(ontology.classes)} classes, {len(ontology.properties)} properties, "
        f"{len(ontology.individuals)} individuals",
    ]

    # Which languages the labels are in, e.g. "en, pt".
    languages: set[str] = set()
    for record in ontology.classes.values():
        languages.update(label.language for label in record.labels if label.language)
    if languages:
        lines.append("  labels in: " + ", ".join(sorted(languages)))

    # The top classes: those with no parent in this ontology. Each is shown
    # with the number of classes below it, at any depth. Those with the most
    # below them come first: they are the ones to start from.
    children_of: dict[str, list[str]] = {}
    for record in ontology.classes.values():
        for parent in record.parents:
            children_of.setdefault(parent, []).append(record.iri)
    top = [record.iri for record in ontology.classes.values() if not record.parents]
    below = {iri: _count_below(iri, children_of) for iri in top}
    top.sort(key=lambda iri: (-below[iri], short_name(iri)))
    with_classes_below = [iri for iri in top if below[iri] > 0]
    if with_classes_below:
        shown = [f"{short_name(iri)} ({below[iri]} below it)" for iri in with_classes_below]
        lines.append(
            "  top classes: "
            + ", ".join(shown[:_OUTLINE_ITEMS])
            + _and_more(len(with_classes_below))
        )
    alone = len(top) - len(with_classes_below)
    if alone:
        lines.append(f"  {alone} more classes have no parent and nothing below them")

    # An ontology with a single root (CIDOC-CRM has E1 CRM Entity) says
    # little by its top class alone, so the next level is shown as well.
    if len(with_classes_below) == 1:
        root = with_classes_below[0]
        children = children_of[root]
        size = {iri: _count_below(iri, children_of) for iri in children}
        children.sort(key=lambda iri: (-size[iri], short_name(iri)))
        shown = [
            f"{short_name(iri)} ({size[iri]} below it)" if size[iri] else short_name(iri)
            for iri in children[:_OUTLINE_ITEMS]
        ]
        lines.append(
            f"  directly under {short_name(root)}: " + ", ".join(shown) + _and_more(len(children))
        )

    # The properties that link classes, with where they lead from and to.
    links = []
    for prop in ontology.properties.values():
        if prop.domains and prop.ranges:
            domain = short_name(prop.domains[0])
            range_ = short_name(prop.ranges[0])
            links.append(f"{short_name(prop.iri)} ({domain} to {range_})")
    if len(links) > _OUTLINE_ITEMS:
        # Too many to list; a list of the first few by name would mislead.
        lines.append(
            f"  {len(links)} properties link classes; describe_entity on a class lists "
            "the ones that start or end there"
        )
    elif links:
        lines.append("  properties: " + ", ".join(sorted(links)))

    return "\n".join(lines)


def memory_summary(workspace: Workspace) -> str:
    """Say in two lines what the short-term and the long-term memory hold."""

    blocks = BlockStore(workspace.blocks_dir).all()
    written = sum(1 for block in blocks if block.selector.kind == "written")
    verified = sum(1 for block in blocks for version in block.versions if version.verified)
    proposals = ProposalStore(workspace.proposals_dir).all()
    decided = sum(1 for proposal in proposals if proposal.status != "proposed")
    waiting = len(proposals) - decided

    return (
        f"Short-term memory: {len(blocks)} blocks, {written} of them written; "
        f"{waiting} proposals waiting for a decision.\n"
        f"Long-term memory: {verified} verified block versions, {decided} decided proposals."
    )


def _count_below(iri: str, children_of: dict[str, list[str]]) -> int:
    """Count the classes below a class, at any depth."""

    seen: set[str] = set()
    to_visit = list(children_of.get(iri, []))
    while to_visit:
        child = to_visit.pop()
        if child in seen:
            continue  # reached by two paths, or a loop in a damaged file
        seen.add(child)
        to_visit.extend(children_of.get(child, []))
    return len(seen)


def _and_more(total: int) -> str:
    """Return ", and N more" if a list was cut short, or ""."""

    if total > _OUTLINE_ITEMS:
        return f", and {total - _OUTLINE_ITEMS} more"
    return ""
