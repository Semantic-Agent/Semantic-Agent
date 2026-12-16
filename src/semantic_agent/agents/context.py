"""The context builder: what a model is told before it starts.

A model knows only what it is sent. This file decides what that is. There
are two parts, kept apart on purpose:

* **The instructions** are the same for every run of an agent: the base
  text every model gets, the agent's own text, and how to end. They are
  plain Markdown files in ``prompts/``. Because they never change from run
  to run, a provider can keep them and charge less for sending them again.
* **The briefing** is about this workspace: notes the user wrote, an
  outline of each ontology with its class hierarchy, and what the memories
  hold. It goes in front of the goal, in the first message.

The user's notes are files called ``AGENTS.md``. There can be two: one in
the system workspace, for everything the user works on, and one in the
project folder, for this project. Both are passed on, the general one
first.

The briefing has a size limit on purpose. The model can ask for more with
its tools; what it is handed up front is enough to know where to look.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.blocks import BlockStore
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology.formats import read_text_file
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.tree import class_tree, classes_standing_alone
from semantic_agent.prompts import read_prompt
from semantic_agent.proposals import ProposalStore
from semantic_agent.system import system_dir

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

    from semantic_agent.ontology import Ontology
    from semantic_agent.workspace import Workspace

# The file the user may write for the agents: what the ontologies are for,
# which language to answer in, house rules. It is looked for in the system
# workspace and in the project folder. The name is the one other tools
# that work with agents use too.
NOTES_FILE = "AGENTS.md"

# How much of one notes file is passed on, in characters. The briefing is
# sent with every run and chat, so it has to stay short.
_NOTES_LIMIT = 4000

# How many names a list in an outline holds at most (lone classes, properties).
_OUTLINE_ITEMS = 8


def instructions_for(agent_name: str, ending: str = "ending-run", *, notes: bool = False) -> str:
    """Return the instructions of an agent: base text, the agent's own text, how to end.

    ``ending`` names the prompt file that says how the work ends; a run and
    a chat end differently. With ``notes``, what the agent is told about the
    notes it keeps follows its own text (``<agent>-notes.md``).
    """

    parts = ["base", agent_name, *([f"{agent_name}-notes"] if notes else []), ending]
    return "\n\n".join(read_prompt(part) for part in parts)


def briefing(workspace: Workspace) -> str:
    """Return the text about this workspace that goes in front of the goal.

    Raises:
        SemanticAgentError: if a notes file or an ontology cannot be read.
    """

    parts = []

    # 1. What the user wrote for the agents, if anything: first the notes
    #    for all their work, then the notes for this workspace. The more
    #    particular ones come last, so that they are what the model read last.
    #    (A project that has turned the system workspace off gets only
    #    its own.)
    general = _notes_in(system_dir() / NOTES_FILE) if workspace.uses_system else ""
    if general:
        parts.append("Notes from the user, for all their work:\n" + general)
    particular = _notes_in(workspace.root / NOTES_FILE)
    if particular:
        parts.append("Notes from the user, for this workspace:\n" + particular)

    # 2. A short outline of each ontology.
    for name in sorted(workspace.config.ontologies):
        snapshot = workspace.load_snapshot(name)
        parts.append(
            outline(
                snapshot.ontology,
                name,
                workspace.settings.agents.outline_classes,
                iri=workspace.iri_of(name, snapshot.ontology),
            )
        )
    if not workspace.config.ontologies:
        parts.append("The workspace has no ontologies yet.")

    # 3. What the two memories hold.
    parts.append(memory_summary(workspace))

    return "\n\n".join(parts)


def _notes_in(path: Path) -> str:
    """Return the text of a notes file, cut if it is long. Empty if there is no such file.

    Raises:
        SemanticAgentError: if the file is there but cannot be read, or is
            not text in UTF-8. (The notes belong to no part of the program
            that has an error class of its own, so it is the general one.)
    """

    try:
        text = read_text_file(path, SemanticAgentError).strip()
    except FileNotFoundError:
        return ""
    if len(text) > _NOTES_LIMIT:
        text = text[:_NOTES_LIMIT] + f"\n(The notes go on; {NOTES_FILE} is cut here.)"
    return text


def outline(
    ontology: Ontology, name: str, max_tree_lines: int = 150, *, iri: str | None = None
) -> str:
    """Describe an ontology: its size, its class hierarchy, and its properties in brief.

    ``max_tree_lines`` limits how much of the class hierarchy is shown (see
    ``class_tree`` in ``ontology/tree.py``); 0 leaves it out. ``iri`` is
    the address the ontology is named by, where the project says it (see
    ``Workspace.iri_of``); without it, the address its file states is shown.
    """

    lines = [
        f"Ontology {name}  <{iri or ontology.iri or 'no IRI'}>  "
        f"fingerprint {ontology.content_hash[:8]}",
        f"  {len(ontology.classes)} classes, {len(ontology.properties)} properties, "
        f"{len(ontology.individuals)} individuals",
    ]

    # Which languages the labels are in, e.g. "en, pt".
    languages: set[str] = set()
    for record in ontology.classes.values():
        languages.update(label.language for label in record.labels if label.language)
    if languages:
        lines.append("  labels in: " + ", ".join(sorted(languages)))

    # The class hierarchy, as an indented tree.
    if max_tree_lines > 0:
        tree = class_tree(ontology, max_lines=max_tree_lines)
        if tree.lines:
            if tree.complete:
                lines.append("  class hierarchy (complete; a class is indented under its parent):")
            else:
                lines.append(
                    f"  class hierarchy (the first {tree.levels} of {tree.all_levels} levels, "
                    f"{tree.shown} of {tree.total} classes; class_tree shows any part in full):"
                )
            lines.extend("    " + line for line in tree.lines)

    # Classes that stand alone: no parent and nothing below them. The tree
    # has no line for them, so the first few are named here. (The class_tree
    # tool lists them all.)
    # (A thing is named by the last part of its IRI, and with its label
    # beside it where that name is an id: see ``ontology/names.py``.)
    alone = [name_in(ontology, iri) for iri in classes_standing_alone(ontology)]
    if alone:
        lines.append(
            "  classes with no parent and nothing below them: "
            + ", ".join(alone[:_OUTLINE_ITEMS])
            + _and_more(len(alone))
        )

    # The properties that link classes, each with its domain and its range.
    links = []
    for prop in ontology.properties.values():
        if prop.domains and prop.ranges:
            domain = name_in(ontology, prop.domains[0])
            range_ = name_in(ontology, prop.ranges[0])
            links.append(f"{name_in(ontology, prop.iri)} (domain {domain}, range {range_})")
    if len(links) > _OUTLINE_ITEMS:
        # Too many to list; a list of the first few by name would mislead.
        lines.append(
            f"  {len(links)} properties link classes; describe_entity on a class lists "
            "the ones it is the domain or the range of"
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


def _and_more(total: int) -> str:
    """Return ", and N more" if a list was cut short, or ""."""

    if total > _OUTLINE_ITEMS:
        return f", and {total - _OUTLINE_ITEMS} more"
    return ""
