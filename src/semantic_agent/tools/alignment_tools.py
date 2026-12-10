"""Tools about alignments: keep one, list them, show one.

An alignment is a record of pairs between two ontologies of the project
(see the ``alignments/`` folder). Three tools:

* ``save_alignment``   keep pairs between two ontologies as an alignment
* ``list_alignments``  the alignments of the project, one line each
* ``show_alignment``   one alignment with its pairs

``save_alignment`` makes something that waits for a person's yes, as a
proposal does: every pair it keeps is "proposed", and nothing in either
ontology changes. So its effect is "propose", and it is free in every mode
(see ``levels.py``). The other two only look.

It is the one way an alignment is made by hand, and the way a run or an
agent hands in what it found. A pair names its two things as a person or a
model would: by the last part of an IRI, a label, or the IRI itself. Every
pair is checked before anything is kept (``keep_alignment``).

The terminal commands ``semantic-agent alignment save``, ``alignment list``
and ``alignment show`` run these tools and print what they give.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field

from semantic_agent.alignments import (
    BY_AN_AGENT,
    BY_HAND,
    AlignmentStore,
    NewPair,
    alignment_as_text,
    alignment_line,
    keep_alignment,
)
from semantic_agent.tools.ontology_tools import find_one_thing
from semantic_agent.tools.registry import Arguments, Tool, ToolContext, ToolError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology import Ontology

# ---------------------------------------------------------------------------
# save_alignment
# ---------------------------------------------------------------------------


class PairArgument(Arguments):
    """One pair, as ``save_alignment`` is given it."""

    source: str = Field(
        description=(
            "A thing of the first ontology: its IRI, the last part of its IRI, or a label."
        )
    )
    target: str = Field(description="A thing of the second ontology, named in the same way.")
    relation: Literal["same", "narrower", "broader"] = Field(
        default="same",
        description=(
            "What the source is to the target: the same; narrower (every source is a "
            "target); or broader."
        ),
    )
    reason: str = Field(default="", description="One sentence that says why.")
    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Your own number for the pair, from 0 to 1, if you have one. It is kept "
            "beside the pair and not used."
        ),
    )


class SaveAlignmentArguments(Arguments):
    source: str = Field(description="The name of the first ontology.")
    target: str = Field(description="The name of the second ontology.")
    pairs: list[PairArgument] = Field(description="The pairs. At least one.")
    note: str = Field(default="", description="What this alignment is, in a few words.")


def _the_thing(
    context: ToolContext, ontology: Ontology, name: str, ontology_name: str, pair: PairArgument
) -> str:
    """Return the IRI of the thing a pair names, or stop with the pair in front."""

    try:
        return find_one_thing(context, ontology, name, ontology_name)
    except ToolError as error:
        # Say which pair it was: there may be many.
        msg = f"in the pair {pair.source} = {pair.target}: {error}"
        raise ToolError(msg) from error


def save_alignment(context: ToolContext, arguments: SaveAlignmentArguments) -> str:
    """Keep pairs between two ontologies as an alignment, and say what was kept.

    Raises:
        ManifestError: if the project has no ontology of one of the names.
        ToolError: if a name is no thing of its ontology, or names several.
        AlignmentError: if a pair is not good in another way. Then nothing
            is kept.
    """

    workspace = context.workspace
    workspace.require_ontology(arguments.source)
    workspace.require_ontology(arguments.target)
    first = workspace.load_snapshot(arguments.source).ontology
    second = workspace.load_snapshot(arguments.target).ontology

    # Who makes it: a person at the terminal writes pairs by hand; anything
    # else is an agent that states pairs itself.
    by_a_person = context.read_by_a_person
    found_by = BY_HAND if by_a_person else BY_AN_AGENT
    pairs = [
        NewPair(
            source=_the_thing(context, first, pair.source, arguments.source, pair),
            target=_the_thing(context, second, pair.target, arguments.target, pair),
            relation=pair.relation,
            found_by=found_by,
            reason=pair.reason,
            model_confidence=None if by_a_person else pair.confidence,
        )
        for pair in arguments.pairs
    ]
    alignment = keep_alignment(
        workspace,
        arguments.source,
        arguments.target,
        pairs,
        method=found_by,
        created_by=(context.person or "User") if by_a_person else context.caller,
        note=arguments.note,
    )

    count = len(alignment.pairs)
    pairs_kept = "1 pair, proposed" if count == 1 else f"{count} pairs, each proposed"
    look = context.words(
        for_a_person=f"See it with 'semantic-agent alignment show {alignment.id}'",
        for_a_model=f"See it with show_alignment and the id {alignment.id}",
    )
    return (
        f"Kept alignment {alignment.id}: {alignment.source} -> {alignment.target}, "
        f"{pairs_kept}. {look}"
    )


# ---------------------------------------------------------------------------
# list_alignments
# ---------------------------------------------------------------------------


class ListAlignmentsArguments(Arguments):
    ontology: str | None = Field(
        default=None, description="Only alignments that this ontology is one side of."
    )


def list_alignments(context: ToolContext, arguments: ListAlignmentsArguments) -> str:
    """List the alignments that are kept in the workspace, oldest first."""

    lines = [
        alignment_line(alignment)
        for alignment in AlignmentStore(context.workspace.alignments_dir).all()
        if arguments.ontology is None or arguments.ontology in (alignment.source, alignment.target)
    ]
    if not lines:
        return "No alignments."
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# show_alignment
# ---------------------------------------------------------------------------


class ShowAlignmentArguments(Arguments):
    alignment: str = Field(description="The id of an alignment, such as a-3f9a1c0b72.")
    full: bool = Field(
        default=False,
        description=(
            "Also give each pair's two IRIs, its reason and what it rests on. Left out: "
            "one line for each pair."
        ),
    )


def show_alignment(context: ToolContext, arguments: ShowAlignmentArguments) -> str:
    """Return an alignment with its pairs, and whether its ontologies have changed since."""

    workspace = context.workspace
    alignment = AlignmentStore(workspace.alignments_dir).get(arguments.alignment)
    return alignment_as_text(workspace, alignment, full=arguments.full)


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="save_alignment",
        group="alignments",
        effect="propose",
        command="alignment save",
        description=(
            "Keep pairs between two ontologies of the project as an alignment: which "
            "thing of the first answers to which thing of the second. Every pair is "
            "kept as proposed, for the user to accept or reject; nothing in either "
            "ontology changes. If one pair is not good, nothing is kept and you are "
            "told which."
        ),
        parameters=SaveAlignmentArguments,
        handler=save_alignment,
    ),
    Tool(
        name="list_alignments",
        group="alignments",
        effect="read",
        command="alignment list",
        description=(
            "List the alignments kept in the workspace, oldest first, one per line: "
            "id, the two ontologies, how many pairs and what became of them, how it "
            "was made, and when."
        ),
        parameters=ListAlignmentsArguments,
        handler=list_alignments,
    ),
    Tool(
        name="show_alignment",
        group="alignments",
        effect="read",
        command="alignment show",
        description=(
            "Return an alignment: its pairs, numbered, each with its relation (= the "
            "same, < narrower, > broader), its confidence and its status; and whether "
            "one of its ontologies has changed since it was made."
        ),
        parameters=ShowAlignmentArguments,
        handler=show_alignment,
    ),
]
