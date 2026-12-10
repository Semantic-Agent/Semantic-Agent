"""Tools about alignments: keep one, list them, show one, write one as a file.

An alignment is a record of pairs between two ontologies of the project
(see the ``alignments/`` folder). Four tools:

* ``save_alignment``    keep pairs between two ontologies as an alignment
* ``list_alignments``   the alignments of the project, one line each
* ``show_alignment``    one alignment with its pairs
* ``export_alignment``  write one as a file for others: an SSSOM table, or
                        the OAEI's RDF Alignment format

``save_alignment`` makes something that waits for a person's yes, as a
proposal does: every pair it keeps is "proposed", and nothing in either
ontology changes. So its effect is "propose", and it is free in every mode
(see ``levels.py``). The other two only look.

It is the one way an alignment is made by hand, and the way a run or an
agent hands in what it found. A pair names its two things as a person or a
model would: by the last part of an IRI, a label, or the IRI itself. Every
pair is checked before anything is kept (``keep_alignment``).

``export_alignment`` writes a file where it is told, which may be anywhere
on this machine: that reaches outside the project, as ``export_ontology``
does. So for a model it is run only after the user's yes in a chat, and not
at all where nobody can be asked. It has no argument for the licence that
an SSSOM table must name: that is the user's to set, in the settings.

The terminal commands ``semantic-agent alignment save``, ``alignment list``,
``alignment show`` and ``alignment export`` run these tools and print what
they give.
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
from semantic_agent.alignments.export import (
    FORM_IN_WORDS,
    Export,
    prepare_export,
    write_export,
)
from semantic_agent.tools.ontology_tools import find_one_thing, refuse_a_file_of_an_ontology
from semantic_agent.tools.registry import (
    Arguments,
    Question,
    Tool,
    ToolContext,
    ToolError,
    the_file,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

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
# export_alignment
# ---------------------------------------------------------------------------


class ExportAlignmentArguments(Arguments):
    alignment: str = Field(description="The id of an alignment, such as a-3f9a1c0b72.")
    to: str = Field(
        description=(
            "The file to write. Its ending names the form: .sssom.tsv (or .tsv) for an "
            "SSSOM table, .rdf (or .xml) for the OAEI's RDF Alignment format. A path "
            "without a folder in front is counted from the project folder."
        )
    )
    accepted_only: bool = Field(
        default=False,
        description=(
            "Write only the pairs the user has accepted. Left out: every pair that was "
            "not rejected."
        ),
    )
    with_rejected: bool = Field(
        default=False,
        description=(
            "Keep the rejected pairs too, marked 'Not'. An SSSOM table only: the OAEI's "
            "form has no such mark."
        ),
    )
    force: bool = Field(
        default=False,
        description=(
            "Replace the file if it exists. Left out, an export to a file that exists is refused."
        ),
    )


def export_alignment_tool(context: ToolContext, arguments: ExportAlignmentArguments) -> str:
    """Write an alignment as a file for others, in the form the file's ending names.

    Neither the alignment nor an ontology is changed.

    Returns:
        One line that says what was written; and a line for each ontology
        that has changed since the alignment was made, because the file
        then describes the things as they are now.

    Raises:
        AlignmentError, OntologyError: if the export cannot be made (see
            ``_what_to_export``).
    """

    # Looked at again here, though the user may just have been asked: the
    # files may have changed since, and a person is not asked at all.
    export, target, _replaces = _what_to_export(context, arguments)
    write_export(export, target, arguments.to)

    lines = [export.in_words(arguments.to)]
    lines += [f"{name} has changed since this alignment was made" for name in export.changed]
    return "\n".join(lines)


def _to_export(context: ToolContext, arguments: ExportAlignmentArguments) -> Question:
    """Say what the export would write, as a question for the user.

    The user is shown the file with its full path: the assistant may have
    named it by a short one, and they say yes to a place on their disk.

    Raises:
        AlignmentError, OntologyError: if the export cannot be made. Then
            the user is not asked, and the model reads the error.
    """

    export, target, replaces = _what_to_export(context, arguments)
    pairs = "1 pair" if export.written == 1 else f"{export.written} pairs"
    replacing = ", replacing the file that is there" if replaces else ""
    not_exported = f"the alignment {export.alignment.id} was not exported."
    return Question(
        shown="",  # there is nothing to read first: the question says it all
        line=(
            f"The assistant asks to export the alignment {export.alignment.id} "
            f"({pairs}, as {FORM_IN_WORDS[export.form]}) to {target.resolve()}{replacing}."
        ),
        not_done=not_exported,
        undecided=not_exported,
    )


def _what_to_export(
    context: ToolContext, arguments: ExportAlignmentArguments
) -> tuple[Export, Path, bool]:
    """Return the export made ready, the file it would write, and whether it would replace one.

    Everything that makes the export impossible is looked for here, before
    the user is asked and before anything is written.

    Raises:
        AlignmentError: if there is no such alignment, or it cannot be
            written in the form asked for (see ``prepare_export``); if the
            file is a folder, or exists and is not to be replaced.
        OntologyError: if the file is a file of an ontology.
    """

    workspace = context.workspace
    to = arguments.to  # the file as it was written: every message names it so
    export = prepare_export(
        workspace,
        arguments.alignment,
        to,
        accepted_only=arguments.accepted_only,
        with_rejected=arguments.with_rejected,
    )
    target = the_file(context, to)

    # Never over a file of an ontology, as for the export of an ontology.
    refuse_a_file_of_an_ontology(workspace, to, target)

    if target.is_dir():
        msg = f"{to} is a folder; name a file to write"
        raise ToolError(msg)

    replaces = target.exists()
    if replaces and not arguments.force:
        # A person replaces a file with an option of the command; a model
        # with an argument of the tool, and then the user is asked.
        msg = f"{to} already exists; "
        raise ToolError(
            msg + "pass --force to replace it",
            for_a_model=msg + "set force to true to ask the user to replace it",
        )
    return export, target, replaces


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
    Tool(
        name="export_alignment",
        group="alignments",
        # A file is written where the call says, which may be anywhere on
        # this machine: that reaches outside the project.
        effect="outside",
        command="alignment export",
        description=(
            "Ask to write an alignment as a file for other people and programs. The user "
            "is asked first, with the full path of the file, and it is done only if they "
            "say yes. The ending of the file names the form: .sssom.tsv (or .tsv) for an "
            "SSSOM table, .rdf (or .xml) for the RDF Alignment format of the OAEI. Every "
            "pair that was not rejected is written, with its confidence; accepted_only "
            "writes the accepted pairs alone. An SSSOM table names the licence of the "
            "user's mappings, which only the user can set, in the settings; without one "
            "you are told so. A path without a folder in front is counted from the "
            "project folder. A file that exists is replaced only if you set force to "
            "true. Neither the alignment nor an ontology is changed."
        ),
        parameters=ExportAlignmentArguments,
        handler=export_alignment_tool,
        question=_to_export,
    ),
]
