"""The ``semantic-agent alignment ...`` commands.

An alignment is a record of pairs between two ontologies of a project (see
the ``alignments/`` folder)::

    semantic-agent alignment save A B PAIR...   keep pairs as an alignment
    semantic-agent alignment list               the alignments of the project
    semantic-agent alignment show ID            one alignment with its pairs
    semantic-agent alignment export ID --to FILE   write one as a file for others

A PAIR is written as two names with ``=`` between them, and a word after
it for a pair that is not "the same"::

    semantic-agent alignment save cmt conference \\
        Author=Author Paper=Contribution:narrower Document=Paper:broader

``Paper=Contribution:narrower`` says that Paper is a narrower thing than
Contribution: every Paper is a Contribution. A name is the last part of a
thing's IRI, a label, or the IRI itself.

``alignment export`` writes an SSSOM table (FILE ends in ``.sssom.tsv`` or
``.tsv``) or the OAEI's RDF Alignment format (``.rdf`` or ``.xml``); see
``alignments/export.py``.

None of these commands does work of its own: each runs its tool
(``tools/alignment_tools.py``) and prints what it gives (``run_tool`` in
``cli_common.py``), so a command and its tool cannot come to differ. What
``alignment save`` adds is to read the pairs as they are typed: the tool
takes each pair as its two names and its relation. What ``alignment
export`` adds is the option ``--license``: the licence of your mappings is
yours alone to give, so the tool has no argument for it, and the option
stands in the place of the settings' line for that one export.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Annotated

import typer
from pydantic import ValidationError

from semantic_agent.cli_common import (
    ByName,
    ProjectDir,
    fail,
    load_workspace,
    person_name,
    run_tool,
    run_tool_as,
)
from semantic_agent.settings import AlignmentsConfig, describe_problems

# The group of sub-commands. `cli.py` attaches it to the main application.
alignment_app = typer.Typer(
    help="Keep, list and show alignments: pairs between two ontologies.",
    no_args_is_help=True,
)

AlignmentId = Annotated[str, typer.Argument(help="The id of an alignment, such as a-3f9a1c0b72.")]

# The words that may follow a pair, and the relation each stands for.
_RELATION_WORDS = ("narrower", "broader")


def _pair_from_words(written: str) -> dict[str, str]:
    """Read one pair as it is typed, such as ``Paper=Contribution:narrower``.

    Returns the pair as ``save_alignment`` takes it: the two names and the
    relation.
    """

    how_to_write_it = (
        "write a pair as SOURCE=TARGET, and SOURCE=TARGET:narrower or SOURCE=TARGET:broader "
        "for a pair that is not the same"
    )
    names = written
    relation = "same"
    # The word after the last colon, if it is one of the two. (An IRI has
    # colons of its own: "http://...". Only the end of the pair is looked at.)
    for word in _RELATION_WORDS:
        if written.endswith(":" + word):
            names = written.removesuffix(":" + word)
            relation = word

    # `partition` splits at the first "=": what stands before it, and after.
    source, equals, target = names.partition("=")
    if not equals or not source or not target:
        fail(f"'{written}' is not a pair; {how_to_write_it}")
    return {"source": source, "target": target, "relation": relation}


@alignment_app.command("save")
def alignment_save(
    source: Annotated[str, typer.Argument(help="The name of the first ontology.")],
    target: Annotated[str, typer.Argument(help="The name of the second ontology.")],
    pairs: Annotated[
        list[str],
        typer.Argument(
            metavar="PAIR...",
            help="A pair: SOURCE=TARGET, or SOURCE=TARGET:narrower, or SOURCE=TARGET:broader.",
        ),
    ],
    note: Annotated[
        str, typer.Option("--note", help="What this alignment is, in a few words.")
    ] = "",
    by: ByName = None,
    workspace: ProjectDir = None,
) -> None:
    """Keep pairs between two ontologies as an alignment.

    Each PAIR names a thing of the first ontology and a thing of the
    second, with = between them: Author=Author. A word after the pair says
    that the first is narrower or broader than the second:
    Paper=Contribution:narrower.

    Every pair is kept as proposed, and nothing in either ontology changes.
    If one pair is not good, nothing is kept.
    """

    ws = load_workspace(workspace)
    read = [_pair_from_words(written) for written in pairs]

    # The work is the tool's (see tools/alignment_tools.py). The alignment
    # is made by hand, by whoever typed the command.
    run_tool_as(
        person_name(ws, by),
        ws,
        "save_alignment",
        source=source,
        target=target,
        pairs=read,
        note=note,
    )


@alignment_app.command("list")
def alignment_list(
    ontology: Annotated[
        str | None,
        typer.Option("--ontology", help="Only alignments that this ontology is one side of."),
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """List the alignments that are kept in the workspace, oldest first."""

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(ws, "list_alignments", ontology=ontology)


@alignment_app.command("show")
def alignment_show(
    alignment_id: AlignmentId,
    full: Annotated[
        bool,
        typer.Option(
            "--full", help="Also print each pair's two IRIs, its reason and what it rests on."
        ),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Print an alignment with its pairs.

    A pair is shown by the short names of its two things, with = for the
    same, < for narrower and > for broader, its confidence, its status,
    and how it was found. If an ontology has changed since the alignment
    was made, a line says so.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(ws, "show_alignment", alignment=alignment_id, full=full)


@alignment_app.command("export")
def alignment_export(
    alignment_id: AlignmentId,
    to: Annotated[
        str,
        typer.Option(
            "--to",
            help="The file to write. Its ending names the form: .sssom.tsv (or .tsv) for an "
            "SSSOM table, .rdf (or .xml) for the OAEI's RDF Alignment format.",
        ),
    ],
    accepted_only: Annotated[
        bool,
        typer.Option(
            "--accepted-only",
            help="Write only the pairs you have accepted. Without it: every pair that was "
            "not rejected.",
        ),
    ] = False,
    with_rejected: Annotated[
        bool,
        typer.Option(
            "--with-rejected",
            help="Keep the rejected pairs too, marked 'Not'. An SSSOM table only.",
        ),
    ] = False,
    licence: Annotated[
        str | None,
        typer.Option(
            "--license",
            metavar="ADDRESS",
            help="The licence of your mappings, for this export: the address of its text, "
            "such as https://creativecommons.org/licenses/by/4.0/. Without it: the line "
            "'license' under [alignments] in the settings. An SSSOM table needs one.",
        ),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Replace the file if it exists.")] = False,
    workspace: ProjectDir = None,
) -> None:
    """Write an alignment as a file for other people and programs.

    An SSSOM table lists the pairs in rows, under a head that names the
    licence of your mappings. The OAEI's RDF Alignment format is what the
    Ontology Alignment Evaluation Initiative takes and gives. Neither the
    alignment nor an ontology is changed.
    """

    ws = load_workspace(workspace)

    if licence is not None:
        # The option stands in the place of the settings' line, for this
        # one export. It is checked as that line is.
        try:
            for_this_export = AlignmentsConfig(license=licence, base=ws.config.alignments.base)
        except ValidationError as error:
            fail(f"--license is not right:\n{describe_problems(error)}")
        # (`replace` and `model_copy` make copies with one value changed.)
        ws = replace(ws, config=ws.config.model_copy(update={"alignments": for_this_export}))

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(
        ws,
        "export_alignment",
        alignment=alignment_id,
        to=to,
        accepted_only=accepted_only,
        with_rejected=with_rejected,
        force=force,
    )
