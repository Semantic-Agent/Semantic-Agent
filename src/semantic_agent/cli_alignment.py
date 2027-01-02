"""The ``semantic-agent alignment ...`` commands.

An alignment is a record of pairs between two ontologies of a project (see
the ``alignments/`` folder)::

    semantic-agent alignment parts A B                  the smaller one, cut into parts
    semantic-agent alignment candidates A B [THING]     what in B shares words with A
    semantic-agent alignment candidates A B --method letters   what in B is written like A
    semantic-agent alignment judge A B [THING]          ask a model which candidate is the same
    semantic-agent alignment judge A B THING --with OTHER   ask it about one pair you name
    semantic-agent alignment match A B --method words   match by words, keep the pairs
    semantic-agent alignment match A B --method judgments   ask a model, keep the pairs it chooses
    semantic-agent alignment match A B --method grouped   the same for large ontologies, in groups
    semantic-agent alignment save A B PAIR...   keep pairs as an alignment
    semantic-agent alignment add ID PAIR...     add pairs to one that is there
    semantic-agent alignment remove ID PAIR...  take pairs out of one again
    semantic-agent alignment delete ID          delete a whole one, after a question
    semantic-agent alignment list               the alignments of the project
    semantic-agent alignment show ID            one alignment with its pairs
    semantic-agent alignment missing ID         what was not looked at, and what it may miss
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

All but one of these commands do no work of their own: each runs its tool
(``tools/alignment_tools.py``) and prints what it gives (``run_tool`` in
``cli_common.py``), so a command and its tool cannot come to differ. What
``alignment save`` adds is to read the pairs as they are typed: the tool
takes each pair as its two names and its relation. What ``alignment
export`` adds is the option ``--license``: the licence of your mappings is
yours alone to give, so the tool has no argument for it, and the option
stands in the place of the settings' line for that one export.

The one without a tool is ``alignment delete``: deleting is a person's
alone, so it stands on the list of commands without a tool
(``tools/levels.py``) and does its work here.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Annotated

import typer
from pydantic import ValidationError

from semantic_agent.alignments import (
    USUAL_LIMIT,
    AlignmentError,
    AlignmentStore,
    alignment_line,
    delete_alignment,
)
from semantic_agent.alignments.by_letters import USUAL_LIMIT_BY_LETTERS
from semantic_agent.alignments.model import USUAL_GROUP_SIZE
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
from semantic_agent.terminal import echo

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The group of sub-commands. `cli.py` attaches it to the main application.
alignment_app = typer.Typer(
    help="List parts, find candidates, match, keep, change, list, show and export alignments: "
    "pairs between two ontologies.",
    no_args_is_help=True,
)

AlignmentId = Annotated[str, typer.Argument(help="The id of an alignment, such as a-3f9a1c0b72.")]

# The six options that name a part of an ontology, on `alignment candidates`,
# `alignment judge` and `alignment match`. Each is handed to the tool under the same word.
SourceRoot = Annotated[
    str | None,
    typer.Option(
        "--source-root",
        metavar="CLASS",
        help="Only this class of the first ontology and its descendants, with their properties.",
    ),
]
SourceBlock = Annotated[
    str | None,
    typer.Option(
        "--source-block",
        metavar="ID",
        help="Only the classes and properties that this block of the first ontology is about.",
    ),
]
TargetRoot = Annotated[
    str | None,
    typer.Option(
        "--target-root",
        metavar="CLASS",
        help="Look only among this class of the second ontology and its descendants, "
        "with their properties.",
    ),
]
TargetBlock = Annotated[
    str | None,
    typer.Option(
        "--target-block",
        metavar="ID",
        help="Look only among the classes and properties that this block of the second "
        "ontology is about.",
    ),
]
SourcePart = Annotated[
    int | None,
    typer.Option(
        "--source-part",
        metavar="NUMBER",
        min=1,
        help="Only this part of the first ontology, by its number in 'alignment parts'.",
    ),
]
TargetPart = Annotated[
    int | None,
    typer.Option(
        "--target-part",
        metavar="NUMBER",
        min=1,
        help="Look only in this part of the second ontology, by its number in 'alignment parts'.",
    ),
]

# The ways `alignment match` can match.
_METHODS = ("words", "judgments", "grouped")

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


@alignment_app.command("parts")
def alignment_parts(
    source: Annotated[str, typer.Argument(help="The name of one ontology.")],
    target: Annotated[str, typer.Argument(help="The name of the other.")],
    alignment: Annotated[
        str | None,
        typer.Option(
            "--alignment",
            metavar="ID",
            help="Also say how many pairs this alignment has from each part.",
        ),
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """Cut the smaller of two ontologies into parts, with the work in each.

    Every class and property is in exactly one part, and no part has more
    than 200. A line says how many things a part has, how many have an easy
    partner, how many are open, and which parts of the other ontology hold
    most of their candidates. No model is asked, and nothing is kept.

    The number of a part is for --source-part and --target-part of
    'alignment candidates', 'alignment judge' and 'alignment match'. It stays
    the same as long as the ontology does.
    """

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(
        load_workspace(workspace), "find_parts", source=source, target=target, alignment=alignment
    )


@alignment_app.command("candidates")
def alignment_candidates(
    source: Annotated[str, typer.Argument(help="The name of the first ontology.")],
    target: Annotated[
        str, typer.Argument(help="The name of the second ontology, in which to look.")
    ],
    thing: Annotated[
        str | None,
        typer.Argument(
            metavar="[THING]",
            help="One class or property of the first ontology: its IRI, short name or label. "
            "Without it: every class and property.",
        ),
    ] = None,
    method: Annotated[
        str,
        typer.Option(
            "--method",
            metavar="METHOD",
            help="How names are compared. words: by whole words, in names and labels. "
            "letters: by how they are written, so that 'Wrack' finds 'wreck'; alternative "
            "labels and synonyms count too.",
        ),
    ] = "words",
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help=f"At most this many candidates for a thing: {USUAL_LIMIT} unless you say "
            f"otherwise, and {USUAL_LIMIT_BY_LETTERS} with --method letters.",
        ),
    ] = None,
    source_root: SourceRoot = None,
    source_block: SourceBlock = None,
    source_part: SourcePart = None,
    target_root: TargetRoot = None,
    target_block: TargetBlock = None,
    target_part: TargetPart = None,
    workspace: ProjectDir = None,
) -> None:
    """Find the things of the second ontology that share words with those of the first.

    A class gets classes as candidates, a property gets properties. Each
    candidate has a score from 0 to 1 in front: 1 means the same words.
    "easy" marks a pair with the same words and no rival on either side.
    Nothing is kept.

    With --method letters the names are compared by how they are written: 1
    means the same letters, and "easy" the same letters in a label of each,
    with no rival.

    For two large ontologies, work on a part at a time: --source-root,
    --source-block or --source-part names the part of the first ontology to
    ask about, and --target-root, --target-block or --target-part the part of
    the second to look in. 'alignment parts' lists the parts.
    """

    # (The tool would refuse both too, in words about its arguments; here it
    # is said in the words of the command.)
    if method not in ("words", "letters"):
        fail(f"--method is words or letters, not '{method}'")
    if limit is not None and not 1 <= limit <= 50:
        fail("--limit must be between 1 and 50")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(
        ws,
        "find_candidates",
        source=source,
        target=target,
        entity=thing,
        limit=limit,
        method=method,
        source_root=source_root,
        source_block=source_block,
        source_part=source_part,
        target_root=target_root,
        target_block=target_block,
        target_part=target_part,
    )


@alignment_app.command("judge")
def alignment_judge(
    source: Annotated[str, typer.Argument(help="The name of the first ontology.")],
    target: Annotated[str, typer.Argument(help="The name of the second ontology.")],
    thing: Annotated[
        str | None,
        typer.Argument(
            metavar="[THING]",
            help="One class or property of the first ontology: its IRI, short name or label. "
            "Without it: every class and property.",
        ),
    ] = None,
    with_: Annotated[
        list[str] | None,
        typer.Option(
            "--with",
            metavar="OTHER",
            help="A class or property of the second ontology, to judge THING against: its "
            "IRI, short name or label. Once for a pair; up to five times to ask which of "
            "them it is. Without it: the candidates that share words with THING.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help=f"At most this many candidates are shown for a thing; {USUAL_LIMIT} "
            "unless you say otherwise.",
        ),
    ] = None,
    source_root: SourceRoot = None,
    source_block: SourceBlock = None,
    source_part: SourcePart = None,
    target_root: TargetRoot = None,
    target_block: TargetBlock = None,
    target_part: TargetPart = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="One of the declared models, by name, or NAME:MODEL-ID, to make the judgments. "
            "Without it: the line judge_model under [agents] in the settings, or else the "
            "model of agents.",
        ),
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            metavar="LEVEL",
            help="How hard that model thinks: one of the levels it takes, such as low, "
            "medium or high. Without it: the line judge_effort under [agents], or else "
            "the level of the model's table.",
        ),
    ] = None,
    max_judgments: Annotated[
        int | None,
        typer.Option(
            "--max-judgments",
            min=1,
            help="At most this many new judgments in this call. Without it: the line "
            "max_judgments under [agents] in the settings, 50 unless you set it.",
        ),
    ] = None,
    anew: Annotated[
        bool,
        typer.Option("--anew", help="Ask the model again, also where an answer is kept already."),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Ask a model, thing by thing, which candidate of the second ontology means the same.

    For each class and property of the first ontology that has candidates
    (see 'alignment candidates'), the model is shown the thing and its
    candidates and answers which one is the same, or none. One line is
    printed for each thing: the candidate with = (same), < (narrower) or >
    (broader), whether the model is sure, and its reason.

    This sends the names, labels and definitions of those things to the
    model's service. The answers are kept, so a second call sends nothing
    for what is judged already. No alignment is kept: do that with
    'alignment save'.

    With --with you name the candidates yourself, and the model is shown
    THING and each of them in full: 'alignment judge A B THING --with OTHER'
    asks about one pair.
    """

    ws = load_workspace(workspace)

    if with_:
        # A pair, or rivals, that the person names: the tool judge_pairs.
        if thing is None:
            fail("--with needs the thing to judge: alignment judge A B THING --with OTHER")
        # The options below choose among the candidates that share words;
        # here the candidates are named, so they would do nothing.
        of_the_other_form = {
            "--limit": limit,
            "--source-root": source_root,
            "--source-block": source_block,
            "--source-part": source_part,
            "--target-root": target_root,
            "--target-block": target_block,
            "--target-part": target_part,
            "--max-judgments": max_judgments,
        }
        for option, value in of_the_other_form.items():
            if value is not None:
                fail(f"{option} cannot be used with --with: the candidates are those you name")
        # A judgment says who asked for it: the person named in the
        # settings, as an alignment says who made it.
        run_tool_as(
            person_name(ws, None),
            ws,
            "judge_pairs",
            source=source,
            target=target,
            questions=[{"entity": thing, "candidates": with_}],
            model=model,
            effort=effort,
            anew=anew,
        )
        return

    # Every thing, or one, against the candidates that share words with it:
    # the tool judge_candidates.
    if limit is None:
        limit = USUAL_LIMIT
    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if not 1 <= limit <= 50:
        fail("--limit must be between 1 and 50")

    run_tool_as(
        person_name(ws, None),
        ws,
        "judge_candidates",
        source=source,
        target=target,
        entity=thing,
        limit=limit,
        source_root=source_root,
        source_block=source_block,
        source_part=source_part,
        target_root=target_root,
        target_block=target_block,
        target_part=target_part,
        model=model,
        effort=effort,
        max_judgments=max_judgments,
        anew=anew,
    )


@alignment_app.command("match")
def alignment_match(
    source: Annotated[str, typer.Argument(help="The name of the first ontology.")],
    target: Annotated[str, typer.Argument(help="The name of the second ontology.")],
    method: Annotated[
        str | None,
        typer.Option(
            "--method",
            metavar="METHOD",
            help="How to match. words: by words alone, with no model; a pair is kept "
            "where the two have the same words and neither has a rival. judgments: a "
            "model is asked, thing by thing, which of the candidates that share words "
            "with it means the same, and the pairs it chooses are kept. grouped: for large "
            "ontologies; clear pairs are kept without a question, and a model is asked about "
            "the others ten at a time.",
        ),
    ] = None,
    source_root: SourceRoot = None,
    source_block: SourceBlock = None,
    source_part: SourcePart = None,
    target_root: TargetRoot = None,
    target_block: TargetBlock = None,
    target_part: TargetPart = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help="With --method judgments or grouped: at most this many candidates are shown "
            f"for a thing; {USUAL_LIMIT} unless you say otherwise, and {USUAL_LIMIT_BY_LETTERS} "
            "with grouped.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="With --method judgments or grouped: one of the declared models, by name, or "
            "NAME:MODEL-ID, to make the judgments. Without it: the line judge_model under "
            "[agents] in the settings, or else the model of agents.",
        ),
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            metavar="LEVEL",
            help="With --method judgments or grouped: how hard that model thinks, one of the "
            "levels it takes. Without it: the line judge_effort under [agents], or else the "
            "level of the model's table.",
        ),
    ] = None,
    max_judgments: Annotated[
        int | None,
        typer.Option(
            "--max-judgments",
            min=1,
            help="With --method judgments or grouped: at most this many new judgments, each a "
            "request to the model, in this call. "
            "Without it: the line max_judgments under [agents] in the settings, 50 "
            "unless you set it.",
        ),
    ] = None,
    anew: Annotated[
        bool,
        typer.Option(
            "--anew",
            help="With --method judgments or grouped: ask the model again, also where an answer is "
            "kept already.",
        ),
    ] = False,
    same_only: Annotated[
        bool,
        typer.Option(
            "--same-only",
            help="With --method judgments or grouped: keep only the pairs that mean the same. "
            "Without it, a candidate the model chose as narrower or broader is kept as such a "
            "pair too.",
        ),
    ] = False,
    alignment: Annotated[
        str | None,
        typer.Option(
            "--alignment",
            metavar="ID",
            help="With --method grouped: add the pairs to this alignment. So a large ontology "
            "is matched a part at a time into one alignment, and a call that reached its "
            "limit is gone on with. Without it: a new alignment.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="With --method grouped: ask nothing and keep nothing; say how many pairs are "
            "clear and how many requests the rest would take.",
        ),
    ] = False,
    group_size: Annotated[
        int | None,
        typer.Option(
            "--group-size",
            metavar="N",
            min=1,
            max=20,
            help="With --method grouped: how many things stand in one request; "
            f"{USUAL_GROUP_SIZE} unless you say otherwise.",
        ),
    ] = None,
    by: ByName = None,
    workspace: ProjectDir = None,
) -> None:
    """Match two ontologies, and keep the pairs that are found as an alignment.

    Every pair is kept as proposed, and nothing in either ontology changes.
    With --source-root, --source-block or --source-part, and --target-root,
    --target-block or --target-part, only a part of each ontology is matched;
    the alignment says which.

    --method judgments sends the names, labels and definitions of the things
    that have candidates to the model's service, one request for each thing.
    The answers are kept. A call that reaches the limit on new judgments
    keeps no alignment yet: run it again, and it goes on where it stopped.
    It finds no partner that shares no word with the thing.

    --method grouped is for large ontologies. Candidates are found by how
    names are written, alternative labels and synonyms included. What is
    clear is kept without a question; the rest is asked about in groups of
    ten, in two rounds: which could it be, and then, with everything about
    the few that are left, which one it is. The pairs are kept after every
    answer. --dry-run says first how many requests it takes.
    """

    if method is None:
        fail("say how to match: --method words, --method judgments or --method grouped")
    if method not in _METHODS:
        fail("--method must be words, judgments or grouped")
    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if limit is not None and not 1 <= limit <= 50:
        fail("--limit must be between 1 and 50")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/alignment_tools.py). The alignment
    # is made under the name of whoever typed the command.
    run_tool_as(
        person_name(ws, by),
        ws,
        "match_ontologies",
        source=source,
        target=target,
        method=method,
        source_root=source_root,
        source_block=source_block,
        source_part=source_part,
        target_root=target_root,
        target_block=target_block,
        target_part=target_part,
        limit=limit,
        model=model,
        effort=effort,
        max_judgments=max_judgments,
        anew=anew,
        same_only=same_only,
        alignment=alignment,
        dry_run=dry_run,
        group_size=group_size,
    )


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


@alignment_app.command("add")
def alignment_add(
    alignment: Annotated[
        str, typer.Argument(metavar="ID", help="The id of the alignment, such as a-3f9a1c0b72.")
    ],
    pairs: Annotated[
        list[str],
        typer.Argument(
            metavar="PAIR...",
            help="A pair: SOURCE=TARGET, or SOURCE=TARGET:narrower, or SOURCE=TARGET:broader.",
        ),
    ],
    workspace: ProjectDir = None,
) -> None:
    """Add pairs to an alignment, each as proposed.

    A PAIR is written as for 'alignment save'. A pair whose two things the
    alignment has already is passed over. If one pair is not good, none is
    added. New pairs come at the end, so every pair keeps its number.
    """

    ws = load_workspace(workspace)
    read = [_pair_from_words(written) for written in pairs]

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(ws, "add_pairs", alignment=alignment, pairs=read)


@alignment_app.command("remove")
def alignment_remove(
    alignment: Annotated[
        str, typer.Argument(metavar="ID", help="The id of the alignment, such as a-3f9a1c0b72.")
    ],
    pairs: Annotated[
        list[str],
        typer.Argument(
            metavar="PAIR...",
            help="A pair: its number in 'alignment show', or SOURCE=TARGET.",
        ),
    ],
    workspace: ProjectDir = None,
) -> None:
    """Take pairs out of an alignment.

    Only a pair that is still proposed can be removed. The alignment
    remembers it ('alignment show ID --full'), so that matching again does not
    bring it back; 'alignment add' does. If one pair cannot be removed, none is. The
    pairs after a removed one move up, so their numbers change. The last
    pair stays: 'alignment delete' takes the whole alignment away.
    """

    # The work is the tool's (see tools/alignment_tools.py).
    ws = load_workspace(workspace)
    run_tool_as(person_name(ws, None), ws, "remove_pairs", alignment=alignment, pairs=pairs)


@alignment_app.command("delete")
def alignment_delete(alignment_id: AlignmentId, workspace: ProjectDir = None) -> None:
    """Delete a whole alignment, after asking you.

    The alignment is shown in one line first, and is deleted only if you
    answer y. It cannot be brought back. The two ontologies are not touched.
    """

    ws = load_workspace(workspace)
    try:
        alignment = AlignmentStore(ws.alignments_dir).get(alignment_id)
        echo(alignment_line(alignment))
        # `confirm` prints the question and waits; Enter alone means no.
        if not typer.confirm("Delete this alignment? It cannot be brought back."):
            log.debug("the alignment %s was not deleted: the answer was no", alignment.id)
            echo("Not deleted.")
            return
        delete_alignment(ws, alignment.id)
    except AlignmentError as error:
        fail(str(error))
    echo(f"Deleted alignment {alignment.id}.")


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


@alignment_app.command("missing")
def alignment_missing(
    alignment_id: AlignmentId,
    offset: Annotated[
        int,
        typer.Option(
            "--offset", metavar="N", min=1, help="From which thing of the second look on."
        ),
    ] = 1,
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            metavar="N",
            min=1,
            max=500,
            help="How many things of the second look are shown.",
        ),
    ] = 100,
    workspace: ProjectDir = None,
) -> None:
    """Say what an alignment is missing. No model is asked, and nothing is kept.

    First: which classes and properties of the smaller ontology nobody has
    looked at yet, by their parts (see 'alignment parts').

    Then a second look, which does not go by names. Where two classes are
    matched, the subclasses of the one that have no partner are listed with
    the subclasses of the other that have none, and the same for their
    superclasses. What you find there you add with 'alignment add'.
    """

    # The work is the tool's (see tools/alignment_tools.py).
    run_tool(
        load_workspace(workspace),
        "find_missing",
        alignment=alignment_id,
        offset=offset,
        limit=limit,
    )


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
    same_only: Annotated[
        bool,
        typer.Option(
            "--same-only",
            help="Write only the pairs that mean the same, and leave the narrower and "
            "broader ones out.",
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
        same_only=same_only,
        force=force,
    )
