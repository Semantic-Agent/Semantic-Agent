"""Tools about alignments: find candidates, judge them, match, keep, list, show, write as a file.

An alignment is a record of pairs between two ontologies of the project
(see the ``alignments/`` folder). Twelve tools:

* ``find_parts``        cut the smaller of two ontologies into parts, with the work
                        in each (``alignments/parts.py``)
* ``find_missing``      what an alignment is missing: what nobody looked at, and what
                        stands beside its pairs (``alignments/missing.py``)
* ``find_candidates``   for the things of one ontology, the things of another
                        that share words with them (``alignments/candidates.py``)
* ``judge_candidates``  ask a model, thing by thing, which of the candidates
                        that share words with it means the same
                        (``alignments/judging.py``)
* ``judge_pairs``       a second opinion: ask a model about the pairs the
                        caller names, and only those
* ``match_ontologies``  match two ontologies and keep what is found as an
                        alignment: by words alone, with no model; by asking a
                        model about the candidates of every thing; or, for a
                        large ontology, by asking about the unclear ones in groups
* ``save_alignment``    keep pairs between two ontologies as an alignment
* ``add_pairs``         add further pairs to an alignment that is there
* ``remove_pairs``      take pairs out of one again
* ``list_alignments``   the alignments of the project, one line each
* ``show_alignment``    one alignment with its pairs
* ``export_alignment``  write one as a file for others: an SSSOM table, or
                        the OAEI's RDF Alignment format

``find_candidates`` only reads, and keeps nothing. ``match_ontologies``
makes what ``save_alignment`` makes: an alignment whose pairs are all
"proposed". So its effect is "propose" too.

``judge_candidates`` and ``judge_pairs`` ask a model, which costs money or
the user's plan. They are free all the same, in every mode: a specialist's
run has nobody to ask, and whoever started the run said yes to its cost.
What guards the cost is a limit: one call of ``judge_candidates`` makes at
most so many new judgments, and one call of ``judge_pairs`` asks at most
ten questions. They keep the answers (``agents/judge.py``) and no
alignment, so their effect is "write": working material. Another chat
program is offered neither (``mcp_server.py``): it would spend the user's
money while a program that is not theirs drives.

``match_ontologies`` with the method "judgments" asks a model too, in the
same way and with the same limit as ``judge_candidates``, whose work it
does first; then it keeps the pairs. It is free as well. With the method
"grouped" it asks about many things in one request, in two rounds, and only
about what is not clear by the letters of the names
(``alignments/grouped.py``); the limit counts requests there, and the pairs
are kept as they come. Through MCP both methods are refused, while the
method "words" is offered: it asks no model.

The two are for different callers. ``judge_candidates`` goes through
everything, and is for a person, or for the assistant at a person's word.
``judge_pairs`` is for an agent that has read two things and cannot
decide: it asks about exactly those, says what its doubt is, and gets
advice. It decides and keeps its pairs itself. Which model judges, how
hard it thinks and whether a kept answer is asked again are a person's to
say there (``for_a_person_only`` in ``registry.py``): for an agent the
settings decide.

``find_candidates``, ``judge_candidates`` and ``match_ontologies`` work on
two whole ontologies, or on a part of either: a class with all its
descendants (``source_root``, ``target_root``), the things a block is
about (``source_block``, ``target_block``), or a part of the list that
``find_parts`` gives, by its number (``source_part``, ``target_part``). That
is how two large ontologies are matched a part at a time. ``judge_pairs`` takes no part:
its caller names the things.

``save_alignment`` makes something that waits for a person's yes, as a
proposal does: every pair it keeps is "proposed", and nothing in either
ontology changes. So its effect is "propose", and it is free in every mode
(see ``levels.py``). The other two only look.

``add_pairs`` puts further pairs into an alignment, so that a large one is
built up a part at a time and not handed in whole, once, at the end. An
agent adds only to an alignment that it made itself.

``remove_pairs`` takes pairs out of an alignment again, so that a slip can
be put right. An agent removes only from an alignment that it made itself,
and whoever calls it, only pairs that nobody has decided about. It cannot
empty an alignment, and no tool deletes one: that is a person's alone
(``alignment delete``).

``save_alignment`` is the one way an alignment is made by hand, and the way
a run or an agent hands in what it found. A pair names its two things as a person or a
model would: by the last part of an IRI, a label, or the IRI itself. Every
pair is checked before anything is kept (``keep_alignment``).

``export_alignment`` writes a file where it is told, which may be anywhere
on this machine: that reaches outside the project, as ``export_ontology``
does. So for a model it is run only after the user's yes in a chat, and not
at all where nobody can be asked. It has no argument for the licence that
an SSSOM table must name: that is the user's to set, in the settings.

The terminal commands ``semantic-agent alignment parts``, ``alignment
missing``, ``alignment candidates``, ``alignment judge``, ``alignment match``, ``alignment save``,
``alignment add``, ``alignment remove``, ``alignment list``, ``alignment
show`` and ``alignment export`` run these tools and print what they give.
``alignment judge`` stands for two: with ``--with`` it runs ``judge_pairs``,
and without it ``judge_candidates``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from semantic_agent.alignments import (
    BY_AN_AGENT,
    BY_HAND,
    SIGN_OF,
    USUAL_LIMIT,
    AlignmentStore,
    NewPair,
    add_to_alignment,
    alignment_as_text,
    alignment_line,
    candidates_as_text,
    candidates_between,
    keep_alignment,
    match_by_words,
    part_below,
    part_of_a_block,
    remove_from_alignment,
    the_two_ontologies,
)
from semantic_agent.alignments.by_letters import (
    USUAL_LIMIT_BY_LETTERS,
    candidates_by_letters,
    found_by_letters_as_text,
    how_it_was_found,
)
from semantic_agent.alignments.export import (
    FORM_IN_WORDS,
    Export,
    prepare_export,
    write_export,
)
from semantic_agent.alignments.make import may_be_added_to
from semantic_agent.alignments.missing import (
    candidates_for,
    missing_as_text,
    second_look,
    what_became_of,
)
from semantic_agent.alignments.model import USUAL_GROUP_SIZE
from semantic_agent.alignments.parts import list_of_parts, list_of_parts_as_text, parts_of
from semantic_agent.alignments.show import as_it_is_now
from semantic_agent.blocks import BlockStore
from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology.index import Found, found_as_a_line
from semantic_agent.ontology.names import name_in
from semantic_agent.tools.ontology_tools import (
    find_one_thing,
    refuse_a_file_of_an_ontology,
    refuse_the_programs_own_places,
)
from semantic_agent.tools.registry import (
    Arguments,
    Question,
    Tool,
    ToolContext,
    ToolError,
    for_a_person_only,
    from_the_tool,
    the_file,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.agents.provider import Provider
    from semantic_agent.alignments import Alignment, Candidates, Part
    from semantic_agent.alignments.by_letters import FoundByLetters
    from semantic_agent.alignments.judging import JudgedThing, Judging, Matched, NamedThing
    from semantic_agent.ontology import Ontology

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# find_candidates
# ---------------------------------------------------------------------------


class PartArguments(Arguments):
    """The four arguments that name a part of the first ontology and a part of the second."""

    source_root: str | None = Field(
        default=None,
        description=(
            "A class of the first ontology. Only that class and its descendants are "
            "worked on, with the properties that have one of them as domain or range."
        ),
    )
    source_block: str | None = Field(
        default=None,
        description=(
            "The id of a block of the first ontology, such as b-0d0162bffa. Only the "
            "classes and properties the block is about are worked on."
        ),
    )
    source_part: int | None = from_the_tool(
        "find_parts",
        default=None,
        ge=1,
        description=(
            "The number of a part of the first ontology, as find_parts gives it. Only the "
            "things of that part are worked on."
        ),
    )
    target_root: str | None = Field(
        default=None,
        description=(
            "A class of the second ontology. Partners are looked for only among that "
            "class, its descendants and their properties."
        ),
    )
    target_block: str | None = Field(
        default=None,
        description=(
            "The id of a block of the second ontology. Partners are looked for only among "
            "the classes and properties the block is about."
        ),
    )
    target_part: int | None = from_the_tool(
        "find_parts",
        default=None,
        ge=1,
        description=(
            "The number of a part of the second ontology, as find_parts gives it. Partners "
            "are looked for only among the things of that part."
        ),
    )


def the_part(
    context: ToolContext,
    ontology: Ontology,
    name: str,
    root: str | None,
    block: str | None,
    which: str,
    number: int | None = None,
) -> Part | None:
    """Return the part of an ontology that a root, a block or a number names; None for the whole.

    ``name`` is what the project calls the ontology, and ``which`` says
    which ontology it is, for the messages: "the first ontology", "the
    second ontology", or "the ontology" where a tool works on one
    (``subsumption_tools.py`` uses this too). ``number`` is the number of a
    part in the list of parts (``alignments/parts.py``).

    Raises:
        ToolError: if a part is named in more than one way; if the root is no
            class of the ontology; if there is no such block, it is a block
            of another ontology, or it names no class or property; if the
            ontology has no part of that number.
    """

    if root is None and block is None and number is None:
        return None
    if root is not None and block is not None:
        msg = f"name a part of {which} by a root or by a block, not by both"
        raise ToolError(msg)
    if number is not None:
        if root is not None or block is not None:
            msg = f"name a part of {which} by its number, or by a root or a block, not by both"
            raise ToolError(msg)
        return _the_part_with_number(ontology, name, number)

    if root is not None:
        iri = find_one_thing(context, ontology, root, name)
        if iri not in ontology.classes:
            msg = (
                f"'{root}' is not a class of '{name}'; a root is a class, and the part is "
                "that class and its descendants"
            )
            raise ToolError(msg)
        return part_below(ontology, iri)

    assert block is not None  # (said for the type checker: one of the two is given)
    # A block may be named with its version, "b-0d0162bffa@6c3e9f12": what a
    # block is about is the same for all its versions.
    block_id = block.partition("@")[0]
    found = BlockStore(context.workspace.blocks_dir).find(block_id)
    if found is None:
        advice = context.words(
            for_a_person="; see them with 'semantic-agent block list'",
            for_a_model=". Use list_blocks to see them",
        )
        msg = f"there is no block '{block}'" + advice
        raise ToolError(msg)
    if found.ontology != name:
        msg = f"block {found.id} is a block of '{found.ontology}', not of '{name}'"
        raise ToolError(msg)
    part = part_of_a_block(ontology, found.id, found.about)
    if not part.things:
        msg = f"block {found.id} is about no class and no property of '{name}'"
        raise ToolError(msg)
    return part


def _the_part_with_number(ontology: Ontology, name: str, number: int) -> Part:
    """Return the part that the list of parts has under this number.

    Raises:
        ToolError: if the ontology has no such part.
    """

    parts = parts_of(ontology)
    if number > len(parts):
        log.debug("no part %d of '%s': it has %d part(s)", number, name, len(parts))
        has = "only part 1" if len(parts) == 1 else f"the parts 1 to {len(parts)}"
        msg = f"'{name}' has no part {number}; it has {has}"
        raise ToolError(msg)
    part = parts[number - 1]
    log.log(DETAIL, "part %d of '%s': %d things", number, name, len(part.things))
    return part


def _the_two_parts(
    context: ToolContext,
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    named: PartArguments,
) -> tuple[Part | None, Part | None]:
    """Return the part of the first ontology and of the second that a call names.

    ``source`` and ``target`` are what the project calls the two
    ontologies, and ``named`` the six arguments that name a part. None
    for an ontology that is taken whole.

    Raises:
        ToolError: if a part is not named well (see ``the_part``).
    """

    source_part = the_part(
        context,
        first,
        source,
        named.source_root,
        named.source_block,
        "the first ontology",
        named.source_part,
    )
    target_part = the_part(
        context,
        second,
        target,
        named.target_root,
        named.target_block,
        "the second ontology",
        named.target_part,
    )
    return source_part, target_part


# ---------------------------------------------------------------------------
# find_parts
# ---------------------------------------------------------------------------


class FindPartsArguments(Arguments):
    source: str = Field(description="The name of one ontology.")
    target: str = Field(description="The name of the other.")
    alignment: str | None = Field(
        default=None,
        description=(
            "The id of an alignment between the two, such as a-3f9a1c0b72. Each line then "
            "also says how many pairs it has from that part, so you see where to go on."
        ),
    )


def find_parts(context: ToolContext, arguments: FindPartsArguments) -> str:
    """Cut the smaller of two ontologies into parts, and say how much work is in each.

    Raises:
        ManifestError: if the project has no ontology of one of the names.
        AlignmentError: if the two names are the same; if there is no such
            alignment, or it is one between other ontologies.
    """

    workspace = context.workspace
    first, second = the_two_ontologies(workspace, arguments.source, arguments.target)
    alignment = None
    if arguments.alignment is not None:
        alignment = AlignmentStore(workspace.alignments_dir).get(arguments.alignment)
    found = list_of_parts(first, second, arguments.source, arguments.target, alignment)
    text = list_of_parts_as_text(found)
    if not found.parts:
        return text
    # What to do with a number. The ontology that was cut is named first,
    # whichever way round the two were given: then only its part is asked about.
    cut, other = found.cut, found.other
    how = context.words(
        for_a_person=(
            f"To see the candidates of one {cut} part, in the whole of '{other}':\n"
            f"  semantic-agent alignment candidates {cut} {other} --method letters "
            "--source-part 1\n"
            f"With --target-part N it looks in that {other} part only, and misses partners that "
            "lie elsewhere."
        ),
        for_a_model=(
            # In the order the caller named them: the pairs are kept in it.
            f"To match one {cut} part with the whole of '{other}', call match_ontologies with "
            f"source '{arguments.source}', target '{arguments.target}', method 'grouped' and "
            f"{'source_part' if cut == arguments.source else 'target_part'} set to its number.\n"
            f"To see only its candidates, call find_candidates with source '{cut}', target "
            f"'{other}', method 'letters' and source_part set to its number.\n"
            f"Name a {other} part too only to look there alone: partners that lie elsewhere are "
            "then missed."
        ),
    )
    return f"{text}\n\n{how}"


class FindCandidatesArguments(PartArguments):
    source: str = Field(description="The name of the first ontology.")
    target: str = Field(description="The name of the second ontology, in which to look.")
    entity: str | None = Field(
        default=None,
        description=(
            "One class or property of the first ontology: its IRI, the last part of its "
            "IRI, or a label. Without it: every class and property of the first ontology, "
            "or of the part of it that is named."
        ),
    )
    # Whoever calls the tool chooses, a person or an agent: which way helps
    # depends on the two ontologies, and the description says when.
    method: Literal["words", "letters"] = Field(
        default="words",
        description=(
            'How names are compared. "words": by the whole words they share. "letters": by '
            "how they are written, alternative labels and synonyms included."
        ),
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description=(
            f"At most this many candidates for a thing. Left out: {USUAL_LIMIT} by words, "
            f"{USUAL_LIMIT_BY_LETTERS} by letters."
        ),
    )


def find_candidates(context: ToolContext, arguments: FindCandidatesArguments) -> str:
    """Find, for the things of one ontology, the things of another that could be the same.

    By the words they share, or by how their names are written, as
    ``arguments.method`` says.

    Raises:
        ManifestError: if the project has no ontology of one of the names.
        AlignmentError: if the two names are the same.
        ToolError: if ``entity`` is no thing of the first ontology, names
            several, or is an individual; or if a part is not named well
            (see ``the_part``).
    """

    first, second = the_two_ontologies(context.workspace, arguments.source, arguments.target)
    source_part, target_part = _the_two_parts(
        context, first, second, arguments.source, arguments.target, arguments
    )

    # Which thing is asked about, if one is. It is found before the work
    # is done, so that a wrong name costs nothing.
    asked = None
    if arguments.entity is not None:
        if source_part is not None:
            msg = "name one thing, or a part of the first ontology, not both"
            raise ToolError(msg)
        asked = find_one_thing(context, first, arguments.entity, arguments.source)
        if asked in first.individuals:
            msg = (
                f"'{arguments.entity}' is an individual; candidates are found for classes "
                "and properties"
            )
            raise ToolError(msg)

    if arguments.method == "letters":
        found_alike = candidates_by_letters(
            first,
            second,
            arguments.source,
            arguments.target,
            arguments.limit or USUAL_LIMIT_BY_LETTERS,
            source_part=source_part,
            target_part=target_part,
        )
        return _candidates_by_letters_as_text(found_alike, first, second, arguments, asked)

    candidates = candidates_between(
        first,
        second,
        arguments.source,
        arguments.target,
        arguments.limit or USUAL_LIMIT,
        source_part=source_part,
        target_part=target_part,
    )
    if asked is None:
        return candidates_as_text(candidates, first, second)

    # One thing: its candidates, each on a line of its own, as a search
    # writes what it found.
    thing = candidates.of(asked)
    if thing is not None and thing.in_both:
        return (
            f"'{arguments.entity}' is the same thing in both ontologies, with the same IRI: "
            "it is no pair, and has no candidates."
        )
    if thing is None or not thing.candidates:
        where = f"'{arguments.target}'"
        if target_part is not None:
            where += f" ({target_part.in_words})"
        return f"'{arguments.entity}' has no candidate in {where}."
    lines = []
    for candidate in thing.candidates:
        if candidate.iri in second.classes:
            labels = second.classes[candidate.iri].labels
        else:
            labels = second.properties[candidate.iri].labels
        found = Found(score=candidate.score, iri=candidate.iri, sort=thing.sort)
        line = found_as_a_line(found, labels)
        if candidate.iri == thing.easy:
            line += "  (easy)"
        lines.append(line)
    return "\n".join(lines)


def _candidates_by_letters_as_text(
    found: FoundByLetters,
    first: Ontology,
    second: Ontology,
    arguments: FindCandidatesArguments,
    asked: str | None,
) -> str:
    """Write candidates by letters, as ``find_candidates`` writes those by words.

    ``asked`` is the IRI of the one thing that was asked about, if one was:
    then its candidates stand each on a line of its own.
    """

    if asked is None:
        return found_by_letters_as_text(found, first, second)
    thing = found.of(asked)
    if thing is not None and thing.in_both:
        return (
            f"'{arguments.entity}' is the same thing in both ontologies, with the same IRI: "
            "it is no pair, and has no candidates."
        )
    if thing is None or not thing.candidates:
        return f"'{arguments.entity}' has no candidate in '{arguments.target}'."
    lines = []
    for candidate in thing.candidates:
        records = second.classes if candidate.iri in second.classes else second.properties
        line = found_as_a_line(
            Found(score=candidate.score, iri=candidate.iri, sort=thing.sort),
            records[candidate.iri].labels,
        )
        lines.append(line + how_it_was_found(thing, candidate))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# judge_candidates
# ---------------------------------------------------------------------------


class JudgeCandidatesArguments(PartArguments):
    source: str = Field(description="The name of the first ontology.")
    target: str = Field(description="The name of the second ontology.")
    entity: str | None = Field(
        default=None,
        description=(
            "One class or property of the first ontology: its IRI, the last part of its "
            "IRI, or a label. Without it: every class and property of the first ontology, "
            "or of the part of it that is named."
        ),
    )
    limit: int = Field(
        default=USUAL_LIMIT,
        ge=1,
        le=50,
        description="At most this many candidates are shown to the model for a thing.",
    )
    model: str | None = Field(
        default=None,
        description=(
            "The name of one of the project's models, or NAME:MODEL-ID for another model "
            "that is reached the same way, to make the judgments. Leave out "
            "for the model the settings name for judgments."
        ),
    )
    effort: str | None = Field(
        default=None,
        description=(
            "How hard that model thinks: one of the levels it takes, such as low, medium "
            "or high. Leave out for the level the settings name for judgments, or else "
            "that of the model's table."
        ),
    )
    max_judgments: int | None = Field(
        default=None,
        ge=1,
        description=(
            "At most this many new judgments in this call. Leave out for the limit of "
            "the settings. An answer that is kept already does not count."
        ),
    )
    anew: bool = Field(
        default=False,
        description="True: ask the model again, also where an answer is kept already.",
    )


def judge_candidates(context: ToolContext, arguments: JudgeCandidatesArguments) -> str:
    """Ask a model, thing by thing, which candidate means the same, and give its answers.

    Raises:
        ManifestError: if the project has no ontology or no model of a name
            that is given.
        AlignmentError: if the two ontologies are the same one.
        AgentError: if the model does not take the effort that is asked for.
        ToolError: if ``entity`` or a part is not named well.
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached.
    """

    from semantic_agent.alignments import judging

    workspace = context.workspace
    first, second = the_two_ontologies(workspace, arguments.source, arguments.target)
    source_part, target_part = _the_two_parts(
        context, first, second, arguments.source, arguments.target, arguments
    )
    asked = None
    if arguments.entity is not None:
        if source_part is not None:
            msg = "name one thing, or a part of the first ontology, not both"
            raise ToolError(msg)
        asked = find_one_thing(context, first, arguments.entity, arguments.source)
        if asked in first.individuals:
            msg = (
                f"'{arguments.entity}' is an individual; candidates are judged for classes "
                "and properties"
            )
            raise ToolError(msg)

    # Which model judges is found before anything is sent.
    judge = the_judge(context, arguments.model, arguments.effort)
    max_new = arguments.max_judgments or workspace.settings.agents.max_judgments

    candidates = candidates_between(
        first,
        second,
        arguments.source,
        arguments.target,
        arguments.limit,
        source_part=source_part,
        target_part=target_part,
    )
    if asked is not None:
        # One thing: the others are left out of what is judged.
        only = candidates.of(asked)
        candidates = replace(candidates, things=(only,) if only is not None else ())
    if arguments.anew:
        _refuse_anew_beyond_the_limit(context, candidates, max_new)

    # Say where the things and their labels are about to be sent, before
    # anything is sent.
    context.show_line(f"Judging with model {judge.in_words}: at most {max_new} new judgments.")
    judged = judging.judge_candidates(
        candidates,
        first,
        second,
        judge.provider,
        store=judge.store,
        model=judge.name,
        effort=judge.effort,
        asked_by=who_makes_it(context),
        max_new=max_new,
        anew=arguments.anew,
        report=_progress_shown(context, first, second),
    )
    to_go_on = context.words(
        for_a_person=(
            "Run it again to go on: what is judged is kept. --max-judgments raises the limit"
        ),
        for_a_model=(
            "Call it again to go on: what is judged is kept. max_judgments raises the limit"
        ),
    )
    # A person who watched has seen every answer as it came, in full: the
    # result does not list them a second time. (A model is shown no line
    # while the tool works, and gets them all here. With one thing to judge
    # no line was shown: see _progress_shown.)
    to_judge = len(judged.judged) + judged.not_reached
    watched = context.read_by_a_person and context.show is not None and to_judge > 1
    return judging.judging_as_text(judged, first, second, to_go_on=to_go_on, each_thing=not watched)


def _progress_shown(
    context: ToolContext, first: Ontology, second: Ontology
) -> Callable[[int, int, JudgedThing], None]:
    """Return what shows each answer as it comes, for a call that judges thing by thing.

    A call can make many requests to a model, and takes as long. Whoever
    watches sees a line for each answer when it is back, with its place
    among the things to judge. With one thing to judge there is nothing to
    wait through, and no line. (A model reads what the tool returns at the
    end: see ``ToolContext.show_line``.)
    """

    from semantic_agent.alignments.judging import progress_line

    def show(place: int, of: int, thing: JudgedThing) -> None:
        if of > 1:
            context.show_line(progress_line(place, of, thing, first, second))

    return show


def _refuse_anew_beyond_the_limit(context: ToolContext, candidates: Candidates, limit: int) -> None:
    """Refuse to ask anew about more things than one call may judge.

    Asked anew, every thing is asked again, whatever is kept. A call that
    stopped at the limit could not be gone on with: the next call, asked
    anew too, would ask the same first things again, and without "anew" it
    would mix new answers with old ones. So everything has to fit into the
    one call, and what does not is refused before anything is sent.

    Raises:
        ToolError: if more things have candidates than ``limit``.
    """

    to_judge = sum(1 for thing in candidates.things if thing.candidates and not thing.in_both)
    if to_judge <= limit:
        return
    raise_it = context.words(
        for_a_person=f"raise the limit with --max-judgments {to_judge}",
        for_a_model=f"set max_judgments to {to_judge}",
    )
    msg = (
        f"asked anew, every thing is asked again in one call: {to_judge} things have "
        f"candidates, and one call makes at most {limit} new judgments. Name a part of the "
        f"ontology, or {raise_it}"
    )
    raise ToolError(msg)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Judge:
    """The model that makes the judgments of one call, and what a judgment needs of it."""

    name: str  # the model's name in the settings, such as "claude"
    effort: str | None  # how hard it thinks; None: the model's own default
    in_words: str  # for the line that says where things are sent, before anything is
    provider: Provider  # the way to reach it
    store: JudgmentStore  # where its answers are kept


def the_judge(context: ToolContext, model: str | None, effort: str | None) -> Judge:
    """Find the model that makes judgments, and what a judgment needs of it.

    Which model: the one named for this call; else the one the settings name
    for judgments (``judge_model``); else the model of the run or the chat
    that asks; else, for a command, the model of agents. How hard it
    thinks: ``effort``, the level named for this call; else the one the
    settings name for judgments (``judge_effort``); else as hard as in the
    run, if it is the run's own model, or the level of the model's table.

    The tools of other files that ask for a judgment use it too
    (``subsumption_tools.py``), so that one rule says which model judges.

    Raises:
        ManifestError: if the project has no model of that name.
        AgentError: if the model does not take the effort that is asked for.
    """

    from semantic_agent.agents.describe import (
        AgentError,
        model_in_words,
        model_that_judges,
        with_effort,
    )
    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.agents.providers import provider_for

    workspace = context.workspace
    settings = workspace.settings.agents
    # A level that the model does not take is refused in the words of
    # whoever named it: the option or argument of this call, or the settings.
    word = context.words(for_a_person="--effort", for_a_model="effort")
    from_the_settings = effort is None and settings.judge_effort is not None
    if from_the_settings:
        effort = settings.judge_effort
        word = "judge_effort in the settings"
    try:
        if model is not None:
            name, config = workspace.model(model)
            whose = "named for this call"
        else:
            name, config = model_that_judges(workspace, context.model)
            if settings.judge_model is not None:
                whose = "judge_model in the settings"
            elif context.model is not None:
                whose = "the model of the run that asks"
            else:
                whose = "the model of agents"
        config = with_effort(name, config, effort, word=word)
    except AgentError as error:
        if not from_the_settings:
            raise
        # The level is the user's, in a settings file. The message says how
        # to put it right; a model that reads it cannot, and is told so.
        msg = (
            f"{error}. Take the line judge_effort out of [agents], set it to a level that "
            "model takes, or name another model with judge_model"
        )
        raise ToolError(
            msg,
            for_a_model=(
                "the settings name an effort for judgments that the judging model does not "
                "take; only the user can put that right. Go on without asking for a judgment"
            ),
        ) from error
    # Which model judges and why that one, and where its effort comes from: a detail.
    if from_the_settings:
        whose_effort = "the effort of judge_effort in the settings"
    elif effort is not None:
        whose_effort = "the effort named for this call"
    else:
        whose_effort = "its own effort"
    log.log(DETAIL, "judgments are made by the model '%s' (%s), with %s", name, whose, whose_effort)
    return Judge(
        name=name,
        effort=config.effort,
        in_words=model_in_words(name, config, effort),
        provider=provider_for(config, report=context.show_line),
        store=JudgmentStore(workspace.judgments_dir),
    )


# ---------------------------------------------------------------------------
# judge_pairs
# ---------------------------------------------------------------------------

# The most questions in one call of judge_pairs, and the most candidates in
# one question. A second opinion is for the few things a caller cannot
# decide; whoever wants every thing judged has judge_candidates.
MOST_QUESTIONS = 10
MOST_CANDIDATES = 5


class QuestionToJudge(Arguments):
    """One question of ``judge_pairs``: a thing, and the candidates the caller names."""

    entity: str = Field(
        description=(
            "A class or property of the first ontology: its IRI, the last part of its "
            "IRI, or a label."
        )
    )
    candidates: list[str] = Field(
        description=(
            "One to five things of the second ontology, each by its IRI, the last part of "
            "its IRI, or a label. One candidate asks about a pair; several ask which of "
            "them it is."
        )
    )
    doubt: str = Field(
        default="",
        description=(
            "One sentence: what you read about these things, and what keeps you from "
            "deciding by yourself. A question without it is not asked."
        ),
    )


class JudgePairsArguments(Arguments):
    source: str = Field(description="The name of the first ontology.")
    target: str = Field(description="The name of the second ontology.")
    questions: list[QuestionToJudge] = Field(
        description="One to ten questions. Each is judged by itself."
    )
    # Which model judges, how hard it thinks, and whether a kept answer is
    # asked again cost the user's money: a person says so, at the command.
    # For an agent the settings decide.
    model: str | None = for_a_person_only(
        default=None,
        description=(
            "The name of one of the project's models, or NAME:MODEL-ID for another model "
            "that is reached the same way, to make the judgments. Leave out "
            "for the model the settings name for judgments."
        ),
    )
    effort: str | None = for_a_person_only(
        default=None,
        description=(
            "How hard that model thinks: one of the levels it takes, such as low, medium "
            "or high. Leave out for the level the settings name for judgments, or else "
            "that of the model's table."
        ),
    )
    anew: bool = for_a_person_only(
        default=False,
        description="True: ask the model again, also where an answer is kept already.",
    )


def judge_pairs(context: ToolContext, arguments: JudgePairsArguments) -> str:
    """Ask a model about the pairs the caller names, and give its answers: a second opinion.

    Everything is checked before anything is sent, so that a wrong name
    costs nothing.

    Raises:
        ManifestError: if the project has no ontology or no model of a name
            that is given.
        AlignmentError: if the two ontologies are the same one.
        AgentError: if the model does not take the effort that is asked for.
        ToolError: if there are too many questions or candidates, a doubt is
            missing, or a thing is not named well.
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached.
    """

    from semantic_agent.alignments import judging

    first, second = the_two_ontologies(context.workspace, arguments.source, arguments.target)

    # 1. What is asked about: every name is looked up before anything is sent.
    things = _the_things_asked_about(context, arguments, first, second)
    judge = the_judge(context, arguments.model, arguments.effort)
    questions = judging.questions_of(things, first, second)

    # 2. An agent's allowance, for its run or, in a chat, for one message.
    asker = who_makes_it(context)
    left = None
    if has_an_allowance(context):
        new = judging.how_many_are_new(questions, judge.provider, judge.effort, judge.store)
        left = questions_left(
            context,
            judge,
            new,
            asker,
            if_none_is_left=(
                "keep the pair if you are sure; if not, leave it out and name it in your summary"
            ),
            if_some_are_left=(
                "keep a pair if you are sure; if not, leave it out and name it in your summary"
            ),
        )

    # 3. The judgments. (Say where the things and their labels are about to
    # be sent, before anything is sent.)
    count = len(questions)
    context.show_line(
        f"Judging with model {judge.in_words}: "
        f"{'1 question' if count == 1 else f'{count} questions'}."
    )
    judged = judging.judge_named(
        things,
        questions,
        judge.provider,
        store=judge.store,
        model=judge.name,
        effort=judge.effort,
        asked_by=asker,
        anew=arguments.anew,
    )
    text = judging.answers_as_text(judged, first, second, arguments.source, arguments.target)
    if left is not None:
        left -= sum(1 for one in judged if not one.kept_already)
        allowance = context.workspace.settings.agents.max_questions
        where = "for this message" if context.since is not None else "in this run"
        text += f"\n{left} of {allowance} questions are left {where}."
    return text


def _the_things_asked_about(
    context: ToolContext, arguments: JudgePairsArguments, first: Ontology, second: Ontology
) -> list[NamedThing]:
    """Return the questions of a call of ``judge_pairs``, each name looked up and checked.

    Raises:
        ToolError: if there are too many questions or candidates; an agent
            gives no doubt; a thing is not named well, or is an
            individual; a thing is asked about itself; or a class is held
            against a property.
    """

    from semantic_agent.alignments.judging import NamedThing

    count = len(arguments.questions)
    if not 1 <= count <= MOST_QUESTIONS:
        msg = (
            f"one call asks 1 to {MOST_QUESTIONS} questions, and this one has {count}: a second "
            "opinion is for the few things you cannot decide by yourself"
        )
        raise ToolError(msg)

    things = []
    for question in arguments.questions:
        # An agent says what keeps it from deciding. A person at the
        # terminal need not: the command is theirs.
        doubt = question.doubt.strip()
        if not doubt and not context.read_by_a_person:
            msg = (
                f"the question about '{question.entity}' has no doubt: say in one sentence "
                "what you read about these things and what keeps you from deciding. If "
                "nothing does, decide by yourself"
            )
            raise ToolError(msg)

        thing = _a_class_or_property(context, first, question.entity, arguments.source)
        sort = "class" if thing in first.classes else "property"

        if not 1 <= len(question.candidates) <= MOST_CANDIDATES:
            msg = (
                f"a question names 1 to {MOST_CANDIDATES} candidates, and the one about "
                f"'{question.entity}' names {len(question.candidates)}"
            )
            raise ToolError(msg)
        candidates = []
        for named in question.candidates:
            candidate = _a_class_or_property(context, second, named, arguments.target)
            if candidate == thing:
                msg = (
                    f"'{named}' is the same thing in both ontologies, with the same IRI: "
                    "it is no pair, and there is nothing to judge"
                )
                raise ToolError(msg)
            # A class is compared with classes, a property with properties,
            # as candidates are found (see alignments/candidates.py).
            its_sort = "class" if candidate in second.classes else "property"
            if its_sort != sort:
                msg = (
                    f"'{question.entity}' is a {sort} and '{named}' is a {its_sort}: a class "
                    "is compared with classes, a property with properties"
                )
                raise ToolError(msg)
            # A candidate that is named twice is shown once.
            if candidate not in candidates:
                candidates.append(candidate)
        things.append(NamedThing(iri=thing, sort=sort, candidates=tuple(candidates), doubt=doubt))
    return things


def has_an_allowance(context: ToolContext) -> bool:
    """Say whether whoever asks for a second opinion has an allowance of questions.

    An agent has one, in its run or its chat. A person has none: at the
    terminal with the command, and also when they try the tool by hand
    with 'tool run', which gives the tool what a model would and is no run.
    (The second opinion on a new concept, in ``subsumption_tools.py``, has
    the same allowance: one for all the second opinions of a run.)
    """

    # Imported here, not at the top: the agents read this package in turn.
    from semantic_agent.agents.record import run_id_of

    return not context.read_by_a_person and run_id_of(context.caller) is not None


def questions_left(
    context: ToolContext,
    judge: Judge,
    new: int,
    asker: str,
    *,
    if_none_is_left: str,
    if_some_are_left: str,
) -> int:
    """Return how many questions an agent has left, before those of this call are asked.

    An agent has an allowance of questions (``max_questions`` in the
    settings): for a run, or in a chat for one message of the user's. Only
    a question that would be sent counts against it: an answer that is
    kept costs nothing. ``new`` is how many questions of this call would be
    sent. The two texts say what the agent is to do instead of asking,
    after "decide by yourself:"; they differ from tool to tool.

    Raises:
        ToolError: if this call asks more new questions than are left. The
            call is refused whole, so that the agent chooses which to ask.
    """

    from semantic_agent.alignments import judging

    allowance = context.workspace.settings.agents.max_questions
    asked = len(judging.second_opinions_asked_by(asker, judge.store, context.since))
    left = max(allowance - asked, 0)
    if new <= left:
        # Something looked up on the way: a detail.
        log.log(
            DETAIL,
            "%s has %d of %d questions left, and asks %d new one(s)",
            asker,
            left,
            allowance,
            new,
        )
        return left

    of_what = "of this message" if context.since is not None else "of this run"
    if left == 0:
        msg = (
            f"the {allowance} questions {of_what} are used up (max_questions in the "
            f"settings). Decide by yourself: {if_none_is_left}"
        )
    else:
        msg = (
            f"only {left} of the {allowance} questions {of_what} are left "
            f"(max_questions in the settings), and this call asks {new} new ones. Ask "
            f"only about what matters most, and decide the others by yourself: {if_some_are_left}"
        )
    raise ToolError(msg)


def _a_class_or_property(context: ToolContext, ontology: Ontology, named: str, name: str) -> str:
    """Return the IRI of the class or property of an ontology that ``named`` names.

    ``name`` is what the project calls the ontology.

    Raises:
        ToolError: if there is no such thing, the words name several, or it
            is an individual.
    """

    iri = find_one_thing(context, ontology, named, name)
    if iri in ontology.individuals:
        msg = f"'{named}' is an individual of '{name}'; classes and properties are judged"
        raise ToolError(msg)
    return iri


# ---------------------------------------------------------------------------
# match_ontologies
# ---------------------------------------------------------------------------


class MatchOntologiesArguments(PartArguments):
    source: str = Field(description="The name of the first ontology.")
    target: str = Field(description="The name of the second ontology.")
    method: Literal["words", "judgments", "grouped"] = Field(
        description=(
            'How to match. "words": by words alone, with no model: a pair is kept '
            "where a class or property of the first ontology has the same words in a "
            'name or label as one of the second, and neither has a rival. "judgments": '
            "a model is asked, thing by thing, which of the candidates that share words "
            "with it means the same, and the pairs it chooses are kept, one partner each. "
            '"grouped": for large ontologies. Candidates are found by letters, over '
            "alternative labels and synonyms too; clear pairs are kept without a question, "
            "and a model is asked about the others ten at a time. The pairs are kept after "
            "every answer, in a new alignment or in the one you name with 'alignment'."
        )
    )
    # The five below are for the two methods that ask a model. With the
    # method "words" they are refused, so that nobody thinks one was asked.
    limit: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description=(
            'With "judgments" and "grouped": at most this many candidates are shown to the '
            f"model for a thing. Leave out for {USUAL_LIMIT}, and {USUAL_LIMIT_BY_LETTERS} "
            'with "grouped".'
        ),
    )
    model: str | None = Field(
        default=None,
        description=(
            'With "judgments" and "grouped": the name of one of the project\'s models, or '
            "NAME:MODEL-ID, to make the judgments. Leave out for the model the settings name "
            "for judgments."
        ),
    )
    effort: str | None = Field(
        default=None,
        description=(
            'With "judgments" and "grouped": how hard that model thinks, one of the levels '
            "it takes. Leave out for the level the settings name for judgments, or else that "
            "of the model's table."
        ),
    )
    max_judgments: int | None = Field(
        default=None,
        ge=1,
        description=(
            'With "judgments" and "grouped": at most this many new judgments, each a request '
            "to the model, in this call. Leave out for the limit of the settings. An answer "
            "that is kept already does not count."
        ),
    )
    anew: bool = Field(
        default=False,
        description=(
            'With "judgments" and "grouped": true to ask the model again, also where an '
            "answer is kept already."
        ),
    )
    # This one is taken with both methods. By words every pair means the
    # same already, so there it changes nothing, and says nothing false.
    same_only: bool = Field(
        default=False,
        description=(
            "True to keep only the pairs that mean the same. Left out: with "
            '"judgments" and "grouped", a candidate the model chose as narrower or '
            "broader is kept as such a pair too. Set it when only equivalences are wanted. "
            'With "words" every pair means the same already.'
        ),
    )
    # The three below are for the method "grouped" only.
    alignment: str | None = Field(
        default=None,
        description=(
            'With "grouped": the id of an alignment between the two, such as a-3f9a1c0b72, '
            "that the pairs are added to. So a large ontology is matched a part at a time "
            "into one alignment, and a call that reached its limit is gone on with. Leave "
            "out to make a new one."
        ),
    )
    dry_run: bool = Field(
        default=False,
        description=(
            'With "grouped": true to ask nothing and keep nothing, and only be told how '
            "many pairs are clear and how many requests the rest would take."
        ),
    )
    group_size: int | None = for_a_person_only(
        default=None,
        ge=1,
        le=20,
        description=(
            'With "grouped": how many things stand in one request. Leave out for '
            f"{USUAL_GROUP_SIZE}."
        ),
    )


def match_ontologies(context: ToolContext, arguments: MatchOntologiesArguments) -> str:
    """Match two ontologies, keep the pairs as an alignment, and say what was kept.

    Raises:
        ManifestError: if the project has no ontology or no model of a name
            that is given.
        AlignmentError: if the two names are the same.
        AgentError: if the model does not take the effort that is asked for.
        ToolError: if a part is not named well (see ``the_part``); if an
            argument is given that the method does not take; or if a method
            that asks a model is asked for through MCP.
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached.
    """

    _refuse_what_the_method_does_not_take(context, arguments)
    if arguments.method != "words" and context.through_mcp:
        msg = (
            f'matching with the method "{arguments.method}" asks one of the user\'s models, which '
            "costs their money or their plan: it is not run for another program. The "
            "user can run it: semantic-agent alignment match "
            f"{arguments.source} {arguments.target} --method {arguments.method}"
        )
        raise ToolError(msg)

    first, second = the_two_ontologies(context.workspace, arguments.source, arguments.target)
    source_part, target_part = _the_two_parts(
        context, first, second, arguments.source, arguments.target, arguments
    )

    if arguments.method == "judgments":
        return _match_by_judgments(context, arguments, first, second, source_part, target_part)
    if arguments.method == "grouped":
        return _match_in_groups(context, arguments, first, second, source_part, target_part)

    alignment = match_by_words(
        context.workspace,
        arguments.source,
        arguments.target,
        created_by=who_makes_it(context),
        source_part=source_part,
        target_part=target_part,
    )
    if alignment is None:
        # Name the parts that were looked at, if any were.
        of_the_first = f"'{arguments.source}'"
        if source_part is not None:
            of_the_first += f" ({source_part.in_words})"
        of_the_second = f"'{arguments.target}'"
        if target_part is not None:
            of_the_second += f" ({target_part.in_words})"
        return (
            f"No class or property of {of_the_first} has the same words as one of "
            f"{of_the_second} with no rival: no alignment was kept."
        )
    return _what_was_kept(context, alignment, source_part, target_part)


def _refuse_what_the_method_does_not_take(
    context: ToolContext, arguments: MatchOntologiesArguments
) -> None:
    """Refuse an argument that would do nothing with the method that was chosen.

    It is said, so that nobody thinks a model was asked, or that pairs went
    into an alignment they named.

    Raises:
        ToolError: naming the argument and the methods that take it.
    """

    # Each with whether it was given. (A yes-or-no argument is given when
    # it is true.)
    with_a_model = {
        "limit": arguments.limit is not None,
        "model": arguments.model is not None,
        "effort": arguments.effort is not None,
        "max_judgments": arguments.max_judgments is not None,
        "anew": arguments.anew,
    }
    with_groups = {
        "alignment": arguments.alignment is not None,
        "dry_run": arguments.dry_run,
        "group_size": arguments.group_size is not None,
    }

    def named(name: str) -> str:
        return context.words(for_a_person="--" + name.replace("_", "-"), for_a_model=f"'{name}'")

    for name, given in with_groups.items():
        if given and arguments.method != "grouped":
            msg = f'{named(name)} is for the method "grouped" only'
            raise ToolError(msg)
    for name, given in with_a_model.items():
        if given and arguments.method == "words":
            msg = (
                f'{named(name)} is for the methods "judgments" and "grouped"; the method "words" '
                "asks no model"
            )
            raise ToolError(msg)


def _match_in_groups(
    context: ToolContext,
    arguments: MatchOntologiesArguments,
    first: Ontology,
    second: Ontology,
    source_part: Part | None,
    target_part: Part | None,
) -> str:
    """Keep what is clear, ask a model about the rest in groups, and say what came of it.

    The pairs are kept as they come, so whatever ends the call early (the
    limit, a model that cannot be reached) leaves an alignment to go on with.
    """

    from semantic_agent.alignments import grouped
    from semantic_agent.alignments.grouped_text import grouped_as_text, plan_as_text

    workspace = context.workspace
    # An alignment that pairs cannot be added to is refused before any work.
    if arguments.alignment is not None:
        there = may_be_added_to(
            workspace,
            arguments.alignment,
            only_of=_only_of(context, arguments.alignment),
        )
        if (there.source, there.target) != (arguments.source, arguments.target):
            msg = (
                f"alignment {there.id} is from '{there.source}' to '{there.target}'; name the two "
                "ontologies in that order to add to it"
            )
            raise ToolError(msg)

    plan = grouped.plan_groups(
        first,
        second,
        arguments.source,
        arguments.target,
        limit=arguments.limit or USUAL_LIMIT_BY_LETTERS,
        group_size=arguments.group_size or USUAL_GROUP_SIZE,
        source_part=source_part,
        target_part=target_part,
    )
    max_new = arguments.max_judgments or workspace.settings.agents.max_judgments
    if arguments.dry_run:
        return plan_as_text(plan, max_new)
    # Asked anew, a call that stopped at the limit could not be gone on with
    # (see _refuse_anew_beyond_the_limit).
    if arguments.anew and plan.most_requests > max_new:
        raise_it = context.words(
            for_a_person=f"raise the limit with --max-judgments {plan.most_requests}",
            for_a_model=f"set max_judgments to {plan.most_requests}",
        )
        msg = (
            f"asked anew, every question is asked again in one call: up to {plan.most_requests} "
            f"requests, and one call makes at most {max_new} new judgments. Name a part of the "
            f"ontology, or {raise_it}"
        )
        raise ToolError(msg)

    kept_in: list[str] = [arguments.alignment] if arguments.alignment else []

    def when_kept(alignment: Alignment) -> None:
        """Say once, when there is an alignment, where the pairs are kept."""

        if not kept_in:
            kept_in.append(alignment.id)
            context.show_line(f"The pairs are kept in alignment {alignment.id} as they come.")

    # Which model judges is found before anything is sent.
    judge = the_judge(context, arguments.model, arguments.effort)
    if plan.groups:
        context.show_line(
            f"Asking model {judge.in_words}: {plan.to_ask} things in groups of "
            f"{plan.group_size}, at most {max_new} new judgments."
        )
    try:
        found = grouped.match_in_groups(
            workspace,
            plan,
            judge.provider,
            store=judge.store,
            model=judge.name,
            effort=judge.effort,
            asked_by=who_makes_it(context),
            max_new=max_new,
            anew=arguments.anew,
            same_only=arguments.same_only,
            alignment_id=arguments.alignment,
            report=context.show_line,
            when_kept=when_kept,
        )
    except SemanticAgentError as error:
        if not kept_in:
            raise
        # What was decided before is not lost, and whoever reads the error
        # is told where it is.
        kept = f"What was decided before that is kept in alignment {kept_in[0]}. " + context.words(
            for_a_person=f"Go on with --alignment {kept_in[0]}",
            for_a_model=f"Go on with alignment set to {kept_in[0]}",
        )
        raise ToolError(
            f"{error}\n{kept}", for_a_model=f"{error.for_a_model or error}\n{kept}"
        ) from error

    go_on = None
    if found.not_reached:
        there_is = found.alignment.id if found.alignment is not None else None
        person = "run it again" + (f" with --alignment {there_is}" if there_is else "")
        model = "call it again" + (f" with alignment set to {there_is}" if there_is else "")
        go_on = context.words(for_a_person=person, for_a_model=model)
    lines = [grouped_as_text(found, go_on=go_on)]
    if found.alignment is not None:
        lines.append(_where_the_pairs_are(context, found.alignment))
    return "\n".join(lines)


def _where_the_pairs_are(context: ToolContext, alignment: Alignment) -> str:
    """Say which alignment holds the pairs of a run in groups, and how to see it."""

    count = len(alignment.pairs)
    look = context.words(
        for_a_person=f"See it with 'semantic-agent alignment show {alignment.id}'",
        for_a_model=f"See it with show_alignment and the id {alignment.id}",
    )
    pairs = "1 pair" if count == 1 else f"{count} pairs"
    return f"Kept in alignment {alignment.id}, which has {pairs} now. {look}"


def _match_by_judgments(
    context: ToolContext,
    arguments: MatchOntologiesArguments,
    first: Ontology,
    second: Ontology,
    source_part: Part | None,
    target_part: Part | None,
) -> str:
    """Do the fixed run: candidates by words, a judgment for each thing, then an alignment.

    The three steps are done in this order, whatever the model answers. A
    call that reaches the limit on new judgments keeps its judgments and
    no alignment: an alignment of this method is always a whole one. The
    next call goes on where this one stopped, and keeps the alignment when
    every thing is judged.
    """

    from semantic_agent.alignments import judging

    # Which model judges is found before anything is sent.
    judge = the_judge(context, arguments.model, arguments.effort)
    max_new = arguments.max_judgments or context.workspace.settings.agents.max_judgments

    # 1. The candidates by words.
    candidates = candidates_between(
        first,
        second,
        arguments.source,
        arguments.target,
        arguments.limit or USUAL_LIMIT,
        source_part=source_part,
        target_part=target_part,
    )

    if arguments.anew:
        _refuse_anew_beyond_the_limit(context, candidates, max_new)

    # 2. A judgment for each thing that has candidates. (Say where the
    # things and their labels are about to be sent, before anything is sent.)
    context.show_line(f"Judging with model {judge.in_words}: at most {max_new} new judgments.")
    judged = judging.judge_candidates(
        candidates,
        first,
        second,
        judge.provider,
        store=judge.store,
        model=judge.name,
        effort=judge.effort,
        asked_by=who_makes_it(context),
        max_new=max_new,
        anew=arguments.anew,
        report=_progress_shown(context, first, second),
    )

    source = arguments.source + (f" ({source_part.in_words})" if source_part else "")
    target = arguments.target + (f" ({target_part.in_words})" if target_part else "")
    count = len(judged.judged)
    things = "1 thing judged" if count == 1 else f"{count} things judged"
    answers = "1 answer was" if judged.kept_already == 1 else f"{judged.kept_already} answers were"
    head = f"{source} -> {target}: {things}, {answers} kept already"

    if judged.not_reached:
        # Something is held back, and the rule that holds it is named.
        log.debug(
            "no alignment was kept: %d thing(s) are not judged yet, since the limit of %d "
            "new judgments in one call was reached",
            judged.not_reached,
            max_new,
        )
        left = "1 is left" if judged.not_reached == 1 else f"{judged.not_reached} are left"
        # (Asked anew, a call never stops here: see _refuse_anew_beyond_the_limit.)
        again = context.words(for_a_person="Run it again", for_a_model="Call it again")
        return (
            f"{head}; {left}: the limit of {max_new} new judgments in one call was "
            f"reached.\nNo alignment is kept yet. {again} to go on: what is judged is kept."
        )

    # 3. The pairs the model chose, one partner each, as an alignment.
    matched = judging.match_by_judgments(
        context.workspace,
        candidates,
        judged,
        created_by=who_makes_it(context),
        same_only=arguments.same_only,
    )
    lines = _the_run_in_words(context, head, judged, matched, first, second, arguments.same_only)
    if matched.alignment is not None:
        lines.append(_what_was_kept(context, matched.alignment, source_part, target_part))
    return "\n".join(lines)


def _the_run_in_words(
    context: ToolContext,
    head: str,
    judged: Judging,
    matched: Matched,
    first: Ontology,
    second: Ontology,
    same_only: bool,
) -> list[str]:
    """Write what a finished fixed run came to: a line of counts, and what was left out.

    ``head`` is the beginning of the first line, which names the two
    ontologies and how many things were judged. The lines say how many
    pairs of each relation were kept, which things lost their partner to a
    stronger pair, and, where no pair was kept at all, that there is no
    alignment.
    """

    kept = matched.alignment.pairs if matched.alignment is not None else ()
    with_none = sum(1 for thing in judged.judged if thing.partner is None)
    in_pairs = "1 pair" if len(kept) == 1 else f"{len(kept)} pairs"
    # How many pairs of each relation, as "40 same, 3 narrower, 1 broader".
    counts = []
    for relation in ("same", "narrower", "broader"):
        count = sum(1 for pair in kept if pair.relation == relation)
        counts.append(f"{count} {relation}")
    first_line = (
        f"{head}; {in_pairs} ({', '.join(counts)}), {matched.not_sure} of them not sure; "
        f"{with_none} with none; {len(matched.lost)} lost their partner to a stronger pair; "
        f"{judged.no_candidate} had no candidate"
    )
    if same_only:
        # What the option left out is said, so that it is not taken for "none".
        option = context.words(for_a_person="--same-only", for_a_model="same_only")
        first_line += f"; {matched.left_out} chosen as narrower or broader and left out ({option})"
    if judged.in_both:
        are = "is" if judged.in_both == 1 else "are"
        first_line += f"; {judged.in_both} {are} in both ontologies"

    lines = [first_line]
    # Each thing whose partner went to another is named: a person or an
    # agent may want to look at it.
    for thing, partner, winner in matched.lost:
        lines.append(
            f"  {name_in(first, thing)} chose {name_in(second, partner)}, which "
            f"{name_in(first, winner)} keeps"
        )
    if matched.alignment is None:
        nothing = "as the same" if same_only else "at all"
        lines.append(f"The model chose no candidate {nothing}: no alignment was kept.")
    return lines


def who_makes_it(context: ToolContext) -> str:
    """Say under whose name a record is made: the person at the terminal, or the caller.

    An alignment and a judgment both say who made or asked for them.
    (``subsumption_tools.py`` uses it too.)
    """

    if context.read_by_a_person:
        return context.person or "User"
    return context.caller


def _what_was_kept(
    context: ToolContext,
    alignment: Alignment,
    source_part: Part | None = None,
    target_part: Part | None = None,
) -> str:
    """Say which alignment was kept, how many pairs it has, and how to see it.

    ``source_part`` and ``target_part`` are the parts it was made for, if
    it was made for parts: they are named after their ontologies.
    """

    count = len(alignment.pairs)
    pairs_kept = "1 pair, proposed" if count == 1 else f"{count} pairs, each proposed"
    look = context.words(
        for_a_person=f"See it with 'semantic-agent alignment show {alignment.id}'",
        for_a_model=f"See it with show_alignment and the id {alignment.id}",
    )
    # An alignment that was made for a part of an ontology names the part.
    source = alignment.source
    if source_part is not None:
        source += f" ({source_part.in_words})"
    target = alignment.target
    if target_part is not None:
        target += f" ({target_part.in_words})"
    return f"Kept alignment {alignment.id}: {source} -> {target}, {pairs_kept}. {look}"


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


def _only_of(context: ToolContext, alignment_id: str) -> str:
    """Say who must have made an alignment for the caller to change it; "" if it does not matter.

    A person may change any. An agent changes its own only, and those of an
    earlier run that its task names (``ToolContext.goes_on_with``).
    """

    if context.read_by_a_person or alignment_id in context.goes_on_with:
        return ""
    return context.caller


def _found_by(context: ToolContext) -> str:
    """Say how the pairs of this call were found.

    A person at the terminal writes pairs by hand; anything else is an
    agent that states pairs itself.
    """

    return BY_HAND if context.read_by_a_person else BY_AN_AGENT


def _as_named(
    context: ToolContext,
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    named: Sequence[PairArgument],
) -> list[NewPair]:
    """Find the things that pairs name, and return the pairs with their IRIs.

    An agent's pair names the judgment it rests on, if it rests on one.

    Raises:
        ToolError: if a name is no thing of its ontology, or names several.
    """

    by_a_person = context.read_by_a_person
    pairs = [
        NewPair(
            source=_the_thing(context, first, pair.source, source, pair),
            target=_the_thing(context, second, pair.target, target, pair),
            relation=pair.relation,
            found_by=_found_by(context),
            reason=pair.reason,
            model_confidence=None if by_a_person else pair.confidence,
        )
        for pair in named
    ]
    return pairs if by_a_person else _with_their_judgments(context, pairs)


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

    found_by = _found_by(context)
    pairs = _as_named(context, first, second, arguments.source, arguments.target, arguments.pairs)
    alignment = keep_alignment(
        workspace,
        arguments.source,
        arguments.target,
        pairs,
        method=found_by,
        created_by=who_makes_it(context),
        note=arguments.note,
    )
    return _what_was_kept(context, alignment)


def _with_their_judgments(context: ToolContext, pairs: list[NewPair]) -> list[NewPair]:
    """Return an agent's pairs, each naming the judgment it rests on, if it rests on one.

    An agent is not asked which judgment a pair rests on: the program
    knows. A judgment records what it was about and who was given its
    answer, so the one for a pair is found among those this agent was given
    (``judgment_for`` in ``alignments/judging.py``). The pair may say
    something else than the judgment did: the answer was advice.

    Keeping the pairs matters more than naming their judgments. If the
    judgments cannot be read (one file of the project is spoiled, say), the
    pairs are returned as they are, and the debug log says why.
    """

    from semantic_agent.agents.judge import JudgmentError, JudgmentStore
    from semantic_agent.alignments.judging import judgment_for

    try:
        every_judgment = JudgmentStore(context.workspace.judgments_dir).all()
    except JudgmentError as error:
        # Out of the ordinary: the pairs are kept without what they rest on.
        log.debug("the pairs of %s do not name their judgments: %s", context.caller, error)
        return pairs
    given = [one for one in every_judgment if one.about and one.was_given_to(context.caller)]
    if not given:
        return pairs

    with_them = []
    for pair in pairs:
        judgment = judgment_for(pair.source, pair.target, pair.relation, given)
        if judgment is None:
            with_them.append(pair)
        else:
            with_them.append(replace(pair, based_on=judgment.id))
    resting = sum(1 for pair in with_them if pair.based_on)
    # Something is decided about what is kept: at the less detailed level.
    log.debug(
        "%d of the %d pair(s) %s keeps rest on a judgment it was given",
        resting,
        len(pairs),
        context.caller,
    )
    return with_them


# ---------------------------------------------------------------------------
# add_pairs
# ---------------------------------------------------------------------------


class AddPairsArguments(Arguments):
    alignment: str = Field(description="The id of the alignment, such as a-3f9a1c0b72.")
    pairs: list[PairArgument] = Field(
        description="The pairs to add: one, or as many as you have ready."
    )


def add_pairs(context: ToolContext, arguments: AddPairsArguments) -> str:
    """Add pairs to an alignment that is there, and say what became of them.

    Raises:
        ManifestError: if the project no longer has one of its ontologies.
        ToolError: if a name is no thing of its ontology, or names several.
        AlignmentError: if there is no such alignment, it may not be added
            to, or a pair is not good. Then nothing is added.
    """

    workspace = context.workspace
    alignment = AlignmentStore(workspace.alignments_dir).get(arguments.alignment)
    workspace.require_ontology(alignment.source)
    workspace.require_ontology(alignment.target)
    first = workspace.load_snapshot(alignment.source).ontology
    second = workspace.load_snapshot(alignment.target).ontology
    pairs = _as_named(context, first, second, alignment.source, alignment.target, arguments.pairs)
    added = add_to_alignment(
        workspace,
        alignment.id,
        pairs,
        only_of=_only_of(context, arguments.alignment),
    )

    count, now = len(added.added), len(added.alignment.pairs)
    in_all = "1 pair" if now == 1 else f"{now} pairs"
    if count:
        lines = [
            f"Added {count} {'pair' if count == 1 else 'pairs'} to alignment {alignment.id}, "
            f"each proposed. It has {in_all} now."
        ]
    else:
        lines = [f"Nothing to add: alignment {alignment.id} has {in_all}, as before."]
    if added.there_already:
        passed_over = ", ".join(
            f"{name_in(first, pair.source)} and {name_in(second, pair.target)}"
            for pair in added.there_already
        )
        lines.append(f"There already, and left as they were: {passed_over}.")
    if added.several_partners:
        named = ", ".join(name_in(first, iri) for iri in added.several_partners)
        lines.append(f"Now the same as more than one thing of '{alignment.target}': {named}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# remove_pairs
# ---------------------------------------------------------------------------


class RemovePairsArguments(Arguments):
    alignment: str = Field(description="The id of the alignment, such as a-3f9a1c0b72.")
    pairs: list[int | str] = Field(
        description=(
            "The pairs to remove, each by its number in show_alignment, such as 2, or by its "
            "two things, such as Paper=Contribution."
        )
    )


def remove_pairs(context: ToolContext, arguments: RemovePairsArguments) -> str:
    """Take pairs out of an alignment, and name what was taken out.

    Raises:
        AlignmentError: if there is no such alignment, it may not be removed
            from, or a pair cannot be removed. Then nothing is removed.
    """

    result = remove_from_alignment(
        context.workspace,
        arguments.alignment,
        arguments.pairs,
        removed_by=who_makes_it(context),
        only_of=_only_of(context, arguments.alignment),
    )

    alignment = result.alignment
    first, _ = as_it_is_now(context.workspace, alignment.source)
    second, _ = as_it_is_now(context.workspace, alignment.target)
    count, now = len(result.removed), len(alignment.pairs)
    lines = [
        f"Removed {count} {'pair' if count == 1 else 'pairs'} from alignment {alignment.id}. "
        f"It has {'1 pair' if now == 1 else f'{now} pairs'} now. Taken out:"
    ]
    for number, pair in result.removed:
        sign = SIGN_OF[pair.relation]
        lines.append(
            f"  {number}  {name_in(first, pair.source)} {sign} {name_in(second, pair.target)}"
        )
    if result.moved_up:
        show = context.words(
            for_a_person=f"'alignment show {alignment.id}' prints them",
            for_a_model="show_alignment gives them",
        )
        lines.append(f"The pairs after that have moved up and have new numbers: {show}.")
    return "\n".join(lines)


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
# find_missing
# ---------------------------------------------------------------------------


class FindMissingArguments(Arguments):
    alignment: str = Field(description="The id of an alignment, such as a-3f9a1c0b72.")
    offset: int = Field(
        default=1,
        ge=1,
        description="From which thing of the second look on, counted from 1.",
    )
    limit: int = Field(
        default=100, ge=1, le=500, description="How many things of the second look are shown."
    )


def find_missing(context: ToolContext, arguments: FindMissingArguments) -> str:
    """Say what an alignment is missing: what was not looked at, and what stands beside its pairs.

    Raises:
        AlignmentError: if there is no such alignment.
        ManifestError: if the project no longer has one of its ontologies.
    """

    from semantic_agent.agents.judge import JudgmentStore

    workspace = context.workspace
    alignment = AlignmentStore(workspace.alignments_dir).get(arguments.alignment)
    first, second = the_two_ontologies(workspace, alignment.source, alignment.target)
    became = what_became_of(
        first,
        second,
        alignment.source,
        alignment.target,
        [alignment],
        JudgmentStore(workspace.judgments_dir).all(skip_unreadable=True),
    )
    look = second_look(became, candidates_for(became))
    next_one = arguments.offset + arguments.limit
    go_on = context.words(
        for_a_person=f"Use --offset {next_one} to go on.",
        for_a_model=f"Use offset={next_one} to go on.",
    )
    text = missing_as_text(
        became, look, offset=arguments.offset, limit=arguments.limit, go_on=go_on
    )
    # What was looked at then may be something else now.
    changed = [
        f"'{name}' has changed since this alignment was made: what is new in it was not looked at"
        for name, ontology, then in (
            (alignment.source, first, alignment.source_fingerprint),
            (alignment.target, second, alignment.target_fingerprint),
        )
        if ontology.content_hash != then
    ]
    return "\n".join([*changed, text])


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
    same_only: bool = Field(
        default=False,
        description=(
            "Write only the pairs that mean the same, and leave the narrower and broader "
            "ones out. For a file that is to hold equivalences alone."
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
        ToolError: if the file would lie among the program's own files.
    """

    workspace = context.workspace
    to = arguments.to  # the file as it was written: every message names it so
    export = prepare_export(
        workspace,
        arguments.alignment,
        to,
        accepted_only=arguments.accepted_only,
        with_rejected=arguments.with_rejected,
        same_only=arguments.same_only,
    )
    target = the_file(context, to)

    # Never over a file of an ontology, and never among the program's own
    # files, as for the export of an ontology.
    refuse_a_file_of_an_ontology(workspace, to, target)
    refuse_the_programs_own_places(to, target)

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
        name="find_parts",
        group="alignments",
        effect="read",
        command="alignment parts",
        description=(
            "See the whole job of matching two large ontologies on one page. The smaller of "
            "the two is cut into numbered parts of at most 200 classes or properties, "
            "along its hierarchy; every class and property is in exactly one. For each "
            "part you get how many things it has, how many of them have an easy partner, how "
            "many are open (they have candidates and someone has to judge), and which parts "
            "of the other ontology hold most of their candidates. Use it before you match "
            "ontologies that are too large to go through in one go: choose an order, then "
            "work on one part at a time with source_part. The numbers stay the same as long "
            "as the ontology does. Names are compared by letters; no model is asked and "
            "nothing is kept."
        ),
        parameters=FindPartsArguments,
        handler=find_parts,
    ),
    Tool(
        name="find_candidates",
        group="alignments",
        effect="read",
        command="alignment candidates",
        description=(
            "Find, for the classes and properties of one ontology, the things of "
            "another ontology of the project that could be the same, the best first, each "
            "with a score from 0 to 1. You choose how names are compared, with 'method'. "
            '"words", the usual way: things that share whole words in a name or label; 1 '
            'means the same words. "letters": things whose names are written alike, so '
            "that 'Neolithikum' finds 'Neolithic' and 'Wrack' finds 'wreck'; alternative "
            "labels and synonyms count too, and a candidate found by one says which; 1 "
            "means the same letters. Take words first where both ontologies use the same "
            "language and terms. Take letters where words find few or no candidates, "
            "where the labels are in different languages or spellings, or where the "
            "ontologies have synonyms; you can also ask about one thing both ways. Letters "
            "give more candidates, and more that are only alike by chance: judge them by "
            "meaning. A class gets classes, a property gets properties. "
            "'easy' marks a pair with the same words, or the same letters in a label, and "
            "no rival on either side. A "
            "thing that both ontologies have, with the same IRI, is one thing and no "
            "pair: it gets no candidates. With "
            "'entity' you get the candidates of that one thing, one per line; without "
            "it, a line of counts and then one line for each class and property. For a "
            "large ontology work on a part at a time: 'source_root' or 'source_block' "
            "names the part of the first ontology to ask about, 'target_root' or "
            "'target_block' the part of the second to look in. Nothing is kept."
        ),
        parameters=FindCandidatesArguments,
        handler=find_candidates,
    ),
    Tool(
        name="judge_candidates",
        group="alignments",
        # It keeps the answers it gets, as working material, and no
        # alignment: nothing waits for a yes, and nothing leaves the
        # project but what is sent to the model.
        effect="write",
        command="alignment judge",
        description=(
            "Ask a model, thing by thing, which candidate from the second ontology "
            "means the same as a class or property of the first. The candidates are "
            "those find_candidates gives. You get one line for each thing: the "
            "candidate chosen with = (same), < (narrower) or > (broader), or none; "
            "whether the model is sure; its reason; and the id of the judgment. A "
            "thing with no candidate is not asked about. The answers are kept, so "
            "asking again costs nothing; no alignment is kept: do that with "
            "save_alignment. Each judgment is a request to a model, so one call makes "
            "at most max_judgments new ones and says how many things it did not reach. "
            "For a large ontology name a part: source_root, source_block or source_part, and "
            "target_root, target_block or target_part."
        ),
        parameters=JudgeCandidatesArguments,
        handler=judge_candidates,
    ),
    Tool(
        name="judge_pairs",
        group="alignments",
        # As judge_candidates: it keeps judgments, and no alignment.
        effect="write",
        command="alignment judge --with",
        description=(
            "Ask for a second opinion on pairs you are not sure of. A model that sees only "
            "the things you name, each in full, answers for each question: which of your "
            "candidates means the same, if any, with = (same), < (narrower) or > (broader), "
            "or none; whether it is sure; and why. Decide by yourself first: read both "
            "things with describe_entity. Ask only where you would otherwise have to "
            "guess: two candidates fit equally well; the labels agree and the places in "
            "the hierarchy do not, or the other way round; or you cannot tell same from "
            "narrower or broader. Do not ask about a pair you are sure of, and do not ask "
            "about every pair: one call takes at most ten questions, each with one to five "
            "candidates and with your doubt in one sentence, and the number of questions "
            "is limited, for a run or in a chat for one message of the user's; each answer "
            "says how many are left. The answer is advice: you "
            "decide, and you keep the pair yourself, with save_alignment. If the answer is "
            "not sure either, leave the pair out and name it in your summary."
        ),
        parameters=JudgePairsArguments,
        handler=judge_pairs,
    ),
    Tool(
        name="match_ontologies",
        group="alignments",
        # It makes an alignment whose pairs are all "proposed", as
        # save_alignment does: nothing in either ontology changes.
        effect="propose",
        command="alignment match",
        description=(
            "Match two ontologies of the project and keep the pairs that are found as "
            "an alignment. Every pair is kept as proposed, for the user to accept or "
            "reject; nothing in either ontology changes. With the method 'words' no "
            "model is asked: only the easy pairs are kept, those with the same words "
            "and no rival. With the method 'judgments' a model is asked about every "
            "thing that has candidates by words, and the pairs it chooses are kept: as "
            "the same, one partner each, and as narrower or broader, unless same_only is "
            "set; each judgment is a request to a model, so one "
            "call makes at most max_judgments new ones, and keeps the alignment only "
            "when every thing is judged: call it again to go on. It finds no partner "
            "that shares no word with the thing. The method 'grouped' is for large "
            "ontologies: it finds partners by how names are written, synonyms included, "
            "asks a model about ten unclear things in one request, and keeps the pairs as "
            "they come; give 'alignment' to add to one you made before, and 'dry_run' to see "
            "first how many requests it takes. You are then told only the pairs to look at: "
            "those the model is not sure of, and those that lost their partner. The smaller side "
            "asks for its partners in the other: to match a part of the second ontology with the "
            "whole first one, give only target_part. With 'source_root', 'source_block' or "
            "'source_part', and 'target_root', 'target_block' or 'target_part', only a part of "
            "each ontology is matched, and the alignment says so. You are told the id of the "
            "alignment, or that no pair was found and nothing was kept."
        ),
        parameters=MatchOntologiesArguments,
        handler=match_ontologies,
    ),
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
        name="add_pairs",
        group="alignments",
        effect="propose",
        command="alignment add",
        description=(
            "Add pairs to an alignment that you made before in this run or chat, one pair or "
            "many at a time. Use it to build up a large alignment: match one part of the "
            "ontology, keep its pairs, go on with the next part. What was added stays, "
            "whatever happens afterwards. The alignment is one that save_alignment or "
            "match_ontologies made for you, by the id it gave you. Every pair "
            "is kept as proposed. A pair that is there already is passed over. If one pair "
            "is not good, none of this call is added and you are told which."
        ),
        parameters=AddPairsArguments,
        handler=add_pairs,
    ),
    Tool(
        name="remove_pairs",
        group="alignments",
        effect="propose",
        command="alignment remove",
        description=(
            "Take pairs out of an alignment that you made before in this run or chat, to put "
            "a slip of your own right: a pair you should not have kept, or one to add again "
            "with another relation. Name each pair by its number in show_alignment or by its "
            "two things. A removed pair is remembered, so that matching again does not bring "
            "it back; add_pairs does. The pairs after it move up, so their numbers change. "
            "Only a pair that is still proposed can be removed, and the last pair of an "
            "alignment cannot. If one pair cannot be removed, none of this call is and you "
            "are told why."
        ),
        parameters=RemovePairsArguments,
        handler=remove_pairs,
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
        name="find_missing",
        group="alignments",
        effect="read",
        command="alignment missing",
        description=(
            "Check at the end of a matching whether something is missing. First you are told "
            "what became of every class and property of the smaller ontology, and which were "
            "not looked at yet, by their parts. A thing counts as looked at if its partner was "
            "looked for in the whole other ontology, and not in a part of it only. Then comes "
            "the list of partners that a judgment chose and nobody kept, if there are any, and "
            "a second look that does not go by "
            "names: where two things are matched, the subclasses of the one that have no "
            "partner are named with the subclasses of the other that have none, and the same "
            "for superclasses. Go through that list by meaning: 'hand digit' below 'hand' can be "
            "'Finger' below 'Hand'. Most things in it have no partner. 'offset' and 'limit' give "
            "a long list in pages. No model is asked and nothing is kept."
        ),
        parameters=FindMissingArguments,
        handler=find_missing,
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
            "writes the accepted pairs alone, and same_only leaves the narrower and "
            "broader pairs out. An SSSOM table names the licence of the "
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
