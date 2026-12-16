"""Write an alignment as text, for a person or a model to read.

Two forms: one line for a list of alignments (``alignment_line``), and the
whole alignment with its pairs (``alignment_as_text``). The commands
``alignment list`` and ``alignment show`` print them, and the tools
``list_alignments`` and ``show_alignment`` return them, so that a person
and a model read the same.

**An ontology that has changed.** An alignment records the fingerprint each
ontology had when it was made. ``alignment_as_text`` compares it with the
ontology as it is now and says so if they differ, and marks a pair whose
thing is no longer in its ontology. It changes nothing: looking again at
such pairs is for a person, or for a later step.

**A pair kept against its judgment.** A pair may rest on a judgment
(``agents/judge.py``), whose id it names. An agent that asked for a second
opinion decides by itself, so its pair can say something else than the
answer it was given. ``alignment_as_text`` reads the judgment and marks
such a pair with what the judgment said.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from semantic_agent.alignments.make import sort_of
from semantic_agent.alignments.model import SIGN_OF
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology.names import name_in

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from datetime import datetime

    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.alignments.model import Alignment, Pair
    from semantic_agent.ontology import Ontology
    from semantic_agent.workspace import Workspace

# How much of a fingerprint is shown: enough to tell two apart.
_SHOWN_OF_A_FINGERPRINT = 12


def _pairs_in_words(alignment: Alignment) -> str:
    """Say how many pairs an alignment has, and how many of each status.

    Example: ``12 pairs: 9 proposed, 2 accepted, 1 rejected``.
    """

    count = len(alignment.pairs)
    statuses = Counter(pair.status for pair in alignment.pairs)
    parts = [
        f"{statuses[status]} {status}"
        for status in ("proposed", "accepted", "rejected")
        if statuses[status]
    ]
    word = "pair" if count == 1 else "pairs"
    return f"{count} {word}: " + ", ".join(parts)


def alignment_line(alignment: Alignment) -> str:
    """Write an alignment as one line of a list.

    Example::

        a-3f9a1c0b72  cmt -> conference  2 pairs: 2 proposed  by hand  2026-12-10
    """

    made = alignment.created_at.strftime("%Y-%m-%d")
    # An alignment that was made for a part of an ontology says so here;
    # which part, `alignment show` says.
    source = alignment.source + (" (a part)" if alignment.part_of("source") else "")
    target = alignment.target + (" (a part)" if alignment.part_of("target") else "")
    return (
        f"{alignment.id}  {source} -> {target}  "
        f"{_pairs_in_words(alignment)}  {alignment.method}  {made}"
    )


def _what_its_judgment_said(
    judgments: JudgmentStore, pair: Pair, made_at: datetime, second: Ontology | None
) -> str:
    """Return what the judgment a pair rests on answered, if the pair says something else.

    An agent that asked for a second opinion decides by itself: its pair
    may differ from the answer it was given. Then this is the answer, as
    ``none`` or as a sign and a name; otherwise, and for a pair that rests
    on no judgment, the empty text.

    ``made_at`` is when the pair's alignment was made. A judgment that was
    asked anew since then holds another answer than the pair rested on
    (the new answer is kept under the same id), so the two are not
    compared: nothing is said.
    """

    from semantic_agent.alignments.judging import agrees, what_it_chose

    judgment = judgments.find(pair.based_on)
    if judgment is None or judgment.asked_at > made_at:
        return ""
    if agrees(judgment, pair.target, pair.relation):
        return ""
    partner, relation = what_it_chose(judgment)
    if partner is None:
        return "none"
    return f"{SIGN_OF[relation]} {name_in(second, partner)}"


def as_it_is_now(workspace: Workspace, name: str) -> tuple[Ontology | None, str]:
    """Return an ontology of the project as it is now, and its fingerprint.

    ``(None, "")`` if the project no longer has the ontology, or it cannot
    be read: the alignment is shown all the same.
    """

    if name not in workspace.config.ontologies:
        return None, ""
    try:
        snapshot = workspace.load_snapshot(name)
    except SemanticAgentError:
        return None, ""
    return snapshot.ontology, snapshot.content_hash


def alignment_as_text(workspace: Workspace, alignment: Alignment, *, full: bool = False) -> str:
    """Write an alignment with its pairs.

    Example::

        Alignment a-3f9a1c0b72: cmt -> conference
          made by hand by ann, 2026-12-10 14:02
          cmt at fingerprint 64967b9df9c7; conference at 1544128c22ce

          1  Author = Author        1.00  proposed  by hand
          2  Paper  = Contribution  1.00  proposed  by hand

    A thing is shown by its short name. With ``full``, each pair is
    followed by its two IRIs, its reason, what it rests on, and the number
    a model gave for it, where there is one.
    """

    made = alignment.created_at.strftime("%Y-%m-%d %H:%M")
    lines = [
        f"Alignment {alignment.id}: {alignment.source} -> {alignment.target}",
        f"  made {alignment.method} by {alignment.created_by}, {made}",
        f"  {alignment.source} at fingerprint "
        f"{alignment.source_fingerprint[:_SHOWN_OF_A_FINGERPRINT]}; {alignment.target} at "
        f"{alignment.target_fingerprint[:_SHOWN_OF_A_FINGERPRINT]}",
    ]
    # Which part of each ontology it was made for, if not for the whole.
    # The two ontologies as they are now: to name things by, and to say
    # what has changed since.
    first, first_now = as_it_is_now(workspace, alignment.source)
    second, second_now = as_it_is_now(workspace, alignment.target)

    for name, ontology, root, part in (
        (alignment.source, first, alignment.source_root, alignment.part_of("source")),
        (alignment.target, second, alignment.target_root, alignment.part_of("target")),
    ):
        if root:
            # The root by its name, with its label where the name is an id.
            lines.append(f"  of {name} only: {name_in(ontology, root)} and its descendants")
        elif part:
            lines.append(f"  of {name} only: {part}")
    if alignment.note:
        lines.append(f"  note: {alignment.note}")

    for name, ontology, now, then in (
        (alignment.source, first, first_now, alignment.source_fingerprint),
        (alignment.target, second, second_now, alignment.target_fingerprint),
    ):
        if ontology is None:
            lines.append(f"  {name} is no longer an ontology of the project")
        elif now != then:
            lines.append(f"  {name} has changed since this alignment was made")
    lines.append("")

    # The columns are as wide as their longest entry, so that the signs and
    # the numbers stand below each other.
    # (A thing is named by the last part of its IRI, and with its label
    # beside it where that name is an id: see ``ontology/names.py``.)
    sources = [name_in(first, pair.source) for pair in alignment.pairs]
    targets = [name_in(second, pair.target) for pair in alignment.pairs]
    number_width = len(str(len(alignment.pairs)))
    source_width = max(len(name) for name in sources)
    target_width = max(len(name) for name in targets)

    # The judgments that pairs rest on: to say where a pair differs from its own.
    # (Imported here, not at the top: the agents read this package for the
    # alignments they check.)
    from semantic_agent.agents.judge import JudgmentStore

    judgments = JudgmentStore(workspace.judgments_dir)

    for number, pair in enumerate(alignment.pairs, start=1):
        line = (
            f"  {number:>{number_width}}  {sources[number - 1]:<{source_width}} "
            f"{SIGN_OF[pair.relation]} {targets[number - 1]:<{target_width}}  "
            f"{pair.confidence:.2f}  {pair.status:<8}  {pair.found_by}"
        )
        # A thing that its ontology no longer has.
        gone = []
        if first is not None and sort_of(first, pair.source) is None:
            gone.append(f"{sources[number - 1]} is no longer in {alignment.source}")
        if second is not None and sort_of(second, pair.target) is None:
            gone.append(f"{targets[number - 1]} is no longer in {alignment.target}")
        if gone:
            line += "  (" + "; ".join(gone) + ")"
        # A pair that says something else than the judgment it rests on:
        # the judgment was advice, and whoever kept the pair decided.
        said = _what_its_judgment_said(judgments, pair, alignment.created_at, second)
        if said:
            line += f"  (against {pair.based_on}, which said: {said})"
        lines.append(line)

        if full:
            indent = " " * (number_width + 4)
            lines.append(f"{indent}source: {pair.source}")
            lines.append(f"{indent}target: {pair.target}")
            if pair.reason:
                lines.append(f"{indent}reason: {pair.reason}")
            if pair.based_on:
                lines.append(f"{indent}rests on: {pair.based_on}")
            if pair.model_confidence is not None:
                lines.append(f"{indent}the model's own number: {pair.model_confidence:.2f}")
            if pair.status != "proposed" and pair.decided_at is not None:
                decided = pair.decided_at.strftime("%Y-%m-%d %H:%M")
                lines.append(f"{indent}{pair.status} by {pair.decided_by}, {decided}")

    # What was taken out of it: matching again leaves these out.
    if full and alignment.removed:
        lines += ["", "  Removed, and left out when it is matched again:"]
        for one in alignment.removed:
            when = one.removed_at.strftime("%Y-%m-%d %H:%M")
            lines.append(
                f"    {name_in(first, one.source)} {SIGN_OF[one.relation]} "
                f"{name_in(second, one.target)}  by {one.removed_by}, {when}"
            )
    return "\n".join(lines)
