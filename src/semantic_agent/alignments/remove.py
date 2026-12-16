"""Take pairs out of an alignment, or delete a whole one.

Removing is for a slip: a pair that should not have been written down. It
is allowed only for a pair that is still "proposed". What somebody has
decided about (accepted or rejected) is a record and stays.

The alignment remembers which pairs were removed (``Alignment.removed``). A
run that matches the same part again would find them again, and leaves them
out (``grouped.py``). Adding one by name still works, and takes it off the
list.

``remove_from_alignment`` takes pairs out. A pair is named by the number
that ``alignment show`` gives it, or by its two things, as
``Paper=Contribution``. All are found first, by the numbers as they are
before anything is taken out, and all are removed or none. The pairs that
came after a removed one move up.

The names are looked for among the pairs of the alignment, not in the
whole ontologies. So a pair can be removed when its ontology has changed
since, or is no longer in the project: then by its number, or by the names
at the end of its IRIs.

``delete_alignment`` deletes the file of an alignment. An alignment has at
least one pair, so this is the way to be rid of the last one. It asks
nothing itself: the command that calls it does (``cli_alignment.py``), and
no tool calls it, since deleting is a person's alone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from semantic_agent.alignments.make import pair_in_short
from semantic_agent.alignments.model import Alignment, AlignmentError, Pair, RemovedPair
from semantic_agent.alignments.show import as_it_is_now
from semantic_agent.alignments.store import AlignmentStore
from semantic_agent.lock import project_lock
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.ontology import Ontology
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Removed:
    """What became of an alignment that pairs were taken out of."""

    alignment: Alignment  # as it is now
    # What was taken out: each pair with the number it had, in that order.
    removed: tuple[tuple[int, Pair], ...]
    moved_up: bool  # whether a pair that is left has another number now


def remove_from_alignment(
    workspace: Workspace,
    alignment_id: str,
    named: Sequence[int | str],
    *,
    removed_by: str,
    only_of: str = "",
) -> Removed:
    """Take the pairs that are named out of an alignment of the project.

    Each of ``named`` is a pair's number, such as ``2`` or ``"2"``, or its
    two things, such as ``"Paper=Contribution"``. A pair that is named
    twice is removed once. ``removed_by`` is who removes them, for the record.

    ``only_of`` names who must have made the alignment: an agent removes
    from its own only. Empty for a person, who may remove from any.

    Raises:
        AlignmentError: if there is no such alignment, it was made by
            somebody else than ``only_of``, no pair is named, a pair is not
            there or no longer "proposed", or no pair would be left. Then
            nothing is removed.
    """

    if not named:
        msg = "name at least one pair to remove"
        raise AlignmentError(msg)

    # The alignment is read and written in one go, with the lock held:
    # nobody else's pairs can be lost in between (see lock.py).
    with project_lock(workspace.space):
        store = AlignmentStore(workspace.alignments_dir)
        alignment = store.get(alignment_id)
        if only_of and alignment.created_by != only_of:
            log.debug(
                "nothing was removed from %s: %s did not make it, and an agent removes from "
                "its own only",
                alignment.id,
                only_of,
            )
            msg = (
                f"alignment {alignment.id} was not made here: you can remove pairs only from "
                "an alignment that you made in this run or chat"
            )
            raise AlignmentError(msg)

        # The two ontologies are read for the labels of the things. One
        # that is not there any more is None.
        first, _ = as_it_is_now(workspace, alignment.source)
        second, _ = as_it_is_now(workspace, alignment.target)
        # (A set holds each number once, however often a pair is named.)
        numbers = {_number_of(alignment, one, first, second) for one in named}

        for number in sorted(numbers):
            pair = alignment.pairs[number - 1]
            if pair.status != "proposed":
                log.debug(
                    "nothing was removed from %s: pair %d is %s, and only a proposed one is "
                    "removed",
                    alignment.id,
                    number,
                    pair.status,
                )
                msg = (
                    f"pair {number}, {_in_short(pair)}, is {pair.status}; only a pair that is "
                    "still proposed can be removed. Nothing was removed"
                )
                raise AlignmentError(msg)

        if len(numbers) == len(alignment.pairs):
            log.debug(
                "nothing was removed from %s: no pair would be left, and an alignment has at "
                "least one",
                alignment.id,
            )
            msg = (
                f"an alignment has at least one pair, and alignment {alignment.id} would have "
                "none left. Nothing was removed. A person can delete the whole alignment: "
                f"semantic-agent alignment delete {alignment.id}"
            )
            raise AlignmentError(msg)

        # `enumerate` counts the pairs as `alignment show` does, from 1.
        numbered = list(enumerate(alignment.pairs, start=1))
        removed = tuple((number, pair) for number, pair in numbered if number in numbers)
        left = tuple(pair for number, pair in numbered if number not in numbers)
        # `model_copy(update=...)` makes a copy with one field replaced.
        now = datetime.now(UTC)
        remembered = tuple(
            RemovedPair(
                source=pair.source,
                target=pair.target,
                relation=pair.relation,
                removed_by=removed_by,
                removed_at=now,
            )
            for _number, pair in removed
        )
        alignment = alignment.model_copy(
            update={"pairs": left, "removed": (*alignment.removed, *remembered)}
        )
        store.save(alignment)

    log.debug(
        "removed %d pair(s) from the alignment %s, which has %d now",
        len(removed),
        alignment.id,
        len(alignment.pairs),
    )
    # A pair has moved up if one that is left stood after the first removed one.
    # That is so unless the removed ones were the last of the list.
    first_removed = removed[0][0]
    return Removed(
        alignment=alignment, removed=removed, moved_up=len(alignment.pairs) >= first_removed
    )


def _number_of(
    alignment: Alignment, named: int | str, first: Ontology | None, second: Ontology | None
) -> int:
    """Return the number of the pair that ``named`` stands for.

    Raises:
        AlignmentError: if the alignment has no such pair, or several.
    """

    text = str(named).strip()
    count = len(alignment.pairs)
    # `isdecimal` is true for a text of digits alone, such as "12".
    if text.isdecimal():
        number = int(text)
        if 1 <= number <= count:
            return number
        log.debug("nothing was removed from %s: it has no pair number %d", alignment.id, number)
        has = "only pair 1" if count == 1 else f"the pairs 1 to {count}"
        msg = f"alignment {alignment.id} has no pair {number}; it has {has}. Nothing was removed"
        raise AlignmentError(msg)

    # `partition` splits at the first "=": what stands before it, and after.
    source, equals, target = (part.strip() for part in text.partition("="))
    if not equals or not source or not target:
        log.debug("nothing was removed from %s: a pair was not named as one", alignment.id)
        msg = (
            f"'{text}' names no pair; give its number in the alignment, or its two things as "
            "SOURCE=TARGET. Nothing was removed"
        )
        raise AlignmentError(msg)

    found = [
        number
        for number, pair in enumerate(alignment.pairs, start=1)
        if _is_called(pair.source, source, first) and _is_called(pair.target, target, second)
    ]
    if not found:
        log.debug("nothing was removed from %s: it has no pair of the names given", alignment.id)
        msg = f"alignment {alignment.id} has no pair {source} = {target}. Nothing was removed"
        raise AlignmentError(msg)
    if len(found) > 1:
        log.debug("nothing was removed from %s: the names given fit several pairs", alignment.id)
        numbers = ", ".join(str(number) for number in found)
        msg = (
            f"{source} = {target} fits several pairs of alignment {alignment.id}: {numbers}. "
            "Name the one you mean by its number. Nothing was removed"
        )
        raise AlignmentError(msg)
    return found[0]


def _is_called(iri: str, name: str, ontology: Ontology | None) -> bool:
    """Say whether ``name`` names this thing: its IRI, the end of its IRI, or a label.

    Upper and lower case do not matter for a name, as everywhere a thing is
    named. Without the ontology there are no labels to look at.
    """

    if name == iri or name.lower() == short_name(iri).lower():
        return True
    if ontology is None:
        return False
    record = (
        ontology.classes.get(iri) or ontology.properties.get(iri) or ontology.individuals.get(iri)
    )
    return record is not None and name.lower() in [label.text.lower() for label in record.labels]


def _in_short(pair: Pair) -> str:
    return pair_in_short(pair.source, pair.target, pair.relation)


def delete_alignment(workspace: Workspace, alignment_id: str) -> Alignment:
    """Delete a whole alignment, and return what it was.

    Nothing else of the project is touched: the two ontologies stay as they
    are, and so do the judgments that pairs rested on.

    Raises:
        AlignmentError: if there is no such alignment, or its file cannot be
            read or deleted.
    """

    with project_lock(workspace.space):
        store = AlignmentStore(workspace.alignments_dir)
        alignment = store.get(alignment_id)
        store.delete(alignment.id)
    log.debug(
        "deleted the alignment %s of '%s' and '%s', with %d pair(s)",
        alignment.id,
        alignment.source,
        alignment.target,
        len(alignment.pairs),
    )
    return alignment
