"""Make an alignment: check its pairs, keep it, and add more pairs to it later.

``keep_alignment`` is the one way an alignment comes into being, whoever
makes it: a person who writes pairs by hand, a run that finds them, an
agent. It checks every pair first and keeps the alignment only if all are
good: an alignment that silently lacked some of the pairs it was given
would be worse than a refusal.

``add_to_alignment`` puts further pairs into an alignment that is there. A
large matching is built up so, a part at a time: what was added stays,
whatever becomes of the parts after it. The pairs of one call are checked
as those of a new alignment are, all or none.

What is checked:

* the project has both ontologies, and they are two different ones;
* each pair names a thing of the first ontology and a thing of the second;
* the two things of a pair are of the same sort: a class with a class, a
  property with a property, an individual with an individual;
* no pair is given twice.

The alignment records the fingerprint each ontology has at that moment
(see ``show.py`` for what is made of it later).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from semantic_agent.alignments.model import (
    SIGN_OF,
    Alignment,
    AlignmentError,
    Pair,
    Relation,
    alignment_id,
    confidence_of,
)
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
class NewPair:
    """A pair as it is handed in, before it is checked and kept."""

    source: str  # the IRI of a thing in the first ontology
    target: str  # the IRI of a thing in the second
    relation: Relation = "same"
    found_by: str = "by hand"
    based_on: str = ""
    reason: str = ""
    model_confidence: float | None = None


def sort_of(ontology: Ontology, iri: str) -> str | None:
    """Say what sort of thing ``iri`` is in the ontology: class, property or individual.

    None if the ontology has no thing with that IRI.
    """

    if iri in ontology.classes:
        return "class"
    if iri in ontology.properties:
        return "property"
    if iri in ontology.individuals:
        return "individual"
    return None


def pair_in_short(source: str, target: str, relation: str) -> str:
    """Write a pair by the short names of its two things, such as ``Author = Author``."""

    return f"{short_name(source)} {SIGN_OF[relation]} {short_name(target)}"


def _checked(
    first: Ontology, second: Ontology, source: str, target: str, pairs: Sequence[NewPair]
) -> list[Pair]:
    """Check pairs between two ontologies, and return them as they are kept: "proposed".

    ``source`` and ``target`` are the names the project gives the two.

    Raises:
        AlignmentError: if a pair is not good. The message names the pair
            and says what is wrong with it.
    """

    kept: list[Pair] = []
    seen: set[tuple[str, str]] = set()
    for new in pairs:
        named = pair_in_short(new.source, new.target, new.relation)
        sort_of_source = sort_of(first, new.source)
        sort_of_target = sort_of(second, new.target)
        if sort_of_source is None:
            msg = f"{named}: '{source}' has nothing with the IRI {new.source}"
            log.debug("refused a pair: %s", msg)
            raise AlignmentError(msg)
        if sort_of_target is None:
            msg = f"{named}: '{target}' has nothing with the IRI {new.target}"
            log.debug("refused a pair: %s", msg)
            raise AlignmentError(msg)
        if sort_of_source != sort_of_target:
            # ("a class", but "an individual".)
            one = "an" if sort_of_source == "individual" else "a"
            other = "an" if sort_of_target == "individual" else "a"
            msg = (
                f"{named}: {short_name(new.source)} is {one} {sort_of_source} and "
                f"{short_name(new.target)} is {other} {sort_of_target}; a pair is between "
                "two things of the same sort"
            )
            log.debug("refused a pair: %s", msg)
            raise AlignmentError(msg)
        if (new.source, new.target) in seen:
            msg = f"{named}: this pair is given twice"
            log.debug("refused a pair: %s", msg)
            raise AlignmentError(msg)
        seen.add((new.source, new.target))
        kept.append(
            Pair(
                source=new.source,
                target=new.target,
                relation=new.relation,
                found_by=new.found_by,
                based_on=new.based_on,
                reason=new.reason,
                confidence=confidence_of(new.found_by),
                model_confidence=new.model_confidence,
            )
        )
    return kept


def keep_alignment(
    workspace: Workspace,
    source: str,
    target: str,
    pairs: Sequence[NewPair],
    *,
    method: str,
    created_by: str,
    note: str = "",
    source_root: str = "",
    source_block: str = "",
    source_part: str = "",
    target_root: str = "",
    target_block: str = "",
    target_part: str = "",
) -> Alignment:
    """Check the pairs between two ontologies of the project, and keep them as an alignment.

    ``source`` and ``target`` are the names of the two ontologies. Every
    pair is kept as "proposed": a person decides on each later. The roots,
    blocks and parts say which part of each ontology the pairs were looked for
    in, if not in the whole (see ``candidates.py``); they are recorded.

    Raises:
        ManifestError: if the project has no ontology of one of the names.
        AlignmentError: if the two names are the same, no pair is given, or
            a pair is not good. Then nothing is kept. The message names the
            pair and says what is wrong with it.
    """

    workspace.require_ontology(source)
    workspace.require_ontology(target)
    if source == target:
        msg = f"an alignment is between two ontologies; '{source}' was named twice"
        raise AlignmentError(msg)
    if not pairs:
        msg = "an alignment needs at least one pair"
        raise AlignmentError(msg)

    first = workspace.load_snapshot(source)
    second = workspace.load_snapshot(target)

    kept = _checked(first.ontology, second.ontology, source, target, pairs)

    alignment = Alignment(
        id="",
        source=source,
        target=target,
        source_fingerprint=first.content_hash,
        target_fingerprint=second.content_hash,
        method=method,
        created_by=created_by,
        created_at=datetime.now(UTC),
        note=note,
        source_root=source_root,
        source_block=source_block,
        source_part=source_part,
        target_root=target_root,
        target_block=target_block,
        target_part=target_part,
        pairs=tuple(kept),
    )
    # `model_copy(update=...)` makes a copy with one field replaced.
    alignment = alignment.model_copy(update={"id": alignment_id(alignment)})

    # One program writes a project's records at a time (see lock.py).
    with project_lock(workspace.space):
        AlignmentStore(workspace.alignments_dir).save(alignment)
    log.debug(
        "kept the alignment %s of '%s' and '%s': %d pair(s), made %s by %s",
        alignment.id,
        source,
        target,
        len(alignment.pairs),
        method,
        created_by,
    )
    return alignment


@dataclass(frozen=True)
class Added:
    """What became of pairs that were added to an alignment."""

    alignment: Alignment  # as it is now
    added: tuple[Pair, ...]
    # The pairs whose two things the alignment had as a pair already, with
    # whatever relation and status: they were passed over.
    there_already: tuple[NewPair, ...]
    # The things of the first ontology that are "the same" as several things
    # of the second now, because of a pair that was added.
    several_partners: tuple[str, ...]


def add_to_alignment(
    workspace: Workspace, alignment_id: str, pairs: Sequence[NewPair], *, only_of: str = ""
) -> Added:
    """Put further pairs into an alignment of the project, each "proposed".

    The pairs are checked as those of a new alignment are: if one is not
    good, none is added. A pair whose two things the alignment has already
    is no mistake, since whoever works a part at a time may come to the
    same pair twice: it is passed over, and what the alignment says of it
    stays. New pairs come at the end, so every pair keeps its number.

    ``only_of`` names who must have made the alignment: an agent adds to
    its own only. Empty for a person, who may add to any.

    Raises:
        AlignmentError: if there is no such alignment, it was made by
            somebody else than ``only_of``, one of its ontologies has
            changed since, no pair is given, or a pair is not good. Then
            nothing is added.
        ManifestError: if the project no longer has one of the ontologies.
    """

    if not pairs:
        msg = "name at least one pair to add"
        raise AlignmentError(msg)

    # The alignment is read and written in one go, with the lock held:
    # nobody else's pairs can be lost in between (see lock.py).
    with project_lock(workspace.space):
        store = AlignmentStore(workspace.alignments_dir)
        alignment = store.get(alignment_id)
        if only_of and alignment.created_by != only_of:
            log.debug(
                "nothing was added to %s: %s did not make it, and an agent adds to its own only",
                alignment.id,
                only_of,
            )
            msg = (
                f"alignment {alignment.id} was not made here: you can add pairs only to an "
                "alignment that you made in this run or chat. Keep yours with save_alignment"
            )
            raise AlignmentError(msg)

        workspace.require_ontology(alignment.source)
        workspace.require_ontology(alignment.target)
        first = workspace.load_snapshot(alignment.source)
        second = workspace.load_snapshot(alignment.target)
        # An alignment is about one state of each ontology.
        for name, now, then in (
            (alignment.source, first.content_hash, alignment.source_fingerprint),
            (alignment.target, second.content_hash, alignment.target_fingerprint),
        ):
            if now != then:
                log.debug("nothing was added to %s: '%s' has changed", alignment.id, name)
                msg = (
                    f"'{name}' has changed since alignment {alignment.id} was made; keep the "
                    "new pairs as an alignment of their own"
                )
                raise AlignmentError(msg)

        checked = _checked(
            first.ontology, second.ontology, alignment.source, alignment.target, pairs
        )
        there = {(pair.source, pair.target) for pair in alignment.pairs}
        added = tuple(pair for pair in checked if (pair.source, pair.target) not in there)
        there_already = tuple(new for new in pairs if (new.source, new.target) in there)
        if added:
            # `model_copy(update=...)` makes a copy with one field replaced.
            alignment = alignment.model_copy(update={"pairs": (*alignment.pairs, *added)})
            store.save(alignment)

    log.debug(
        "added %d pair(s) to the alignment %s, which has %d now; %d were there already",
        len(added),
        alignment.id,
        len(alignment.pairs),
        len(there_already),
    )
    return Added(
        alignment=alignment,
        added=added,
        there_already=there_already,
        several_partners=_with_several_partners(alignment, added),
    )


def _with_several_partners(alignment: Alignment, added: Sequence[Pair]) -> tuple[str, ...]:
    """Return the sources of ``added`` that are "the same" as more than one thing now.

    That can be right, and is often a slip. A rejected pair does not count.
    """

    partners: dict[str, int] = {}
    for pair in alignment.pairs:
        if pair.relation == "same" and pair.status != "rejected":
            partners[pair.source] = partners.get(pair.source, 0) + 1
    several = [
        pair.source for pair in added if pair.relation == "same" and partners[pair.source] > 1
    ]
    return tuple(dict.fromkeys(several))  # each once, in their order
