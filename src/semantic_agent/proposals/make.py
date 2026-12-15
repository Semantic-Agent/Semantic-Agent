"""Make a proposal.

There are three ways to change an ontology, and one function for each:

* ``propose_add``      put new statements in;
* ``propose_remove``   take the statements of a block out;
* ``propose_replace``  replace a block by a rewritten version of itself.
  This is how a language model edits an ontology: it is shown a block as
  Turtle, and hands back the Turtle it would like to see instead.

Each function works out exactly what would be taken out and put in, tries
the change on a copy of the ontology in memory, and, if that works, saves
the proposal. Nothing is changed yet; see ``decide.py`` for accepting.

All three raise ``ProposalError`` when the proposal makes no sense,
``BlockError`` when a block cannot be found, and ``OntologyError`` when the
ontology or the Turtle text cannot be read, and ``ManifestError`` when the
workspace has no ontology of the given name.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from rdflib import BNode, Graph, URIRef

from semantic_agent.blocks import Block, BlockError, BlockStore, Selector, fetch_block, mentions_of
from semantic_agent.debug import DETAIL
from semantic_agent.ontology import (
    Removal,
    apply_removals,
    read_turtle,
    removals_for,
    try_change,
)
from semantic_agent.ontology.formulas import (
    NOT_KEPT_AS_TURTLE,
    Triple,
    as_graph,
    difference,
    has_unit,
    kept_as_turtle,
    units_of,
)
from semantic_agent.proposals.model import Proposal, ProposalError, proposal_id
from semantic_agent.proposals.store import ProposalStore

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The three ways to make a proposal
# ---------------------------------------------------------------------------


def propose_add(
    workspace: Workspace,
    ontology_name: str,
    turtle: str,
    *,
    created_by: str = "command line",
    note: str = "",
    graph: Graph | None = None,
) -> Proposal:
    """Propose to put the statements in ``turtle`` into an ontology.

    Statements that the ontology already makes are left out of the proposal.

    ``graph`` is for a caller that makes many proposals in a row: the
    ontology's statements as they are now (``workspace.load_graph``), read
    once and handed to every call, so that the files are not read again
    each time. It is not changed. Without it the files are read here.
    """

    if graph is None:
        graph, _fingerprint = workspace.load_graph(ontology_name)
    new = read_turtle(turtle, graph)

    # Keep only what the ontology does not say yet.
    additions = Graph()
    for unit in _units(new):
        if not has_unit(graph, unit):
            for triple in unit:
                additions.add(triple)

    if len(new) == 0:
        msg = "the Turtle text holds no statements, so there is nothing to add"
        raise ProposalError(msg)
    if len(additions) == 0:
        msg = f"nothing to add: ontology '{ontology_name}' already says all of this"
        raise ProposalError(msg)

    try_change(graph, [], additions)
    return _save(workspace, ontology_name, graph, "add", [], [], additions, created_by, note)


def propose_remove(
    workspace: Workspace,
    block_ref: str,
    *,
    cascade: bool = False,
    created_by: str = "command line",
    note: str = "",
) -> Proposal:
    """Propose to take the statements of a block out of its ontology.

    ``block_ref`` is the id of a block, or "id@version".

    For a block that holds everything about one thing (an "entity" block),
    removing it deletes the thing. That is refused while other statements
    still refer to the thing, unless ``cascade`` is true: then those
    statements are removed as well. A group such as "A, B and C are all
    disjoint" is not removed for mentioning the thing; the thing is taken
    out of it and the rest of the group stays.
    """

    block, graph, fingerprint = _open_block(workspace, block_ref)
    is_entity_block = block.selector.kind == "entity"
    if cascade and not is_entity_block:
        # (Said twice: a person typed the option --cascade, a model set the
        # argument "cascade". See errors.py.)
        msg = "only applies to a block that holds everything about one thing"
        raise ProposalError(f"--cascade {msg}", for_a_model=f"cascade {msg}")

    # The block's content is its statements, written as Turtle.
    statements = read_turtle(block.latest.content, graph)
    removals = removals_for(statements)
    based_on = [f"{block.id}@{block.latest.version}"]

    if is_entity_block:
        thing = block.selector.iri
        mentions = mentions_of(graph, thing)

        if len(mentions) > 0 and not cascade:
            # What is wrong is said once. What to do about it is said twice:
            # a command and an option for a person, a tool and an argument
            # for a model (see errors.py).
            msg = f"{len(mentions)} statements elsewhere still refer to <{thing}>. "
            raise ProposalError(
                msg + f"See them with 'block get {block.ontology} --mentions {thing}', "
                "or pass --cascade to remove them as well",
                for_a_model=msg + "See them with get_block_mentions, "
                "or set cascade to true to remove them as well",
            )

        if len(mentions) > 0:
            # Record what refers to the thing as a block of its own, so that
            # the proposal can name exactly what it was based on.
            mentions_block, _outcome = fetch_block(
                BlockStore(workspace.blocks_dir),
                block.ontology,
                graph,
                fingerprint,
                Selector(kind="mentions", iri=thing),
                workspace.root,
                created_by=created_by,
                note=f"taken to remove {block.id} with everything that refers to it",
            )
            based_on.append(f"{mentions_block.id}@{mentions_block.latest.version}")
            removals += _removals_for_mentions(mentions, URIRef(thing))

    changed = try_change(graph, removals, Graph())

    if is_entity_block:
        # After deleting a thing, no statement may be left about it or
        # referring to it.
        require_nothing_left_of(block.selector.iri, changed)

    return _save(
        workspace, block.ontology, graph, "remove", based_on, removals, Graph(), created_by, note
    )


def propose_replace(
    workspace: Workspace,
    block_ref: str,
    turtle: str,
    *,
    created_by: str = "command line",
    note: str = "",
) -> Proposal:
    """Propose to replace a block by the rewritten version in ``turtle``.

    ``block_ref`` is the id of a block, or "id@version" to say which version
    the rewrite was made from. The rewrite is compared with the block, and
    only the difference becomes the proposal: what the rewrite no longer
    says is taken out, and what it says newly is put in.

    A rewrite may only make statements about the things the block already
    describes, so a rewrite of one class cannot quietly change another.
    """

    block, graph, _fingerprint = _open_block(workspace, block_ref)

    old = read_turtle(block.latest.content, graph)  # what the proposer was shown
    new = read_turtle(turtle, graph)  # what the proposer handed back
    _units(new)  # checks that `new` can be split into units
    if len(new) == 0:
        msg = (
            "the rewritten text holds no statements; "
            "to take the block out, make a proposal to remove it"
        )
        raise ProposalError(msg)

    taken_out, put_in = difference(old, new)
    if len(taken_out) == 0 and len(put_in) == 0:
        msg = f"the rewritten text says the same as block {block.id}; there is nothing to change"
        raise ProposalError(msg)

    # The rule: new statements must be about things the block describes.
    described = set()  # the named things the block makes statements about
    has_free_formula = False  # does the block hold a formula that hangs from nothing?
    for unit in units_of(old):
        subject = unit[0][0]
        if isinstance(subject, BNode):
            has_free_formula = True
        else:
            described.add(subject)

    strangers = set()  # things the rewrite talks about that the block does not
    for unit in units_of(put_in):
        subject = unit[0][0]
        if isinstance(subject, BNode):
            if not has_free_formula:
                msg = (
                    "the rewritten text adds a formula that does not belong to "
                    f"any of the things block {block.id} describes"
                )
                raise ProposalError(msg)
        elif subject not in described:
            strangers.add(str(subject))
    if strangers:
        msg = (
            f"the rewritten text makes statements about things block {block.id} "
            "does not describe: " + ", ".join(f"<{iri}>" for iri in sorted(strangers)) + ". "
            "A rewrite may only change the things its block describes; "
            "new things go into a proposal to add"
        )
        raise ProposalError(msg)

    removals = removals_for(taken_out)
    try_change(graph, removals, put_in)

    based_on = [f"{block.id}@{block.latest.version}"]
    return _save(
        workspace, block.ontology, graph, "replace", based_on, removals, put_in, created_by, note
    )


# ---------------------------------------------------------------------------
# Helpers shared with decide.py
# ---------------------------------------------------------------------------


def fresh_block(
    workspace: Workspace, graph: Graph, fingerprint: str, block_ref: str, *, save: bool = True
) -> Block:
    """Fetch a block again and make sure it still has the version in ``block_ref``.

    ``block_ref`` is written "id@version". ``graph`` and ``fingerprint``
    are the block's ontology as it is now.

    This is the rule a text editor follows when it refuses to save over a
    file that has changed on disk: a change that was worked out from one
    version of a block may not be applied to another.

    If the block has changed, what it says now is kept as a new version of
    it. ``save`` is False for a caller that only looks, such as ``proposal
    show``: the comparison is the same, and the block's file is left alone.

    Raises:
        ProposalError: if the ontology no longer says what that version says.
        BlockError: if there is no such block.
    """

    block_id, _, version = block_ref.partition("@")
    store = BlockStore(workspace.blocks_dir)
    stored = store.get(block_id)

    try:
        # If the content has changed, this adds the new content to the block
        # as a new version (and keeps it, unless `save` is False).
        block, _outcome = fetch_block(
            store, stored.ontology, graph, fingerprint, stored.selector, workspace.root, save=save
        )
    except BlockError as error:
        msg = f"block {block_id} can no longer be taken from the ontology: {error}"
        raise ProposalError(msg) from error

    if block.latest.version != version:
        log.debug(
            "the block %s is at version %s now, no longer at %s: the ontology has changed",
            block_id,
            block.latest.version,
            version,
        )
        # What is wrong is said once; how to take the block again is a
        # command for a person and a tool for a model (see errors.py).
        msg = (
            f"block {block_id} is not at version {version} any more: the ontology "
            "has changed since. Take it again with "
        )
        rest = " and make the proposal from what it says now"
        raise ProposalError(
            msg + f"'block refresh {block_id}'" + rest,
            for_a_model=msg + "refresh_block" + rest,
        )
    log.log(DETAIL, "the block %s still says what its version %s says", block_id, version)
    return block


def require_nothing_left_of(thing: str, changed: Graph) -> None:
    """Make sure that no statement is left about a deleted thing, or referring to it.

    ``thing`` is the IRI of the thing a removal deletes, and ``changed`` the
    ontology with that removal carried out on it (what ``try_change``
    returns).

    The rule is checked when the removal is proposed, and again when it is
    accepted: a statement that refers to the thing may have been accepted
    in between.

    Raises:
        ProposalError: if statements are left; the message shows them.
    """

    thing_node = URIRef(thing)
    left_over = [
        *changed.triples((thing_node, None, None)),
        *changed.triples((None, None, thing_node)),
        *changed.triples((None, thing_node, None)),
    ]
    if not left_over:
        return

    # Write each statement the way Turtle does, with the short names of the
    # ontology (":Sketch rdfs:subClassOf :Draft"), in a fixed order. The
    # first three are enough to show what is in the way.
    in_words = sorted(
        " ".join(term.n3(changed.namespace_manager) for term in statement)
        for statement in left_over
    )
    shown = "; ".join(in_words[:3])
    if len(in_words) > 3:
        shown += f"; and {len(in_words) - 3} more"
    msg = (
        f"<{thing_node}> cannot be removed cleanly: {len(left_over)} "
        f"statements about it would be left behind ({shown})"
    )
    raise ProposalError(msg)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _open_block(workspace: Workspace, block_ref: str) -> tuple[Block, Graph, str]:
    """Get a block ready for changing: its record, and its ontology as it is now.

    ``block_ref`` is an id, or "id@version". Without a version, the latest
    stored version is meant.

    Raises:
        ProposalError: if the block is out of date or may not be rewritten.
        BlockError: if there is no such block or version.
    """

    block_id, _, version = block_ref.partition("@")
    stored = BlockStore(workspace.blocks_dir).get(block_id)
    if version:
        stored.version(version)  # raises BlockError if the block has no such version
    else:
        version = stored.latest.version

    graph, fingerprint = workspace.load_graph(stored.ontology)
    block = fresh_block(workspace, graph, fingerprint, f"{block_id}@{version}")

    if not block.latest.editable:
        msg = (
            f"block {block_id} is read-only. Only a block of statements that "
            "are all in the ontology can be removed or replaced"
        )
        raise ProposalError(msg)
    return block, graph, fingerprint


def _units(statements: Graph) -> list[list[Triple]]:
    """Split statements into units, and make sure no statement is left over.

    Every statement normally belongs to a unit. The exception is a ring of
    nameless nodes that only point at each other; nothing sensible can be
    done with those, so we refuse them.
    """

    units = units_of(statements)
    covered = {triple for unit in units for triple in unit}
    if len(covered) != len(statements):
        msg = "the Turtle text holds nameless nodes that only point at each other"
        raise ProposalError(msg)
    return units


def _removals_for_mentions(mentions: Graph, thing: URIRef) -> list[Removal]:
    """Work out the removed-list entries for the statements that refer to ``thing``.

    Most of them are simply removed. The exception is a free-standing group
    that lists the thing as a member, such as "A, B and C are all disjoint":
    there the thing is taken out and the group stays (a "member" entry).
    """

    to_remove = Graph()
    trim_groups = False
    for unit in units_of(mentions):
        if _is_group_to_trim(unit, thing):
            trim_groups = True
        else:
            for triple in unit:
                to_remove.add(triple)

    removals = removals_for(to_remove)
    if trim_groups:
        # This entry must come last. Entries are applied in order, and a
        # group that is to be removed whole must still look the same when
        # its own entry is applied.
        removals.append(Removal(kind="member", member=str(thing)))
    return removals


def _is_group_to_trim(unit: list[Triple], thing: URIRef) -> bool:
    """Return True if ``unit`` is a group that only needs ``thing`` taken out.

    That is the case if the unit hangs from nothing, lists the thing as a
    member, and does not mention it anywhere else.
    """

    if not isinstance(unit[0][0], BNode):
        return False  # it hangs from a named thing, so it is not a free-standing group

    # Try it on a copy: take the thing out and see whether any mention is left.
    group = as_graph(unit)
    unmatched = apply_removals(group, [Removal(kind="member", member=str(thing))])
    if unmatched:
        return False  # the thing is not a member of this group
    return (None, None, thing) not in group and (None, thing, None) not in group


def _save(
    workspace: Workspace,
    ontology_name: str,
    graph: Graph,
    kind: Literal["add", "remove", "replace"],
    based_on: list[str],
    removals: list[Removal],
    additions: Graph,
    created_by: str,
    note: str,
) -> Proposal:
    """Build the proposal record, give it an id, and keep it.

    Raises:
        ProposalError: if the additions, written as Turtle, would say
            something else than they say.
    """

    # Write the additions as Turtle, with the short names of the ontology.
    additions_text = ""
    if len(additions) > 0:
        for prefix, namespace in graph.namespaces():
            additions.bind(prefix, namespace)
        additions_text = additions.serialize(format="turtle")

        # The text is what is reviewed and, once accepted, what goes into
        # the ontology. It must say what was asked for.
        if not kept_as_turtle(additions, additions_text):
            msg = (
                "the statements to add cannot be stored as they are: written as Turtle "
                f"and read again, they say something else. {NOT_KEPT_AS_TURTLE}. Change "
                "the text so that it holds none of these, and propose again"
            )
            raise ProposalError(msg)

    draft = Proposal(
        id="",  # filled in just below
        ontology=ontology_name,
        kind=kind,
        based_on=tuple(based_on),
        removals=tuple(removals),
        additions=additions_text,
        created_by=created_by,
        note=note,
        created_at=datetime.now(UTC),
    )
    # `model_copy(update=...)` makes a copy with some fields replaced; the
    # record itself cannot be changed.
    proposal = draft.model_copy(update={"id": proposal_id(draft)})

    log.debug(
        "made the proposal %s: '%s' on the ontology '%s'; takes out %d thing(s), puts in "
        "%d statement(s); made from %s",
        proposal.id,
        kind,
        ontology_name,
        len(removals),
        len(additions),
        ", ".join(based_on) or "no block",
    )
    ProposalStore(workspace.proposals_dir).save(proposal)
    return proposal
