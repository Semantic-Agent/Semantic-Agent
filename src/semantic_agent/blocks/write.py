"""Write a block: record something that was learned.

Most blocks are *taken*: they repeat a piece of an ontology. A *written*
block holds what the ontology does not say: a lesson from working with it,
a fact about the field, a preference of the user. For example::

    about:    http://...pizza.owl#Margherita
    text:     The "only" restriction must be updated whenever a topping
              is changed, or the class contradicts itself.
    based on: b-0d0162bffa@dac37eb2

A written block is working material like any other block: anyone, a person
or an agent, may write one, and nothing depends on it being right. It
reaches long-term memory only when a person verifies it (``verify.py``).

Its content is either plain text (a lesson in words) or statements, given
as Turtle (facts). It can be about named things of an ontology, which is
how it is found again: whoever looks at Margherita is told that there are
written blocks about it.

* ``write_block``   writes a new block
* ``revise_block``  gives a written block a new version; the old one stays
"""

from __future__ import annotations

import logging
import secrets
from typing import TYPE_CHECKING

from rdflib import Graph

from semantic_agent.blocks.fetch import make_version
from semantic_agent.blocks.model import (
    Block,
    BlockError,
    BlockVersion,
    Selector,
    block_id,
    one_line,
)
from semantic_agent.blocks.select import Selection
from semantic_agent.ontology import OntologyError, read_turtle
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.blocks.store import BlockStore

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def write_block(
    store: BlockStore,
    *,
    about: Sequence[str] = (),
    text: str = "",
    statements: str = "",
    ontology: str = "",
    graph: Graph | None = None,
    title: str = "",
    based_on: Sequence[str] = (),
    created_by: str = "command line",
    note: str = "",
) -> Block:
    """Write a new block and keep it.

    Give either ``text`` (a lesson in plain words) or ``statements`` (facts,
    as Turtle), not both.

    ``about`` holds the IRIs of the things the block is about. ``ontology``
    names the ontology they belong to and ``graph`` is that ontology; both
    may be left out for a block about the workspace as a whole. With
    ``graph``, the Turtle may use the ontology's prefixes without declaring
    them. ``based_on`` names the blocks the new one rests on, each "id" or
    "id@version".

    Raises:
        BlockError: if both or neither of text and statements are given, the
            Turtle cannot be read or would not be kept as it is, or a block
            named in ``based_on`` does not exist.
        LockError: if another program is changing the project right now.
    """

    version = _version_from(text, statements, graph)

    # One program changes the blocks of a project at a time (see lock.py):
    # the blocks named as evidence are read, and the new block is saved,
    # while this one holds the lock.
    with store.lock():
        # Every block that is named as evidence must exist. A reference without
        # a version means the latest version of that block.
        evidence = []
        for reference in based_on:
            other_id, _, other_version = reference.partition("@")
            other = store.get(other_id)
            if other_version:
                other.version(other_version)  # raises BlockError if there is no such version
            else:
                other_version = other.latest.version
            evidence.append(f"{other_id}@{other_version}")

        if not title:
            title = _title_for(version, about)

        # `secrets.token_hex(5)` gives ten random characters. They make this
        # block's recipe, and so its id, different from every other written block.
        selector = Selector(kind="written", key=secrets.token_hex(5))
        block = Block(
            id=block_id(ontology, selector),
            ontology=ontology,
            selector=selector,
            about=tuple(about),
            title=title,
            created_by=created_by,
            note=note,
            based_on=tuple(evidence),
            versions=(version,),
        )
        log.debug(
            "writing down a new block %s: %s, about %d thing(s), resting on %d block(s)",
            block.id,
            version.form,
            len(block.about),
            len(evidence),
        )
        store.save(block)
        return block


def revise_block(
    store: BlockStore,
    block_ref: str,
    *,
    text: str = "",
    statements: str = "",
    graph: Graph | None = None,
) -> Block:
    """Give a written block a new version. The earlier versions stay.

    Give either ``text`` or ``statements``, as for ``write_block``.

    Raises:
        BlockError: if there is no such block, it is not a written block,
            the new content says the same as the latest version, or its
            Turtle cannot be read or would not be kept as it is.
        LockError: if another program is changing the project right now.
    """

    # From the reading of the block to its saving, this program holds the
    # project's lock (see lock.py). Another program that changes the same
    # block, one that verifies a version of it, say, waits until the new
    # version is saved; otherwise our older view of the block would be
    # written over its change.
    with store.lock():
        block = store.get(block_ref.partition("@")[0])
        if block.selector.kind != "written":
            msg = (
                f"block {block.id} was taken from an ontology, so it cannot be revised; "
                "it changes when the ontology changes"
            )
            raise BlockError(msg)

        version = _version_from(text, statements, graph)
        if version.version == block.latest.version:
            msg = f"the new content says the same as block {block.id} already does"
            raise BlockError(msg)

        # `model_copy(update=...)` makes a copy with some fields replaced; the
        # records themselves cannot be changed.
        revised = block.model_copy(update={"versions": (*block.versions, version)})
        log.debug(
            "giving the written block %s a new version: %s, after %s",
            block.id,
            version.version,
            block.latest.version,
        )
        store.save(revised)
        return revised


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _version_from(text: str, statements: str, graph: Graph | None) -> BlockVersion:
    """Turn what was written into a block version."""

    text = text.strip()
    statements = statements.strip()
    if bool(text) == bool(statements):
        msg = "give either text or statements for a written block, and not both"
        raise BlockError(msg)

    # The ontology is only needed for its prefixes.
    prefixes = graph if graph is not None else Graph()

    if text:
        selection = Selection(form="text", text=text)
    else:
        try:
            written = read_turtle(statements, prefixes)
        except OntologyError as error:
            raise BlockError(str(error)) from error
        if len(written) == 0:
            msg = "the Turtle text holds no statements"
            raise BlockError(msg)
        # `editable` stays False: a written block is not part of an ontology,
        # so there is nothing to put back.
        selection = Selection(form="statements", statements=written, editable=False)

    # A written block was not taken from any state of an ontology, so the
    # ontology fingerprint is left empty.
    return make_version(selection, prefixes, "")


def _title_for(version: BlockVersion, about: Sequence[str]) -> str:
    """Make up a short title when the writer gave none."""

    if version.form == "text":
        return one_line(version.content)
    if about:
        return "Statements about " + ", ".join(short_name(iri) for iri in about)
    return f"{version.statement_count} written statements"


def written_about(store: BlockStore, iri: str) -> list[Block]:
    """Return the written blocks that are about the thing with this IRI."""

    return [
        block for block in store.all() if block.selector.kind == "written" and iri in block.about
    ]
