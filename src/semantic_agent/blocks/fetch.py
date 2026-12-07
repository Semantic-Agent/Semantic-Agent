"""Fetch a block: carry out its recipe, record the result, and keep it.

``fetch_block`` is the one operation everything else is built on. Taking a
new block, looking at an old one again, and checking whether a block is
still up to date are all the same steps:

1. Carry out the recipe on the ontology as it is now (``select.py``).
2. Turn what was picked into text, and work out its fingerprint. The text
   is read back first: if it does not say what was picked, no block is made.
3. Compare with the stored block, if there is one:

   * no stored block: this is a **new** block;
   * same fingerprint as its latest version, and as before it can be
     rewritten or cannot: the block is **unchanged**;
   * a different fingerprint: the ontology has changed, and a
     **new version** is added to the block. So it is when the fingerprint
     is the same but the block can no longer be rewritten: lines of the
     file, or the result of a query, can go on saying the same after
     their statements were taken out of the ontology.

4. Save the block (``store.py``), unless the caller only wants to compare
   it with the ontology (``save=False``).

Steps 3 and 4 are done while holding the project's lock (``lock.py``).
"""

import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from rdflib import Graph, URIRef
from rdflib.compare import to_isomorphic

from semantic_agent.blocks.model import Block, BlockError, BlockVersion, Selector, block_id
from semantic_agent.blocks.select import Selection, select
from semantic_agent.blocks.store import BlockStore
from semantic_agent.ontology.formulas import NOT_KEPT_AS_TURTLE, kept_as_turtle

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# What `fetch_block` found out about the block, compared with the store.
Outcome = Literal["new", "unchanged", "new version"]


def fetch_block(
    store: BlockStore,
    ontology_name: str,
    graph: Graph,
    ontology_fingerprint: str,
    selector: Selector,
    workspace_root: Path,
    *,
    created_by: str = "command line",
    note: str = "",
    save: bool = True,
) -> tuple[Block, Outcome]:
    """Carry out a recipe on an ontology, and record the block it gives.

    ``graph`` is the ontology as a graph of statements and
    ``ontology_fingerprint`` its fingerprint; both come from ``load_graph``.
    ``created_by`` and ``note`` are only used when the block is new.

    ``save`` is False for a caller that only wants to compare the block
    with the ontology, such as a command that looks and must not write.
    The result is the same, but nothing is written to the store.

    Returns:
        The block, with the content just fetched as its latest version, and
        whether the block is new, unchanged, or has a new version.

    Raises:
        BlockError: if the recipe cannot be carried out, what it picks cannot
            be kept as text, or the block cannot be saved.
        LockError: if another program is changing the project right now.
    """

    # Step 1 and 2: carry out the recipe and describe what it picked.
    selection = select(graph, selector, workspace_root)
    version = make_version(selection, graph, ontology_fingerprint)

    # Step 3: compare with what is stored. From the reading of the stored
    # block to its saving, this program holds the project's lock: another
    # program that changes the same block (one that verifies a version, say)
    # waits, and so cannot have its change written over by ours.
    identifier = block_id(ontology_name, selector)
    with store.lock():
        stored = store.find(identifier)

        # For the debug log: what was taken, in words.
        taken = (
            f"took {selector.describe()} from '{ontology_name}': {version.statement_count} "
            f"statement(s), version {version.version}"
        )

        # The block is unchanged if it says the same as its latest version, and
        # its statements are in the ontology, or are not, as they were then
        # (`editable`). Comparing the content alone is not enough: a "lines"
        # recipe reads the original file, which never changes.
        if (
            stored is not None
            and stored.latest.version == version.version
            and stored.latest.editable == version.editable
        ):
            log.debug("%s; the block %s holds that version already", taken, identifier)
            return stored, "unchanged"

        if stored is not None:
            # `model_copy(update=...)` makes a copy with some fields replaced;
            # the records themselves cannot be changed.
            block = stored.model_copy(update={"versions": (*stored.versions, version)})
            log.debug(
                "%s, %s; the block %s was at version %s, %s, so this is a new version of it",
                taken,
                "can be rewritten" if version.editable else "read-only",
                identifier,
                stored.latest.version,
                "can be rewritten" if stored.latest.editable else "read-only",
            )
            if save:
                store.save(block)
            return block, "new version"

        log.debug("%s; this is a new block, %s", taken, identifier)

        block = Block(
            id=identifier,
            ontology=ontology_name,
            selector=selector,
            about=_about(selector, selection),
            title=selector.title(),
            created_by=created_by,
            note=note,
            versions=(version,),
        )
        if save:
            store.save(block)
        return block, "new"


def make_version(selection: Selection, graph: Graph, ontology_fingerprint: str) -> BlockVersion:
    """Describe what was picked as a ``BlockVersion``.

    ``graph`` is only used for its prefixes, so that statements are written
    as Turtle with the same short names as the ontology. Also used by
    ``write.py`` for blocks that are written, not picked.

    Raises:
        BlockError: if the statements, written as Turtle, would say
            something else than they say.
    """

    if selection.statements is None:
        # Plain text or a table: the content is the text, and its
        # fingerprint is simply the fingerprint of that text.
        return BlockVersion(
            version=hashlib.sha256(selection.text.encode()).hexdigest()[:8],
            ontology_fingerprint=ontology_fingerprint,
            form="text" if selection.form == "text" else "table",
            content=selection.text,
            statement_count=0,
            editable=False,
            captured_at=datetime.now(UTC),
        )

    statements = selection.statements

    # The content is the statements written as Turtle. We give the small
    # graph the prefixes of the ontology, so that the Turtle uses the same
    # short names (":Margherita") as the ontology file does.
    for prefix, namespace in graph.namespaces():
        statements.bind(prefix, namespace)
    content = statements.serialize(format="turtle")

    # The content is what a person or a model reads, verifies and rewrites,
    # and the version below is worked out from the statements. The two must
    # say the same, so the text is read back and compared.
    if not kept_as_turtle(statements, content):
        msg = (
            "these statements cannot be kept as a block: written as Turtle and read "
            f"again, they say something else. {NOT_KEPT_AS_TURTLE}"
        )
        raise BlockError(msg)

    # The fingerprint must not depend on how the text happens to be laid
    # out, or on the internal names of nameless nodes, which change every
    # time a file is read. `to_isomorphic(...).graph_digest()` is rdflib's
    # fingerprint of *what the statements say*, whatever they look like.
    # (The "type: ignore" is needed because rdflib does not say what type
    # this function returns; it returns a whole number.)
    digest = to_isomorphic(statements).graph_digest()  # type: ignore[no-untyped-call]

    return BlockVersion(
        version=format(digest, "x")[:8],  # the number written in hexadecimal, shortened
        ontology_fingerprint=ontology_fingerprint,
        form="statements",
        content=content,
        statement_count=len(statements),
        editable=selection.editable,
        captured_at=datetime.now(UTC),
    )


def _about(selector: Selector, selection: Selection) -> tuple[str, ...]:
    """Work out which named things a block is about."""

    # For these two kinds the recipe itself names the thing.
    if selector.kind in ("entity", "mentions"):
        return (selector.iri,)

    # Otherwise: the named subjects of the statements that were picked.
    if selection.statements is None:
        return ()  # plain text or a table: we cannot tell
    subjects = set()
    for subject in selection.statements.subjects():
        if isinstance(subject, URIRef):  # a named thing; a nameless node is not one
            subjects.add(str(subject))
    return tuple(sorted(subjects))
