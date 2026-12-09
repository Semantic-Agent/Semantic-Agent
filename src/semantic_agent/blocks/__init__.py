"""Blocks: recorded pieces of an ontology that people and models read and cite.

A block is a set of statements from one ontology, together with a record of
how to get them again. The idea and the reasons behind it are in
``semantic-agent-blocks-design.md``.

The files in this folder:

* ``model.py``   the records: Selector (the recipe), BlockVersion, Block
* ``select.py``  carries out a recipe on an ontology
* ``store.py``   keeps blocks on disk, one JSON file each
* ``fetch.py``   the one operation: carry out a recipe, record and keep the result
* ``show.py``    writes a block as text for a person or a model to read
* ``verify.py``  marks a version as verified, which moves it into long-term memory
* ``write.py``   writes a block that holds something learned, not taken from an ontology

Other parts of the program import from here, for example::

    from semantic_agent.blocks import BlockStore, Selector, fetch_block

    store = BlockStore(workspace.blocks_dir)
    recipe = Selector(kind="entity", iri="http://example.org/pizza#Margherita")
    block, outcome = fetch_block(store, "pizza", graph, fingerprint, recipe, workspace.root)
    print(block.id, outcome)
    print(block.latest.content)
"""

from semantic_agent.blocks.fetch import Outcome, fetch_block
from semantic_agent.blocks.model import Block, BlockError, BlockVersion, Selector, block_id
from semantic_agent.blocks.select import file_fingerprint, mentions_of, uses_service
from semantic_agent.blocks.show import block_as_text, form_in_words, lines_selector
from semantic_agent.blocks.store import BlockStore
from semantic_agent.blocks.verify import (
    unverify_block,
    verify_block,
    version_to_unverify,
    version_to_verify,
)
from semantic_agent.blocks.write import revise_block, write_block, written_about

# The names other parts of the program are meant to import from this package.
__all__ = [
    "Block",
    "BlockError",
    "BlockStore",
    "BlockVersion",
    "Outcome",
    "Selector",
    "block_as_text",
    "block_id",
    "fetch_block",
    "file_fingerprint",
    "form_in_words",
    "lines_selector",
    "mentions_of",
    "revise_block",
    "unverify_block",
    "uses_service",
    "verify_block",
    "version_to_unverify",
    "version_to_verify",
    "write_block",
    "written_about",
]
