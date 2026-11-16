"""Long-term memory: what the endpoint keeps.

The workspace has two memories.

* **Short-term: blocks.** Anyone can take or write a block at any time. They
  are working material, kept as files in ``blocks/``, and nothing depends on
  them being right.
* **Long-term: the endpoint.** It holds the ontologies, and the blocks that
  a person has *verified* (``blocks/verify.py``). It can be asked with SPARQL.

Nothing unverified is put into long-term memory. Its graphs all have names
that start with ``urn:semantic-agent:memory:``, apart from the graphs of
the ontologies themselves.

The files on disk stay the truth. The endpoint is a copy that ``sync_memory``
brings up to date, and that can be rebuilt at any time.

The files in this folder:

* ``vocabulary.ttl``  the terms used to describe a record, as a small ontology
* ``vocabulary.py``   the same names for the program, and the names of the graphs
* ``records.py``      turns verified blocks into statements
* ``sync.py``         brings the endpoint up to date with the workspace
* ``query.py``        asks the memory a question; only reading queries pass

Other parts of the program import from here, for example::

    from semantic_agent.memory import ask_memory, sync_memory

    report = sync_memory(workspace, driver)
    print(ask_memory(driver, "SELECT ?title WHERE { ?block sa:title ?title }"))
"""

from semantic_agent.memory.query import MemoryQueryError, ask_memory
from semantic_agent.memory.records import as_n_quads, describe_block, statements_of_version
from semantic_agent.memory.sync import SyncReport, sync_memory, sync_running_endpoints
from semantic_agent.memory.vocabulary import (
    BLOCK_GRAPH_PREFIX,
    MEMORY_PREFIX,
    RECORDS_GRAPH,
    SA,
    VOCABULARY_GRAPH,
    block_iri,
    version_graph,
    version_iri,
    vocabulary_text,
)

# The names other parts of the program are meant to import from this package.
__all__ = [
    "BLOCK_GRAPH_PREFIX",
    "MEMORY_PREFIX",
    "RECORDS_GRAPH",
    "SA",
    "VOCABULARY_GRAPH",
    "MemoryQueryError",
    "SyncReport",
    "as_n_quads",
    "ask_memory",
    "block_iri",
    "describe_block",
    "statements_of_version",
    "sync_memory",
    "sync_running_endpoints",
    "version_graph",
    "version_iri",
    "vocabulary_text",
]
