"""The names used for the memory in the endpoint.

The memory is what the endpoint keeps for the long term: the blocks a person
has verified (see ``__init__.py`` of this folder). This file holds the names:

* the names of the graphs the memory is kept in, and
* the terms that describe a record, such as ``sa:title`` and ``sa:about``.

The meaning of every term is written down in ``vocabulary.ttl``, a small
ontology that is loaded into the endpoint next to the records.
"""

from importlib import resources

from rdflib import Namespace, URIRef

# Every term starts with this. `SA.title` is the IRI urn:semantic-agent:term:title.
# (A `Namespace` builds IRIs: writing `SA.title` or `SA["title"]` appends the name.)
SA = Namespace("urn:semantic-agent:term:")

# Long-term memory is kept in graphs whose names start with this. Nothing
# unverified is ever put into them. (If working blocks are one day stored in
# an endpoint too, they get graphs of their own, under another beginning, or
# an endpoint of their own.)
MEMORY_PREFIX = "urn:semantic-agent:memory:"

# The graph that holds the records: one description per verified block.
RECORDS_GRAPH = MEMORY_PREFIX + "records"

# The graph that holds the statements of a verified version starts with this.
BLOCK_GRAPH_PREFIX = MEMORY_PREFIX + "block:"

# The graph that holds the vocabulary itself (the contents of vocabulary.ttl).
VOCABULARY_GRAPH = "urn:semantic-agent:vocabulary"

# The IRI that stands for a block (not a graph) starts with this.
BLOCK_PREFIX = "urn:semantic-agent:block:"

# The IRI that stands for a proposal starts with this.
PROPOSAL_PREFIX = "urn:semantic-agent:proposal:"

# The graphs that hold what a decided proposal takes out and puts in start with this.
PROPOSAL_GRAPH_PREFIX = MEMORY_PREFIX + "proposal:"


def block_iri(block_id: str) -> URIRef:
    """Return the IRI that stands for a block, e.g. urn:semantic-agent:block:b-0d0162bffa."""

    return URIRef(BLOCK_PREFIX + block_id)


def version_iri(block_id: str, version: str) -> URIRef:
    """Return the IRI that stands for one version of a block.

    It is written like a block reference on the command line, with an "@":
    urn:semantic-agent:block:b-0d0162bffa@dac37eb2.
    """

    return URIRef(f"{BLOCK_PREFIX}{block_id}@{version}")


def version_graph(block_id: str, version: str) -> str:
    """Return the name of the graph that holds a verified version's statements.

    Example: urn:semantic-agent:memory:block:b-0d0162bffa@dac37eb2.
    """

    return f"{BLOCK_GRAPH_PREFIX}{block_id}@{version}"


def proposal_iri(proposal_id: str) -> URIRef:
    """Return the IRI that stands for a proposal, e.g. urn:semantic-agent:proposal:p-3f9a1c0b72."""

    return URIRef(PROPOSAL_PREFIX + proposal_id)


def proposal_graph(proposal_id: str, part: str) -> str:
    """Return the name of a graph that holds one half of a decided proposal.

    ``part`` is "removed" (what the proposal takes out) or "added" (what it
    puts in). Example: urn:semantic-agent:memory:proposal:p-3f9a1c0b72:added.
    """

    return f"{PROPOSAL_GRAPH_PREFIX}{proposal_id}:{part}"


def vocabulary_text() -> str:
    """Return the contents of ``vocabulary.ttl``, which sits next to this file."""

    # `resources.files` finds a file that is shipped inside the package,
    # wherever the package happens to be installed.
    return resources.files("semantic_agent.memory").joinpath("vocabulary.ttl").read_text("utf-8")
