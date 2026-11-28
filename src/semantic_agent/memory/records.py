"""Turn verified blocks and decided proposals into statements for the endpoint.

A block on disk is a JSON file. A verified version of it is kept in the
endpoint, written as RDF in two places:

* its **description** (id, title, what it is about, who verified it, when)
  goes into the records graph, as statements about the block and the version;
* its **statements** go into a graph of their own.

Example, for the block "About Margherita" in the ontology "pizza"::

    in the graph <urn:semantic-agent:memory:records>

        <urn:semantic-agent:block:b-0d0162bffa>
            a sa:Block ;
            sa:id "b-0d0162bffa" ;
            sa:title "About Margherita" ;
            sa:about <http://...pizza.owl#Margherita> ;
            sa:hasVersion <urn:semantic-agent:block:b-0d0162bffa@dac37eb2> .

        <urn:semantic-agent:block:b-0d0162bffa@dac37eb2>
            a sa:BlockVersion ;
            sa:version "dac37eb2" ;
            sa:verifiedBy "ann" ;
            sa:verifiedAt "2026-11-16T10:22:05+00:00"^^xsd:dateTime ;
            sa:statementsIn <urn:semantic-agent:memory:block:b-0d0162bffa@dac37eb2> .

    in the graph <urn:semantic-agent:memory:block:b-0d0162bffa@dac37eb2>

        the 25 statements the block held at that moment

A block is a set of statements with a record about them, and a named graph
is exactly that, which is why blocks fit an endpoint so well.

A proposal that a person has accepted or rejected is kept in the same way:
its description in the records graph, and what it takes out and puts in as
two graphs of their own. So the memory can answer "what changed, when, and
why?" long after the conversation that led to it.
"""

from rdflib import RDF, Graph, Literal, URIRef

from semantic_agent.blocks import Block, BlockVersion
from semantic_agent.memory.vocabulary import (
    SA,
    block_iri,
    proposal_graph,
    proposal_iri,
    version_graph,
    version_iri,
)
from semantic_agent.ontology import statements_of
from semantic_agent.proposals import Proposal
from semantic_agent.workspace import ontology_graph


def describe_block(block: Block) -> Graph:
    """Return the statements that describe a block and its verified versions.

    These go into the records graph. A block with no verified version gives
    no statements at all: it is not part of the memory.
    """

    description = Graph()
    verified = [version for version in block.versions if version.verified]
    if not verified:
        return description

    this_block = block_iri(block.id)

    # `Literal(...)` makes a value. Python text becomes a string, True/False
    # a boolean, a whole number an integer, and a datetime an xsd:dateTime.
    description.add((this_block, RDF.type, SA.Block))
    description.add((this_block, SA.id, Literal(block.id)))
    if block.ontology:  # a written block may be about the workspace as a whole
        description.add((this_block, SA.ontology, Literal(block.ontology)))
        description.add((this_block, SA.ontologyGraph, URIRef(ontology_graph(block.ontology))))
    description.add((this_block, SA.kind, Literal(block.selector.kind)))
    description.add((this_block, SA.title, Literal(block.title)))
    description.add((this_block, SA.recipe, Literal(block.selector.describe())))
    description.add((this_block, SA.madeBy, Literal(block.created_by)))
    if block.note:
        description.add((this_block, SA.note, Literal(block.note)))
    for about in block.about:
        description.add((this_block, SA.about, URIRef(about)))
    # The blocks a written block rests on. (They are described in the memory
    # themselves only if they, too, have been verified.)
    for reference in block.based_on:
        other_id, _, other_version = reference.partition("@")
        description.add((this_block, SA.basedOn, version_iri(other_id, other_version)))

    for version in verified:
        this_version = version_iri(block.id, version.version)
        description.add((this_block, SA.hasVersion, this_version))
        description.add((this_version, RDF.type, SA.BlockVersion))
        description.add((this_version, SA.version, Literal(version.version)))
        description.add(
            (this_version, SA.ontologyFingerprint, Literal(version.ontology_fingerprint))
        )
        description.add((this_version, SA.form, Literal(version.form)))
        description.add((this_version, SA.statementCount, Literal(version.statement_count)))
        description.add((this_version, SA.editable, Literal(version.editable)))
        description.add((this_version, SA.takenAt, Literal(version.captured_at)))
        description.add((this_version, SA.verifiedBy, Literal(version.verified_by)))
        description.add((this_version, SA.verifiedAt, Literal(version.verified_at)))
        if version.form == "statements":
            graph_name = URIRef(version_graph(block.id, version.version))
            description.add((this_version, SA.statementsIn, graph_name))
        else:
            # Plain text and tables have no statements to put into a graph,
            # so the text itself is kept in the description.
            description.add((this_version, SA.text, Literal(version.content)))

    return description


def describe_proposal(proposal: Proposal) -> Graph:
    """Return the statements that describe a decided proposal.

    These go into the records graph. A proposal nobody has decided on gives
    no statements: only what a person accepted or rejected is long-term memory.
    """

    description = Graph()
    if proposal.status == "proposed":
        return description

    this = proposal_iri(proposal.id)
    description.add((this, RDF.type, SA.Proposal))
    description.add((this, SA.id, Literal(proposal.id)))
    description.add((this, SA.ontology, Literal(proposal.ontology)))
    description.add((this, SA.ontologyGraph, URIRef(ontology_graph(proposal.ontology))))
    description.add((this, SA.change, Literal(proposal.kind)))
    description.add((this, SA.status, Literal(proposal.status)))
    description.add((this, SA.madeBy, Literal(proposal.created_by)))
    description.add((this, SA.madeAt, Literal(proposal.created_at)))
    description.add((this, SA.decidedBy, Literal(proposal.decided_by)))
    description.add((this, SA.decidedAt, Literal(proposal.decided_at)))
    if proposal.note:
        description.add((this, SA.note, Literal(proposal.note)))
    if proposal.reason:
        description.add((this, SA.reason, Literal(proposal.reason)))
    if proposal.status == "accepted":
        description.add((this, SA.fingerprintBefore, Literal(proposal.fingerprint_before)))
        description.add((this, SA.fingerprintAfter, Literal(proposal.fingerprint_after)))

    # The blocks the proposal was made from.
    for reference in proposal.based_on:
        block_id, _, version = reference.partition("@")
        description.add((this, SA.basedOn, version_iri(block_id, version)))

    # Where to find the statements it takes out and puts in.
    taken_out, put_in = statements_of_proposal(proposal)
    if len(taken_out) > 0:
        description.add((this, SA.takesOut, URIRef(proposal_graph(proposal.id, "removed"))))
    if len(put_in) > 0:
        description.add((this, SA.putsIn, URIRef(proposal_graph(proposal.id, "added"))))
    # A "member" entry takes a thing out of groups; it names no statements of its own.
    for removal in proposal.removals:
        if removal.kind == "member":
            description.add((this, SA.takesOutOfGroups, URIRef(removal.member)))

    return description


def statements_of_proposal(proposal: Proposal) -> tuple[Graph, Graph]:
    """Return the statements a proposal takes out, and the ones it puts in."""

    taken_out = statements_of(list(proposal.removals))
    put_in = Graph()
    if proposal.additions:
        # A proposal keeps its additions as Turtle that stands on its own.
        put_in.parse(data=proposal.additions, format="turtle")
    return taken_out, put_in


def statements_of_version(version: BlockVersion) -> Graph | None:
    """Return the statements a block version holds, or ``None`` if it holds none.

    A version that is plain text or a table has no statements.
    """

    if version.form != "statements":
        return None

    # The content of such a version is its statements, written as Turtle.
    statements = Graph()
    statements.parse(data=version.content, format="turtle")
    return statements


def as_n_quads(statements: Graph, graph_iri: str) -> str:
    """Write statements as N-Quads text, all belonging to the graph ``graph_iri``.

    N-Quads is N-Triples with a fourth part on every line, naming the graph
    the statement belongs to::

        <subject> <predicate> <object> <graph> .
    """

    lines = []
    # rdflib writes N-Triples: one statement per line, ending in " .".
    # Cut at the line end "\n" only. `splitlines()` would also cut at other
    # characters, such as U+2028, which may stand inside a text.
    for line in statements.serialize(format="nt").split("\n"):
        line = line.strip()
        if not line:
            continue
        # Take off the final "." and put the graph in front of it.
        lines.append(f"{line[:-1].rstrip()} <{graph_iri}> .")
    # Sorted, so that the same statements always give the same text.
    return "\n".join(sorted(lines)) + "\n"
