"""Turn verified blocks into statements for the endpoint.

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
"""

from rdflib import RDF, Graph, Literal, URIRef

from semantic_agent.blocks import Block, BlockVersion
from semantic_agent.memory.vocabulary import SA, block_iri, version_graph, version_iri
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
    for line in statements.serialize(format="nt").splitlines():
        line = line.strip()
        if not line:
            continue
        # Take off the final "." and put the graph in front of it.
        lines.append(f"{line[:-1].rstrip()} <{graph_iri}> .")
    # Sorted, so that the same statements always give the same text.
    return "\n".join(sorted(lines)) + "\n"
