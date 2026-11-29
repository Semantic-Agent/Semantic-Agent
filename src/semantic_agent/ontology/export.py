"""Export: write an ontology, with its accepted changes, as one OWL file.

Inside a workspace an ontology is the original file plus its accepted
changes: an overlay of added statements and a list of removed ones. Other
programs, such as Protégé, expect a single file. ``export_ontology``
produces that file.

The steps:

1. Read the original with its accepted changes into one graph (``graph.py``).
2. Write the graph with rdflib, in memory: not yet to the target.
3. Read what was written back and compare its statements with the ones we
   meant to write. Not every format can hold every ontology, and a file can
   be written without complaint and still say less, or something else.
4. Only if the two say the same, write the target. Otherwise an error is
   raised and the target is as it was: not there, or still the earlier file.

The exported file has the same content as the ontology, but not the layout
of the original file: comments and the order of statements are not kept.
That is why the export always goes to a new file.
"""

import logging
from pathlib import Path

from rdflib import Graph

from semantic_agent.ontology.formats import OntologyError, rdflib_format_of, write_safely
from semantic_agent.ontology.formulas import say_the_same
from semantic_agent.ontology.graph import graph_as_bytes, load_graph

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def export_ontology(
    source: Path,
    overlay: Path | None,
    target: Path,
    *,
    removed: Path | None = None,
    overwrite: bool = False,
) -> int:
    """Write the ontology in ``source``, with its accepted changes, to ``target``.

    ``overlay`` holds the added statements and ``removed`` the removed list.

    The RDF format is chosen by the ending of ``target``; see ``save_graph``
    in ``graph.py``.

    Returns:
        The number of statements (triples) written.

    Raises:
        OntologyError: if the ontology cannot be read, the target would
            replace one of the ontology's own files, the target exists and
            ``overwrite`` is false, or the written file does not read back
            the same. The target is then as it was.
    """

    # Never write over the ontology's own files.
    # `resolve()` gives the full path, so "./a.owl" and "a.owl" compare equal.
    own_files = [source.resolve()]
    for other in (overlay, removed):
        if other is not None:
            own_files.append(other.resolve())
    if target.resolve() in own_files:
        msg = f"refusing to export over {target}: it is one of the ontology's own files"
        raise OntologyError(msg)

    if target.exists() and not overwrite:
        msg = f"{target} already exists; pass --force to replace it"
        raise OntologyError(msg)

    # Step 1: read everything into one graph.
    graph, _fingerprint = load_graph(source, overlay, removed)

    # Step 2: write the graph out, in memory. The ending of the target
    # chooses the format.
    content = graph_as_bytes(graph, target)

    # What to try when a format cannot hold the ontology: the end of both
    # messages below.
    way_out = "Try another ending for the file: .nt (N-Triples) holds every ontology as it is"

    # Step 3: read what was written back, and compare all of its statements
    # with the graph by what they say.
    written = Graph()
    try:
        written.parse(data=content, format=rdflib_format_of(target))
    except Exception as error:
        # rdflib raises many different error types depending on the format.
        msg = (
            f"the export to {target} was not kept: what was written cannot be read "
            f"back ({error}). {way_out}"
        )
        raise OntologyError(msg) from error

    if len(written) != len(graph) or not say_the_same(written, graph):
        msg = (
            f"the export to {target} was not kept: the ontology has {len(graph)} "
            f"statements, and what was written reads back as {len(written)} that do "
            f"not say the same. {way_out}"
        )
        raise OntologyError(msg)

    # Step 4: what was written is good. Only now does it become the target.
    write_safely(target, content)

    log.debug("exported to %s; read back, the file says the same as the ontology", target)
    return len(graph)
