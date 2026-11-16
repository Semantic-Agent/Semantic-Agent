"""Export: write an ontology, with its accepted changes, as one OWL file.

Inside a workspace an ontology is the original file plus its accepted
changes: an overlay of added statements and a list of removed ones. Other
programs, such as Protégé, expect a single file. ``export_ontology``
produces that file.

The steps:

1. Read the original with its accepted changes into one graph (``graph.py``).
2. Write the graph to the target file with rdflib.
3. Read the new file back and compare it with what we meant to write. If the
   two differ, the file is deleted and an error is raised, so a damaged
   export is never left behind.

The exported file has the same content as the ontology, but not the layout
of the original file: comments and the order of statements are not kept.
That is why the export always goes to a new file.
"""

from pathlib import Path

from semantic_agent.ontology.formats import OntologyError
from semantic_agent.ontology.graph import load_graph, save_graph
from semantic_agent.ontology.loader import load_ontology, read_records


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

    The RDF format is chosen by the ending of ``target``; see ``save_graph``.

    Returns:
        The number of statements (triples) written.

    Raises:
        OntologyError: if the ontology cannot be read, the target would
            replace one of the ontology's own files, the target exists and
            ``overwrite`` is false, or the written file does not read back
            the same.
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

    # Step 1 and 2: read everything into one graph and write it out.
    graph, content_hash = load_graph(source, overlay, removed)
    save_graph(graph, target)

    # Step 3: read the file back and compare the records with the ones the
    # graph gives directly. This catches a format that silently lost something.
    expected = read_records(graph, content_hash)
    written = load_ontology(target)
    same = (
        written.classes == expected.classes
        and written.properties == expected.properties
        and written.individuals == expected.individuals
        and written.iri == expected.iri
        and written.version_iri == expected.version_iri
        and written.imports == expected.imports
    )
    if not same:
        target.unlink(missing_ok=True)
        msg = f"the export to {target} did not read back the same, so it was not kept"
        raise OntologyError(msg)

    return len(graph)
