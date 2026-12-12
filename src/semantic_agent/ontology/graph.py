"""One ontology as one graph of triples: reading it in and writing it out.

On disk, an ontology in a workspace can be spread over up to three files:

* the original file, which is never modified;
* the removed list, saying which of its statements have been taken out
  (see ``removals.py``);
* the overlay, holding the statements that have been added
  (see ``snapshot.py``).

Everything else in the program wants to see *one* ontology: the original,
minus what was removed, plus what was added.

This module is the single place where the files are combined:

* ``load_graph`` reads the files and returns one rdflib ``Graph`` holding all
  the triples, together with the fingerprint of the files.
* ``fingerprint_of`` returns that fingerprint alone. It only reads the bytes
  of the files, which is fast, where ``load_graph`` has to understand them.
* ``save_graph`` writes a graph to a file in the RDF format that the file's
  ending names; ``graph_as_bytes`` gives what it would write.

The records (``loader.py``), the export (``export.py``) and the endpoint all
start from ``load_graph``, so they always see exactly the same ontology.

We use the rdflib library for both directions. rdflib is an RDF library: it
reads and writes triples correctly, but it does not know about OWL. A written
file is therefore valid OWL, but its layout is rdflib's, not that of the
original file; comments and the order of statements are not kept.
"""

import hashlib
import io
import logging
import tempfile
from pathlib import Path
from time import monotonic

from rdflib import Graph, Literal, URIRef
from rdflib.parser import InputSource

from semantic_agent.debug import DETAIL, level_for
from semantic_agent.ontology.formats import (
    NOT_UTF_8,
    RELATIVE_BASE,
    OntologyError,
    rdf_version_of,
    rdflib_format_of,
    write_safely,
)
from semantic_agent.ontology.removals import apply_removals, removals_in

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def load_graph(
    source: Path, overlay: Path | None = None, removed: Path | None = None
) -> tuple[Graph, str]:
    """Read an ontology into one graph of triples.

    The result is the statements of ``source``, minus those listed in
    ``removed``, plus those in ``overlay``:

    * ``removed`` is an optional removed list (a JSON file, see
      ``removals.py``).
    * ``overlay`` is an optional Turtle file holding added statements.

    Either file may be named without existing yet; a missing file simply
    means "nothing removed" or "nothing added".

    Returns:
        The graph, and the fingerprint (SHA-256) of the files it was read from.

    Raises:
        OntologyError: if a file is missing, cannot be converted, or is not
            a valid ontology file; if ``source`` uses relative IRIs without
            saying what they are relative to; or if it holds statements in a
            named graph.
    """

    started = monotonic()  # for the debug log: how long the reading takes

    # Step 1: read the bytes and compute the fingerprint.
    #
    # Each file is read here, once. The steps below take the statements from
    # these same bytes and do not open a file a second time. A file may be
    # saved anew while we work (by you in an editor, or by another program
    # that accepts a change): read twice, it could give the fingerprint of
    # the old bytes together with the statements of the new ones.
    content, removed_content, overlay_content = _read_files(source, overlay, removed)
    content_hash = _fingerprint(content, removed_content, overlay_content)

    # Step 2: read the statements of the original file.
    # `rdf_version_of` gives us a file in an RDF format. For a file in an
    # OWL-only format that is a converted copy; it goes into a temporary
    # folder that is deleted again when the "with" block ends. By then all
    # triples are in memory.
    graph = Graph()
    with tempfile.TemporaryDirectory() as temporary_folder:
        rdf_file = rdf_version_of(source, Path(temporary_folder), content)
        try:
            # We tell rdflib which RDF format the file is in (Turtle, RDF/XML, ...),
            # and give it a made-up address to complete relative IRIs with
            # (`publicID`), in place of the folder the file happens to lie in.
            if rdf_file == source:
                # The original is RDF as it stands. rdflib gets the bytes of
                # step 1 to read, under the address of the file they came
                # from, so that an error names the file.
                as_read = InputSource(source.absolute().as_uri())
                as_read.setByteStream(io.BytesIO(content))
                graph.parse(as_read, format=rdflib_format_of(source), publicID=RELATIVE_BASE)
            else:
                # A copy or a conversion, made from the bytes of step 1 just now.
                graph.parse(rdf_file, format=rdflib_format_of(rdf_file), publicID=RELATIVE_BASE)
        except Exception as error:
            # rdflib raises many different error types depending on the format,
            # so we catch them all and report one clear message.
            msg = f"cannot parse {source}: {error}"
            raise OntologyError(msg) from error
    _refuse_named_graphs(source, graph)
    _refuse_relative_iris(source, graph)
    in_the_file = len(graph)  # how many statements the original file holds

    # Step 3: take out what the removed list names. Removals apply to the
    # original file only, which is why this happens before the overlay is
    # added. An entry that matches nothing is ignored: it means the original
    # file no longer contains that statement.
    if removed is not None and removed_content:
        try:
            removed_text = removed_content.decode("utf-8")
        except UnicodeDecodeError as error:
            msg = f"cannot read {removed}: {NOT_UTF_8}"
            raise OntologyError(msg) from error
        apply_removals(graph, removals_in(removed_text, removed))
    after_removals = len(graph)

    # Step 4: add the overlay. It is always Turtle, because we write it ourselves.
    if overlay_content:
        try:
            graph.parse(data=overlay_content, format="turtle")
        except Exception as error:
            msg = f"cannot parse {overlay}: {error}"
            raise OntologyError(msg) from error

    # A reading is a detail, unless it was slow (see debug.py).
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "read %s: %d statements in the file, %d taken out by the removed list, "
        "%d more from the overlay; %d in all; fingerprint %s (%.2f s)",
        source,
        in_the_file,
        in_the_file - after_removals,
        len(graph) - after_removals,
        len(graph),
        content_hash[:12],
        seconds,
    )
    return graph, content_hash


def fingerprint_of(source: Path, overlay: Path | None = None, removed: Path | None = None) -> str:
    """Return the fingerprint of an ontology's files, as ``load_graph`` would.

    The files are not parsed, so this is quick even for a large ontology. It
    answers one question: are the files the same as they were?

    Raises:
        OntologyError: if a file cannot be read.
    """

    return _fingerprint(*_read_files(source, overlay, removed))


def save_graph(graph: Graph, target: Path) -> None:
    """Write a graph to the file ``target``.

    The RDF format is chosen by the file ending: ``.ttl`` (Turtle), ``.owl``
    or ``.rdf`` (RDF/XML), ``.nt`` (N-Triples) or ``.jsonld`` (JSON-LD).

    Raises:
        OntologyError: if the ending is not one of these, or the graph cannot
            be written in that format.
    """

    content = graph_as_bytes(graph, target)
    write_safely(target, content)
    log.log(DETAIL, "wrote %s: %d statements, as %s", target, len(graph), rdflib_format_of(target))


def graph_as_bytes(graph: Graph, target: Path) -> bytes:
    """Return what ``save_graph`` would write to the file ``target``, without writing it.

    The export uses this to read a file back before the file is there
    (see ``export.py``).

    Raises:
        OntologyError: as ``save_graph``.
    """

    rdf_format = rdflib_format_of(target)

    try:
        # `encoding="utf-8"` makes rdflib return the file's bytes.
        content = graph.serialize(format=rdf_format, encoding="utf-8")
    except Exception as error:
        msg = f"cannot write {target}: {error}"
        if rdf_format == "xml":
            # RDF/XML cannot express every graph: it writes each property as
            # an XML element name, and some IRIs do not make a legal name.
            # Turtle has no such limit.
            msg += "; RDF/XML cannot hold every ontology, try a .ttl file instead"
        raise OntologyError(msg) from error
    return content


def _refuse_named_graphs(source: Path, graph: Graph) -> None:
    """Refuse an ontology file that holds statements in a named graph.

    ``graph`` is what rdflib read from ``source``. Of the formats we read,
    only JSON-LD can sort its statements into several graphs, each with a
    name. An ontology is one graph here. rdflib does read the statements of a
    named graph, but keeps them apart from ``graph``, so everything after
    would work without them and nothing would say so: a file with all its
    statements in a named graph would be an ontology of nothing.

    Raises:
        OntologyError: if there is such a graph. The message names it.
    """

    # `graph.store` is where rdflib keeps the statements it read. Each
    # statement is filed there under the graph it belongs to. Anything filed
    # under another graph than ours comes from a named graph of the file.
    for filed_under in graph.store.contexts():
        if filed_under.identifier != graph.identifier:
            # `n3()` writes the name as in Turtle: <http://example.org/graph1>.
            msg = (
                f"cannot read {source}: it holds statements in a named graph "
                f"({filed_under.identifier.n3()}), and an ontology is read as one graph, "
                "so they would be left out. Write the file without named graphs: in "
                'JSON-LD, the object that holds "@graph" must have no "@id" and no '
                'other key but "@context"'
            )
            raise OntologyError(msg)


def relative_iris(graph: Graph, base: str) -> set[str]:
    """Return the relative IRIs in ``graph``, each as it was written: ``#Book``.

    ``graph`` was read with ``base`` as the address that a relative IRI is
    completed with, so every such IRI begins with it. Both an ontology file
    and Turtle text handed to the tool (``read_turtle`` in ``changes.py``)
    are looked through with this function, so that the two never differ in
    what they notice.
    """

    relative = set()
    for triple in graph:
        for term in triple:
            # The type of a value, as in "12"^^<#count>, is an IRI too.
            iri = term.datatype if isinstance(term, Literal) else term
            if isinstance(iri, URIRef) and iri.startswith(base):
                relative.add(iri[len(base) :])
    return relative


def _refuse_relative_iris(source: Path, graph: Graph) -> None:
    """Refuse an ontology file whose relative IRIs have nothing to be relative to.

    ``graph`` is what rdflib read from ``source``, with ``RELATIVE_BASE`` as
    the address of the file. A relative IRI such as ``<#Book>`` is completed
    with the base of its file. If the file says what its base is, the IRI is
    the same wherever the file lies. If it does not, the IRI would be made
    from the place of the file: another one in every folder and on every
    machine, and for a file read from a temporary copy another one on every
    load. A removed list or a block that names such an IRI then stops
    matching, and nothing says so.

    Raises:
        OntologyError: if there is such an IRI. The message shows one, and
            says how to give the file a base.
    """

    relative = relative_iris(graph, RELATIVE_BASE)
    if not relative:
        return

    # `min` picks the same one every time, so the message does not vary.
    msg = (
        f"cannot read {source}: it uses relative IRIs, such as <{min(relative)}>, and "
        "does not say what they are relative to. They would be completed with the "
        "place of the file, which is another one on every machine. Give the file a "
        "base, for example http://example.org/my-ontology: '@base <...> .' in "
        'Turtle, xml:base="..." in RDF/XML, "@base" in the "@context" of JSON-LD, '
        'ontologyIRI="..." in OWL/XML'
    )
    raise OntologyError(msg)


def _read_files(
    source: Path, overlay: Path | None, removed: Path | None
) -> tuple[bytes, bytes, bytes]:
    """Return the bytes of the original file, the removed list and the overlay.

    A removed list or overlay that is not named, or does not exist, gives
    empty bytes.
    """

    content = _read_bytes(source)
    removed_content = b""
    if removed is not None and removed.exists():
        removed_content = _read_bytes(removed)
    overlay_content = b""
    if overlay is not None and overlay.exists():
        overlay_content = _read_bytes(overlay)
    return content, removed_content, overlay_content


def _fingerprint(content: bytes, removed_content: bytes, overlay_content: bytes) -> str:
    """Return the SHA-256 of the three files' bytes, as text.

    The fingerprint covers all three files, so a change to any of them
    gives a different fingerprint.
    """

    return hashlib.sha256(content + removed_content + overlay_content).hexdigest()


def _read_bytes(path: Path) -> bytes:
    """Return the contents of a file, or raise OntologyError if it cannot be read."""

    try:
        return path.read_bytes()
    except OSError as error:
        msg = f"cannot read {path}: {error.strerror or error}"
        raise OntologyError(msg) from error
