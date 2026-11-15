"""File formats: work out how an ontology file is written, and convert if needed.

The same OWL ontology can be saved in several different file formats. They
fall into two groups:

RDF formats (the file is a list of triples). We read these directly:

* RDF/XML      usually ``.owl`` or ``.rdf``
* Turtle       ``.ttl``
* N-Triples    ``.nt``
* JSON-LD      ``.jsonld``

OWL-only formats (the file lists OWL statements, not triples). The rest of
the program cannot read these, so we first convert them to RDF/XML:

* OWL/XML             ``.owx``, and often ``.owl`` too
* Functional syntax   ``.ofn``
* Manchester syntax   ``.omn``
* OBO                 ``.obo``

The conversion is done by the ``py-horned-owl`` library, which understands
all of the formats above. Its RDF output has one gap (groups of disjoint
classes), which ``_restore_disjoint_groups`` repairs.

A file ending is not always enough: a file called ``something.owl`` may be
RDF/XML or OWL/XML. So for unclear endings we look at the beginning of the
file itself.
"""

import hashlib
import re
from pathlib import Path
from typing import Literal

import pyhornedowl
import pyhornedowl.model as model
from rdflib import OWL, Graph, URIRef


class OntologyError(Exception):
    """An ontology file could not be read or converted."""


# The possible answers of `detect_format`. `Literal[...]` means the value is
# exactly one of these strings; the type checker then catches spelling mistakes.
#   "rdf"  any RDF format        "ofn"  functional syntax
#   "owx"  OWL/XML               "omn"  Manchester syntax      "obo"  OBO
FileFormat = Literal["rdf", "owx", "ofn", "omn", "obo"]

# File endings that always mean an RDF format.
_RDF_SUFFIXES = (".ttl", ".nt", ".jsonld", ".rdf")

# File endings that always mean one particular OWL-only format.
# The short codes on the right are the names py-horned-owl uses.
_OWL_ONLY_SUFFIXES: dict[str, FileFormat] = {
    ".owx": "owx",  # OWL/XML
    ".ofn": "ofn",  # functional syntax
    ".omn": "omn",  # Manchester syntax
    ".obo": "obo",  # OBO
}

# How a functional-syntax file begins: "Prefix(" or "Ontology(" at the start
# of a line. `re.MULTILINE` makes "^" match at the start of every line.
_FUNCTIONAL_START = re.compile(r"^\s*(Prefix|Ontology)\(", re.MULTILINE)

# How a Manchester-syntax file begins: "Prefix:" or "Ontology:".
_MANCHESTER_START = re.compile(r"^\s*(Prefix|Ontology):", re.MULTILINE)


def detect_format(source: Path, content: bytes) -> FileFormat:
    """Work out the format of an ontology file.

    ``content`` is the file's bytes (the caller has usually read them already).

    Returns:
        ``"rdf"`` for any RDF format, or one of ``"owx"``, ``"ofn"``,
        ``"omn"``, ``"obo"`` for the OWL-only formats.
    """

    suffix = source.suffix.lower()

    # Clear file endings: trust them.
    if suffix in _RDF_SUFFIXES:
        return "rdf"
    if suffix in _OWL_ONLY_SUFFIXES:
        return _OWL_ONLY_SUFFIXES[suffix]

    # Unclear endings such as ".owl" or ".xml": look at the start of the file.
    # The first few thousand characters are enough to tell.
    beginning = content[:4000].decode("utf-8", errors="replace")

    if _FUNCTIONAL_START.search(beginning):
        return "ofn"
    if _MANCHESTER_START.search(beginning):
        return "omn"
    if _looks_like_owl_xml(beginning):
        return "owx"
    return "rdf"


def rdf_version_of(source: Path, folder: Path) -> Path:
    """Return a file that holds the ontology in an RDF format.

    * If ``source`` is already in an RDF format, ``source`` itself is returned.
    * Otherwise the ontology is converted to RDF/XML, the result is written
      into ``folder``, and the path of that new file is returned.

    The converted file is named after the fingerprint of the original, so
    converting the same file twice does the work only once.

    Raises:
        OntologyError: if the file cannot be read or converted.
    """

    try:
        content = source.read_bytes()
    except OSError as error:
        msg = f"cannot read {source}: {error.strerror or error}"
        raise OntologyError(msg) from error

    file_format = detect_format(source, content)
    if file_format == "rdf":
        return source

    # Name of the converted file, e.g. "pizza-3f2a9c81d0e4.owl".
    fingerprint = hashlib.sha256(content).hexdigest()[:12]
    target = folder / f"{source.stem}-{fingerprint}.owl"
    if target.exists():
        return target  # converted on an earlier run

    # We write to a temporary name first and rename at the end. If the program
    # is interrupted halfway, no incomplete file is left under the final name.
    unfinished = folder / f"{target.name}.part"
    try:
        ontology = pyhornedowl.open_ontology_from_file(str(source), file_format)
        folder.mkdir(parents=True, exist_ok=True)
        # "owl" is py-horned-owl's name for RDF/XML.
        ontology.save_to_file(str(unfinished), "owl")
        _restore_disjoint_groups(ontology, unfinished)
        unfinished.replace(target)  # rename
    except Exception as error:
        # The library reports problems in several different ways, so we catch
        # them all and give one clear message.
        unfinished.unlink(missing_ok=True)
        msg = f"cannot convert {source} to RDF: {error}"
        raise OntologyError(msg) from error
    return target


def _restore_disjoint_groups(ontology: pyhornedowl.PyIndexedOntology, rdf_file: Path) -> None:
    """Repair a gap in the converted file: groups of disjoint classes.

    An OWL file can say "A, B, C and D are all disjoint" in one statement.
    When py-horned-owl writes RDF, it only writes "A is disjoint with B",
    "A with C" and "A with D". The pairs that do not involve the first class
    (B with C, B with D, C with D) are lost.

    We put them back: for every such statement with three or more classes we
    add a "disjoint with" triple for every pair, and write the file again.
    Only named classes are handled; nameless formulas in such a group are rare.
    """

    # Step 1: find the groups in the ontology as py-horned-owl read it.
    groups = []
    for statement in ontology.get_axioms():
        component = statement.component
        if not isinstance(component, model.DisjointClasses):
            continue
        # `component.first` is the list of classes in the statement, and for a
        # named class `member.first` is its IRI.
        iris = []
        for member in component.first:
            if isinstance(member, model.Class):
                iris.append(str(member.first))
        if len(iris) > 2:
            groups.append(iris)

    if not groups:
        return  # nothing to repair; leave the file as it is

    # Step 2: read the converted file, add the missing pairs, write it back.
    graph = Graph()
    graph.parse(rdf_file, format="xml")
    for iris in groups:
        for position, first in enumerate(iris):
            # Pair each class with every class after it in the list.
            for second in iris[position + 1 :]:
                graph.add((URIRef(first), OWL.disjointWith, URIRef(second)))
    graph.serialize(destination=rdf_file, format="xml")


def _looks_like_owl_xml(beginning: str) -> bool:
    """Return True if a file that starts with ``beginning`` is OWL/XML.

    The two XML formats can be told apart by their outermost element:

    * RDF/XML starts with ``<rdf:RDF ...>``
    * OWL/XML starts with ``<Ontology ...>``
    """

    position = beginning.find("<Ontology")
    if position == -1:
        return False  # no <Ontology ...> element at all

    # An RDF/XML file may also contain an <Ontology> element, but only inside
    # <rdf:RDF>. So it is OWL/XML only if no "RDF" appears before it.
    return "RDF" not in beginning[:position]
