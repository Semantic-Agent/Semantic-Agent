"""File formats: work out how an ontology file is written, and convert if needed.

The same OWL ontology can be saved in several different file formats. They
fall into two groups:

RDF formats (the file is a list of triples). We read these directly:

* RDF/XML      usually ``.owl`` or ``.rdf``
* Turtle       ``.ttl``
* N-Triples    ``.nt``
* JSON-LD      ``.jsonld``

OWL-only formats (the file lists OWL statements, not triples). The rest of
the program cannot read these, so we first convert them to N-Triples:

* OWL/XML             ``.owx``, and often ``.owl`` too
* Functional syntax   ``.ofn``
* Manchester syntax   ``.omn``
* OBO                 ``.obo``

The conversion is done by the ``py-horned-owl`` library, which understands
all of the formats above. Version 3 or newer is needed: the RDF that version 2
wrote had a gap (groups of disjoint classes), which this file repaired. The
repair is kept below as a comment (``_restore_disjoint_groups``).

A file ending is not always enough: a file called ``something.owl`` may be
RDF/XML, OWL/XML, or even Turtle. So for unclear endings we look at the file
itself: at its outermost element if it is XML, and otherwise at how it begins.

The one function the rest of the program needs is ``rdf_version_of``. It
returns a file that is in an RDF format AND whose ending says truthfully
which one. Everything after it can then simply go by the file ending.

Three small things for files of any kind are here as well, and are used all
over the program: ``write_safely`` saves a file so that no half-written one
is ever seen, ``file_behind`` follows a name that is a link to the file it
leads to, and ``read_text_file`` reads a text file and explains what is
wrong with one that cannot be read.
"""

import hashlib
import io
import logging
import os
import re
import secrets
import stat
import tempfile
from pathlib import Path
from time import monotonic
from typing import Literal
from xml.etree import ElementTree

import pyhornedowl
from rdflib import Graph

from semantic_agent.debug import DETAIL, level_for
from semantic_agent.errors import SemanticAgentError

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


class OntologyError(SemanticAgentError):
    """An ontology file could not be read or converted."""


# The possible answers of `detect_format`. `Literal[...]` means the value is
# exactly one of these strings; the type checker then catches spelling mistakes.
FileFormat = Literal["rdfxml", "turtle", "ntriples", "jsonld", "owx", "ofn", "omn", "obo"]

# File endings that leave no doubt about the format.
# ".owl" and ".xml" are missing on purpose: they are used for several formats.
# The codes "owx", "ofn", "omn" and "obo" are the names py-horned-owl uses.
_FORMAT_FOR_CLEAR_SUFFIX: dict[str, FileFormat] = {
    ".rdf": "rdfxml",
    ".ttl": "turtle",
    ".nt": "ntriples",
    ".jsonld": "jsonld",
    ".owx": "owx",  # OWL/XML
    ".ofn": "ofn",  # functional syntax
    ".omn": "omn",  # Manchester syntax
    ".obo": "obo",  # OBO
}

# For each RDF format: the file endings that announce it truthfully. The
# first one is the ending we use when we have to make a copy ourselves.
_SUFFIXES_OF_RDF_FORMAT: dict[str, tuple[str, ...]] = {
    "rdfxml": (".owl", ".rdf", ".xml"),
    "turtle": (".ttl",),
    "ntriples": (".nt",),
    "jsonld": (".jsonld",),
}

# The OWL-only formats, with the name py-horned-owl uses for each. (The names
# happen to be the same as ours; the table also tells the type checker that
# only these four are ever passed to the library.)
_HORNED_OWL_NAME: dict[str, Literal["owx", "ofn", "omn", "obo"]] = {
    "owx": "owx",
    "ofn": "ofn",
    "omn": "omn",
    "obo": "obo",
}

# The name rdflib uses for the RDF format behind each file ending.
_RDFLIB_FORMAT_FOR_SUFFIX = {
    ".owl": "xml",
    ".rdf": "xml",
    ".xml": "xml",
    ".ttl": "turtle",
    ".nt": "nt",
    ".jsonld": "json-ld",
}

# The outermost element of each of the two XML formats, with its namespace
# written out. That is how an XML parser names an element, whatever prefix the
# file uses for it: "rdf:RDF" and "r:RDF" are the same element.
_RDF_XML_ROOT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF"
_OWL_XML_ROOT = "{http://www.w3.org/2002/07/owl#}Ontology"
# How the name of an attribute of RDF begins, written the same way:
# "rdf:about" is "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about".
_RDF_ATTRIBUTE = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"

# Comment lines that may stand before the first words of a functional-syntax
# or Manchester-syntax file. A comment starts with "#" and ends with its line.
_OPENING_COMMENTS = r"(?:\s*#[^\n]*\n)*\s*"

# How a functional-syntax file begins: "Prefix(" or "Ontology(". The patterns
# are matched at the very start of the file, not at any later line: a line of
# a comment or of a long text may also begin with one of these words.
_FUNCTIONAL_START = re.compile(_OPENING_COMMENTS + r"(Prefix|Ontology)\(")

# How a Manchester-syntax file begins: "Prefix:" or "Ontology:".
_MANCHESTER_START = re.compile(_OPENING_COMMENTS + r"(Prefix|Ontology):")

# How an XML file begins: an XML declaration, a comment or DOCTYPE, or one of
# the two outermost elements we know. (We cannot simply test for "<", because
# a Turtle file may also begin with "<", as in "<http://example.org/x> a ...".)
_XML_STARTS = ("<?xml", "<!", "<rdf:RDF", "<Ontology")

# How a JSON-LD file begins: "{", or "[" followed by "{".
_JSON_START = re.compile(r"^(\{|\[\s*\{)")

# A made-up address, given to rdflib as the address ("base") of every ontology
# file it reads. A relative IRI such as <#Book> is completed with the base of
# its file. A file that says what its base is never uses ours. In a file that
# does not, every relative IRI comes out beginning with this address, so
# ``load_graph`` can recognise it and refuse the file (see ``graph.py``).
# Without it rdflib takes the place of the file on this machine as the base,
# and the same file names its things differently in every folder.
RELATIVE_BASE = "http://relative.invalid/"


def detect_format(source: Path, content: bytes) -> FileFormat:
    """Work out the format of an ontology file.

    ``content`` is the file's bytes (the caller has usually read them already).
    """

    # Clear file endings: trust them.
    suffix = source.suffix.lower()
    if suffix in _FORMAT_FOR_CLEAR_SUFFIX:
        return _FORMAT_FOR_CLEAR_SUFFIX[suffix]

    # Unclear endings such as ".owl" or ".xml": look at the file itself.
    #
    # XML first. The outermost element says which of the two XML formats it
    # is. What stands before that element (comments, a DOCTYPE) and inside it
    # says nothing: a comment may hold any words.
    outermost = _outermost_xml_element(content)
    if outermost is not None:
        name, attributes = outermost
        if name == _RDF_XML_ROOT:
            return "rdfxml"
        if name == _OWL_XML_ROOT:
            # Both formats can begin with this element. RDF/XML may leave
            # <rdf:RDF> out when the file describes one thing, and then
            # begins <owl:Ontology rdf:about="...">. The <Ontology> of
            # OWL/XML carries nothing of RDF: it says ontologyIRI="...".
            if any(attribute.startswith(_RDF_ATTRIBUTE) for attribute in attributes):
                return "rdfxml"
            return "owx"

    # For the other formats, the first few thousand characters are enough to
    # tell. We drop leading white space and the invisible "byte order mark"
    # some editors put first.
    beginning = content[:4000].decode("utf-8", errors="replace").lstrip("﻿ \t\r\n")

    if beginning.startswith(_XML_STARTS):
        # XML whose outermost element the parser could not name: for example
        # a file with an empty line before the XML declaration, which the
        # reader of OWL/XML accepts. Then the words at its start decide.
        if _looks_like_owl_xml(beginning):
            return "owx"
        return "rdfxml"
    if _FUNCTIONAL_START.match(beginning):
        return "ofn"
    if _MANCHESTER_START.match(beginning):
        return "omn"
    if _JSON_START.search(beginning):
        return "jsonld"

    # Nothing else matched. Turtle is the remaining plain-text RDF format
    # (and an N-Triples file is also valid Turtle).
    return "turtle"


def rdf_version_of(source: Path, folder: Path, content: bytes | None = None) -> Path:
    """Return a file that holds the ontology in an RDF format.

    The returned file's ending always says truthfully which RDF format it is
    in, so callers can rely on the ending.

    * If ``source`` is RDF and its ending is truthful, ``source`` itself is
      returned and nothing is written.
    * If ``source`` is RDF but its ending is misleading (for example Turtle
      saved as ``.owl``), a copy with the right ending is made in ``folder``.
    * If ``source`` is in an OWL-only format, it is converted to N-Triples
      and the result is written into ``folder``.

    Files written into ``folder`` are named after the fingerprint of the
    original, so the same file is copied or converted only once.

    ``content`` is the bytes of ``source``, for a caller that has read them
    already. The file is then not read again: what is copied or converted is
    those bytes, also if the file has been saved anew in the meantime.

    Raises:
        OntologyError: if the file cannot be read or converted.
    """

    if content is None:
        try:
            content = source.read_bytes()
        except OSError as error:
            msg = f"cannot read {source}: {error.strerror or error}"
            raise OntologyError(msg) from error

    file_format = detect_format(source, content)
    fingerprint = hashlib.sha256(content).hexdigest()[:12]

    # Case 1 and 2: the file is already RDF.
    if file_format in _SUFFIXES_OF_RDF_FORMAT:
        truthful_suffixes = _SUFFIXES_OF_RDF_FORMAT[file_format]
        if source.suffix.lower() in truthful_suffixes:
            return source

        # The ending is misleading: copy the file under a truthful name,
        # e.g. "pizza-3f2a9c81d0e4.ttl".
        target = folder / f"{source.stem}-{fingerprint}{truthful_suffixes[0]}"
        if not target.exists():
            write_safely(target, content)
        log.log(
            DETAIL,
            "%s is %s under another ending: read from a copy with a truthful one, %s",
            source,
            file_format,
            target,
        )
        return target

    # Case 3: an OWL-only format. Convert it, e.g. to "pizza-3f2a9c81d0e4.nt".
    target = folder / f"{source.stem}-{fingerprint}.nt"
    if target.exists():
        return target  # converted on an earlier run

    started = monotonic()  # for the debug log: how long the conversion takes
    try:
        # py-horned-owl reads a file from disk. It is given a copy that holds
        # ``content``, under the file's own name, so that it converts the
        # bytes we have and not the file as it may be by now. The copy is in
        # a temporary folder that is deleted when the "with" block ends.
        with tempfile.TemporaryDirectory() as temporary_folder:
            as_read = Path(temporary_folder) / source.name
            as_read.write_bytes(content)
            graph = _convert_to_graph(as_read, file_format)
        # N-Triples is the simplest RDF format: one triple per line.
        # Unlike RDF/XML, every graph can be written in it.
        write_safely(target, graph.serialize(format="nt", encoding="utf-8"))
    except Exception as error:
        # The libraries report problems in several different ways, so we catch
        # them all and give one clear message.
        msg = f"cannot convert {source} to RDF: {error}"
        raise OntologyError(msg) from error
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "converted %s from %s to RDF: %d statements (%.2f s)",
        source,
        file_format,
        len(graph),
        seconds,
    )
    return target


def rdflib_format_of(rdf_file: Path) -> str:
    """Return the name rdflib uses for the RDF format that a file ending stands for.

    When reading, the file must come from ``rdf_version_of``, so that its
    ending can be trusted.

    Raises:
        OntologyError: if the ending is not that of an RDF format.
    """

    suffix = rdf_file.suffix.lower()
    if suffix not in _RDFLIB_FORMAT_FOR_SUFFIX:
        supported = ", ".join(sorted(_RDFLIB_FORMAT_FOR_SUFFIX))
        msg = f"{rdf_file}: not an RDF file ending (supported: {supported})"
        raise OntologyError(msg)
    return _RDFLIB_FORMAT_FOR_SUFFIX[suffix]


def _convert_to_graph(source: Path, file_format: FileFormat) -> Graph:
    """Read a file in an OWL-only format and return its triples as a graph."""

    ontology = pyhornedowl.open_ontology_from_file(str(source), _HORNED_OWL_NAME[file_format])

    # py-horned-owl can only write RDF to a file, so we let it write RDF/XML
    # ("owl" is its name for that) into a temporary folder and read it back.
    # The folder is deleted again when the "with" block ends.
    #
    # Known limit: RDF/XML writes every property as an XML element name, and
    # an XML name may not start with a digit. An ontology with a property
    # such as <http://example.org/property/123> therefore cannot pass through
    # this step; reading the file back fails and the caller reports it.
    graph = Graph()
    with tempfile.TemporaryDirectory() as temporary_folder:
        rdf_xml_file = Path(temporary_folder) / "converted.owl"
        ontology.save_to_file(str(rdf_xml_file), "owl")
        # `publicID` is the address that relative IRIs are completed with.
        # py-horned-owl hands on a relative IRI of the original as it is;
        # without our made-up address it would get the temporary folder's.
        graph.parse(rdf_xml_file, format="xml", publicID=RELATIVE_BASE)

    # _restore_disjoint_groups(ontology, graph)    # not needed since version 3: see below
    return graph


# Switched off on 22 December 2026, with the move to py-horned-owl 3. Version 2
# lost most pairs of a group of disjoint classes when it wrote RDF, and this
# function put them back. Version 3 writes the whole group as one statement
# (owl:AllDisjointClasses), which ``loader.py`` reads.
#
# It would not run with version 3 as it stands: there, ``component.first`` is
# called ``component.class_expressions``, and ``member.first`` ``member.iri``. It
# also needs these two imports:
#
#     import pyhornedowl.model as model
#     from rdflib import OWL, URIRef
#
# def _restore_disjoint_groups(ontology: pyhornedowl.PyIndexedOntology, graph: Graph) -> None:
#     """Repair a gap in py-horned-owl's RDF output: groups of disjoint classes.
#
#     An OWL file can say "A, B, C and D are all disjoint" in one statement.
#     When py-horned-owl writes RDF, it only writes "A is disjoint with B",
#     "A with C" and "A with D". The pairs that do not involve the first class
#     (B with C, B with D, C with D) are lost.
#
#     We put them back: for every such statement we add a "disjoint with"
#     triple for every pair to ``graph``. (For a statement about two classes
#     that is the one pair it already has.) Only named classes are handled;
#     nameless formulas in such a group are rare.
#     """
#
#     for statement in ontology.get_axioms():
#         component = statement.component
#         if not isinstance(component, model.DisjointClasses):
#             continue
#
#         # `component.first` is the list of classes in the statement, and for a
#         # named class `member.first` is its IRI.
#         iris = []
#         for member in component.first:
#             if isinstance(member, model.Class):
#                 iris.append(str(member.first))
#
#         # Pair each class with every class after it in the list.
#         for position, first in enumerate(iris):
#             for second in iris[position + 1 :]:
#                 graph.add((URIRef(first), OWL.disjointWith, URIRef(second)))


def write_safely(target: Path, content: bytes) -> None:
    """Write ``content`` to ``target`` so that no incomplete file is ever seen.

    We write under a temporary name first and rename at the end. If the
    program is interrupted halfway, nothing is left under the final name.

    The temporary name is another one for every call, for example
    ``b-0d0162bffa.json.3f9a1c07.part``. Two programs, or two threads, that
    write the same file at the same moment then each have a file of their
    own. With one name for both, the first to finish would rename the
    other's file away, and the other's rename would fail.

    A rename puts a new file in the place of the old one. Two things of the
    old file would be lost by that, and are kept:

    * **A link stays a link.** If ``target`` is a link, the file it leads
      to is the one that is written (``file_behind``), as an editor or a
      shell does it. Renamed over the link itself, the new file would take
      the link's place, and the file the link led to would keep its old
      text. The temporary file is put beside the file that is written: a
      rename works within one disk only.
    * **Its permissions.** The new file gets those of the file it replaces:
      a settings file that only its owner may read stays so, and a script
      can still be run. The temporary file is made for its owner alone and
      gets those permissions before anything is written into it, so the
      new text is at no moment open to more people than the old file was.
      A file that is new gets the usual permissions.

    Not kept, since a new file cannot have them: a second name of the old
    file (a hard link), which goes on naming the old text; and who owns
    the file, where that was somebody else.

    Raises:
        OSError: if the file cannot be written. It is then as it was, a
            link too, and no temporary file is left over.
    """

    real = file_behind(target)
    real.parent.mkdir(parents=True, exist_ok=True)
    permissions = _permissions_of(real)
    # `secrets.token_hex(4)` gives eight random characters.
    unfinished = real.with_name(f"{real.name}.{secrets.token_hex(4)}.part")
    # The temporary file is made here, and only if no file has that name yet
    # ("O_EXCL"). With what permissions it is made:
    #   0o600  its owner alone may read and write it: where a file is
    #          replaced, until the permissions of that file are set below;
    #   0o666  everybody may: for a new file. The system takes away from
    #          this what the account's settings say, as for any new file,
    #          which usually leaves 0o644 or 0o664.
    made_with = 0o600 if permissions is not None else 0o666
    descriptor = os.open(unfinished, os.O_WRONLY | os.O_CREAT | os.O_EXCL, made_with)
    try:
        with open(descriptor, "wb") as file:  # `with` closes it, also after an error
            if permissions is not None:
                os.fchmod(descriptor, permissions)
            file.write(content)
        unfinished.replace(real)  # rename
    finally:
        # If something went wrong before the rename, remove the leftover.
        unfinished.unlink(missing_ok=True)
    if real != target:
        log.debug("%s is a link: the file it leads to was written, %s", target, real)


def file_behind(path: Path) -> Path:
    """Return the file that ``path`` names: what it leads to if it is a link, else ``path``.

    A link (a "symbolic link") is a name that leads to another file, which
    may lie in another folder: people keep a settings file in one folder
    for all their programs and put a link where each program looks.
    Whoever writes a file by its name, or takes it away again, means the
    file and not the link.

    The link is followed to its end, through further links too. What a
    link leads to need not be there yet: its place is returned all the
    same. Links that lead in a circle have no end: such a link is returned
    as it is, and whatever is then done with it fails in the system's own
    words ("Too many levels of symbolic links").
    """

    if not path.is_symlink():
        return path
    return Path(os.path.realpath(path))


def _permissions_of(file: Path) -> int | None:
    """Return the permissions of ``file``, or ``None`` if no such file is there.

    They are the part of a file's mode that ``chmod`` sets: who may read
    it, write it and run it. For example 0o600: its owner may read and
    write it, and nobody else may do anything.

    ``None`` as well for what is there but is no ordinary file, such as a
    folder: nothing can be written in the place of one, and the writing
    fails further on.
    """

    try:
        mode = file.stat().st_mode
    except FileNotFoundError:
        return None
    return stat.S_IMODE(mode) if stat.S_ISREG(mode) else None


# What is said of a file that holds bytes which are not UTF-8. It follows
# "cannot read FILE: " in a message.
NOT_UTF_8 = "it is not text in UTF-8; if it was saved in another encoding, save it again as UTF-8"


def read_text_file(path: Path, error_class: type[SemanticAgentError]) -> str:
    """Return the text of the file ``path``. The tool's text files are all UTF-8.

    A file that cannot be read is a mistake a person can put right, and not
    a bug: its permissions are wrong, or an editor saved it in another
    encoding. So both become an error of the kind ``error_class``, which is
    the error class of the part of the program that reads the file (for
    example ``BlockError`` for a block file). The message names the file.

    A file that is not there is left to the caller. In most places that is
    no mistake: it means "nothing yet".

    Raises:
        FileNotFoundError: if there is no such file.
        error_class: if the file cannot be read, or is not text in UTF-8.
    """

    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise  # for the caller: see above
    except OSError as error:
        msg = f"cannot read {path}: {error.strerror or error}"
        raise error_class(msg) from error
    except UnicodeDecodeError as error:
        msg = f"cannot read {path}: {NOT_UTF_8}"
        raise error_class(msg) from error


def _outermost_xml_element(content: bytes) -> tuple[str, list[str]] | None:
    """Return the outermost element of an XML file: its name, and the names of its attributes.

    None means that ``content`` is not XML, or that its beginning cannot be
    read as XML. Each name is returned with its namespace written out, for
    example ``{http://www.w3.org/2002/07/owl#}Ontology``. An XML parser finds
    it: the parser knows the encoding of the file, and passes over the
    declaration, the comments and the DOCTYPE that may stand before the
    element.
    """

    try:
        # The parser reports "start" each time it has read an opening tag. The
        # first one is that of the outermost element. We return at once, so
        # the rest of the file is not read.
        for _event, element in ElementTree.iterparse(io.BytesIO(content), events=("start",)):
            name: str = element.tag
            return name, list(element.attrib)
    except (ElementTree.ParseError, ValueError, LookupError):
        # Not XML, or not well-formed. (ValueError and LookupError are how the
        # parser reports an encoding it cannot read.)
        return None
    return None  # the parser reported no element


def _looks_like_owl_xml(beginning: str) -> bool:
    """Return True if an XML file that starts with ``beginning`` is OWL/XML.

    This goes by the words of the file, and is only asked when
    ``_outermost_xml_element`` could not name the outermost element. The two
    XML formats can be told apart by that element:

    * RDF/XML starts with ``<rdf:RDF ...>``
    * OWL/XML starts with ``<Ontology ...>``
    """

    position = beginning.find("<Ontology")
    if position == -1:
        return False  # no <Ontology ...> element at all

    # An RDF/XML file may also contain an <Ontology> element, but only inside
    # <rdf:RDF>. So it is OWL/XML only if no "RDF" appears before it.
    return "RDF" not in beginning[:position]
