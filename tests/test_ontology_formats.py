"""Tests that ontologies are read from every supported file format.

The same tiny ontology is written out below in four formats. Whatever the
format, loading it must give the same result: two classes, Paper and Review,
where every Review reviews some Paper.

The last tests are about a file that is saved anew while it is being read,
and about how a file is saved (``write_safely``): two writers at once, the
permissions of the file, and a name that is a link.
"""

import os
import stat
from pathlib import Path

import pytest
from rdflib import OWL, RDF, Graph
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.ontology import (
    OntologyError,
    Removal,
    fingerprint_of,
    load_graph,
    load_ontology,
    rdf_version_of,
    write_removals,
)
from semantic_agent.ontology.formats import detect_format, file_behind, write_safely
from semantic_agent.workspace import Workspace, manifest_path

runner = CliRunner()

PAPER = "http://example.org/x#Paper"
REVIEW = "http://example.org/x#Review"

RDF_XML = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Ontology rdf:about="http://example.org/x"/>
  <owl:Class rdf:about="http://example.org/x#Paper"/>
  <owl:ObjectProperty rdf:about="http://example.org/x#reviews"/>
  <owl:Class rdf:about="http://example.org/x#Review">
    <rdfs:subClassOf>
      <owl:Restriction>
        <owl:onProperty rdf:resource="http://example.org/x#reviews"/>
        <owl:someValuesFrom rdf:resource="http://example.org/x#Paper"/>
      </owl:Restriction>
    </rdfs:subClassOf>
  </owl:Class>
</rdf:RDF>
"""

OWL_XML = """\
<?xml version="1.0"?>
<Ontology xmlns="http://www.w3.org/2002/07/owl#" ontologyIRI="http://example.org/x">
  <Prefix name="" IRI="http://example.org/x#"/>
  <Declaration><Class IRI="http://example.org/x#Paper"/></Declaration>
  <Declaration><Class IRI="http://example.org/x#Review"/></Declaration>
  <Declaration><ObjectProperty IRI="http://example.org/x#reviews"/></Declaration>
  <SubClassOf>
    <Class IRI="http://example.org/x#Review"/>
    <ObjectSomeValuesFrom>
      <ObjectProperty IRI="http://example.org/x#reviews"/>
      <Class IRI="http://example.org/x#Paper"/>
    </ObjectSomeValuesFrom>
  </SubClassOf>
</Ontology>
"""

FUNCTIONAL = """\
Prefix(:=<http://example.org/x#>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)
Ontology(<http://example.org/x>
Declaration(Class(:Paper))
Declaration(Class(:Review))
Declaration(ObjectProperty(:reviews))
SubClassOf(:Review ObjectSomeValuesFrom(:reviews :Paper))
)
"""

MANCHESTER = """\
Prefix: : <http://example.org/x#>
Ontology: <http://example.org/x>
ObjectProperty: :reviews
Class: :Paper
Class: :Review
    SubClassOf: :reviews some :Paper
"""


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` containing ``text`` and return the path."""

    path.write_text(text, encoding="utf-8")
    return path


# Each entry: the file name to use, the file's text, and the format we expect
# `detect_format` to report. Two entries use the ending ".owl" on purpose: the
# ending alone does not say whether such a file is RDF/XML or OWL/XML.
FORMAT_CASES = [
    pytest.param("x.owl", RDF_XML, "rdfxml", id="rdf-xml-as-owl"),
    pytest.param("x.owl", OWL_XML, "owx", id="owl-xml-as-owl"),
    pytest.param("x.owx", OWL_XML, "owx", id="owl-xml"),
    pytest.param("x.ofn", FUNCTIONAL, "ofn", id="functional"),
    pytest.param("x.owl", FUNCTIONAL, "ofn", id="functional-as-owl"),
    pytest.param("x.omn", MANCHESTER, "omn", id="manchester"),
    pytest.param("x.owl", MANCHESTER, "omn", id="manchester-as-owl"),
]


@pytest.mark.parametrize(("file_name", "text", "expected_format"), FORMAT_CASES)
def test_format_is_detected(file_name: str, text: str, expected_format: str) -> None:
    assert detect_format(Path(file_name), text.encode()) == expected_format


@pytest.mark.parametrize(("file_name", "text", "expected_format"), FORMAT_CASES)
def test_every_format_gives_the_same_records(
    tmp_path: Path, file_name: str, text: str, expected_format: str
) -> None:
    del expected_format  # not needed in this test

    ontology = load_ontology(write(tmp_path / file_name, text))

    assert list(ontology.classes) == [PAPER, REVIEW]
    assert ontology.iri == "http://example.org/x"
    review = ontology.classes[REVIEW]
    assert [expression.text() for expression in review.superclass_expressions] == [
        "reviews some Paper"
    ]


# ----- a file ending that does not say the format: the contents decide ---------------
#
# For an XML file the outermost element decides, whatever stands before it and
# whatever prefix the file uses for it. For the other formats, what the file
# begins with decides, after its opening comments.

# Comments as a person may write them at the top of a file. A line of each
# looks like the start of another format: Manchester and functional syntax.
MANCHESTER_LIKE_COMMENT = """\
<!--
Ontology: Pizza
-->
"""
FUNCTIONAL_LIKE_COMMENT = """\
<!--
Prefix(:=<http://example.org/x#>) was the prefix in the first version.
-->
"""

# A comment longer than the few thousand characters one might think enough.
LONG_COMMENT = "<!-- " + "a long licence text " * 400 + "-->\n"

# RDF/XML and OWL/XML again, with other prefixes than the usual ones.
RDF_XML_WITH_ANOTHER_PREFIX = """\
<r:RDF xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
       xmlns:s="http://www.w3.org/2000/01/rdf-schema#"
       xmlns:o="http://www.w3.org/2002/07/owl#">
  <o:Ontology r:about="http://example.org/x"/>
  <o:Class r:about="http://example.org/x#Paper"/>
  <o:ObjectProperty r:about="http://example.org/x#reviews"/>
  <o:Class r:about="http://example.org/x#Review">
    <s:subClassOf>
      <o:Restriction>
        <o:onProperty r:resource="http://example.org/x#reviews"/>
        <o:someValuesFrom r:resource="http://example.org/x#Paper"/>
      </o:Restriction>
    </s:subClassOf>
  </o:Class>
</r:RDF>
"""

# RDF/XML as Protege writes it: the namespaces are given through entities.
RDF_XML_WITH_ENTITIES = """\
<?xml version="1.0"?>
<!DOCTYPE rdf:RDF [
    <!ENTITY owl "http://www.w3.org/2002/07/owl#" >
    <!ENTITY rdfs "http://www.w3.org/2000/01/rdf-schema#" >
    <!ENTITY rdf "http://www.w3.org/1999/02/22-rdf-syntax-ns#" >
]>
<rdf:RDF xmlns:rdf="&rdf;" xmlns:rdfs="&rdfs;" xmlns:owl="&owl;">
  <owl:Ontology rdf:about="http://example.org/x"/>
  <owl:Class rdf:about="http://example.org/x#Paper"/>
  <owl:ObjectProperty rdf:about="http://example.org/x#reviews"/>
  <owl:Class rdf:about="http://example.org/x#Review">
    <rdfs:subClassOf>
      <owl:Restriction>
        <owl:onProperty rdf:resource="http://example.org/x#reviews"/>
        <owl:someValuesFrom rdf:resource="http://example.org/x#Paper"/>
      </owl:Restriction>
    </rdfs:subClassOf>
  </owl:Class>
</rdf:RDF>
"""

XML_DECLARATION = '<?xml version="1.0"?>\n'

# Turtle whose text has a line that begins like Manchester syntax.
TURTLE_WITH_A_MISLEADING_LINE = """\
@prefix : <http://example.org/x#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://example.org/x> a owl:Ontology ; rdfs:comment \"\"\"A note of several lines.
Ontology: this one.
\"\"\" .
:Paper a owl:Class .
:reviews a owl:ObjectProperty .
:Review a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :reviews ; owl:someValuesFrom :Paper ] .
"""

# Each entry: the file's text and the format we expect. Every file is saved
# under the ending ".owl", and holds the same ontology as the files above.
UNCLEAR_ENDING_CASES = [
    pytest.param(
        XML_DECLARATION + MANCHESTER_LIKE_COMMENT + RDF_XML.removeprefix(XML_DECLARATION),
        "rdfxml",
        id="rdf-xml-after-a-comment-like-manchester",
    ),
    pytest.param(
        XML_DECLARATION + FUNCTIONAL_LIKE_COMMENT + RDF_XML.removeprefix(XML_DECLARATION),
        "rdfxml",
        id="rdf-xml-after-a-comment-like-functional",
    ),
    pytest.param(
        XML_DECLARATION
        + "<!-- Converted from RDF by hand. -->\n"
        + OWL_XML.removeprefix(XML_DECLARATION),
        "owx",
        id="owl-xml-after-a-comment-that-says-rdf",
    ),
    pytest.param(
        XML_DECLARATION + LONG_COMMENT + OWL_XML.removeprefix(XML_DECLARATION),
        "owx",
        id="owl-xml-after-a-long-comment",
    ),
    pytest.param(
        XML_DECLARATION + LONG_COMMENT + RDF_XML.removeprefix(XML_DECLARATION),
        "rdfxml",
        id="rdf-xml-after-a-long-comment",
    ),
    pytest.param(RDF_XML_WITH_ANOTHER_PREFIX, "rdfxml", id="rdf-xml-with-another-prefix"),
    pytest.param(RDF_XML_WITH_ENTITIES, "rdfxml", id="rdf-xml-with-entities"),
    pytest.param(TURTLE_WITH_A_MISLEADING_LINE, "turtle", id="turtle-with-a-misleading-line"),
    pytest.param(
        "# Ontology: a comment of the file itself\n\n" + FUNCTIONAL,
        "ofn",
        id="functional-after-a-comment",
    ),
    pytest.param(
        "# Prefix(:=<http://example.org/other#>)\n" + MANCHESTER,
        "omn",
        id="manchester-after-a-comment",
    ),
]


@pytest.mark.parametrize(("text", "expected_format"), UNCLEAR_ENDING_CASES)
def test_the_contents_decide_the_format_of_an_owl_file(
    tmp_path: Path, text: str, expected_format: str
) -> None:
    source = write(tmp_path / "x.owl", text)

    assert detect_format(source, text.encode()) == expected_format

    # And the file is read as what it is: the same ontology as in every format.
    ontology = load_ontology(source)
    assert list(ontology.classes) == [PAPER, REVIEW]
    assert ontology.iri == "http://example.org/x"
    review = ontology.classes[REVIEW]
    assert [expression.text() for expression in review.superclass_expressions] == [
        "reviews some Paper"
    ]


def test_owl_xml_is_known_by_its_outermost_element_whatever_its_prefix() -> None:
    owl_xml = (
        '<o:Ontology xmlns:o="http://www.w3.org/2002/07/owl#" ontologyIRI="http://example.org/x">\n'
        '  <o:Declaration><o:Class IRI="http://example.org/x#Paper"/></o:Declaration>\n'
        "</o:Ontology>\n"
    )

    assert detect_format(Path("x.owl"), owl_xml.encode()) == "owx"


# RDF/XML may leave <rdf:RDF> out when the file describes one thing. An
# ontology that is only a header is then written like this: the outermost
# element has the same name as that of OWL/XML, and says "rdf:about".
RDF_XML_WITHOUT_RDF_ELEMENT = """\
<?xml version="1.0"?>
<owl:Ontology xmlns:owl="http://www.w3.org/2002/07/owl#"
              xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
              xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
              rdf:about="http://example.org/x">
  <rdfs:label>A small ontology</rdfs:label>
</owl:Ontology>
"""


def test_rdf_xml_whose_outermost_element_is_the_ontology_is_read_as_rdf_xml(
    tmp_path: Path,
) -> None:
    assert detect_format(Path("x.owl"), RDF_XML_WITHOUT_RDF_ELEMENT.encode()) == "rdfxml"

    source = tmp_path / "x.owl"
    source.write_text(RDF_XML_WITHOUT_RDF_ELEMENT, encoding="utf-8")
    assert load_ontology(source).iri == "http://example.org/x"
    # OWL/XML is still known: its <Ontology> carries nothing of RDF.
    assert detect_format(Path("x.owl"), OWL_XML.encode()) == "owx"


def test_xml_in_another_encoding_is_known_by_its_outermost_element() -> None:
    declaration = '<?xml version="1.0" encoding="UTF-16"?>\n'
    owl_xml = declaration + OWL_XML.removeprefix(XML_DECLARATION)
    rdf_xml = declaration + RDF_XML.removeprefix(XML_DECLARATION)

    assert detect_format(Path("x.owl"), owl_xml.encode("utf-16")) == "owx"
    assert detect_format(Path("x.xml"), rdf_xml.encode("utf-16")) == "rdfxml"


def test_owl_xml_with_an_empty_line_before_its_declaration_is_still_read(tmp_path: Path) -> None:
    # Not well-formed XML, so no XML parser names its outermost element; but
    # the reader of OWL/XML accepts it. The words at the start then decide.
    source = write(tmp_path / "x.owl", "\n" + OWL_XML)

    assert detect_format(source, source.read_bytes()) == "owx"
    assert list(load_ontology(source).classes) == [PAPER, REVIEW]


def test_rdf_file_is_used_as_it_is(tmp_path: Path) -> None:
    source = write(tmp_path / "x.owl", RDF_XML)

    assert rdf_version_of(source, tmp_path / "converted") == source
    assert not (tmp_path / "converted").exists()  # nothing was converted


def test_owl_only_file_is_converted_once(tmp_path: Path) -> None:
    source = write(tmp_path / "x.ofn", FUNCTIONAL)
    folder = tmp_path / "converted"

    converted = rdf_version_of(source, folder)

    assert converted.parent == folder
    assert converted.suffix == ".nt"  # N-Triples: one triple per line
    assert "<http://example.org/x#Paper>" in converted.read_text(encoding="utf-8")

    # A second call finds the earlier result and returns the same file.
    assert rdf_version_of(source, folder) == converted
    assert len(list(folder.iterdir())) == 1


def test_broken_owl_only_file_is_reported(tmp_path: Path) -> None:
    source = write(tmp_path / "broken.ofn", "Ontology( this is not finished")

    with pytest.raises(OntologyError, match="cannot convert"):
        rdf_version_of(source, tmp_path / "converted")

    # No half-written file is left behind.
    assert list((tmp_path / "converted").glob("*")) == []


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_up_loads_a_functional_syntax_file(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    root = endpoint_workspace.root
    write(root / "x.ofn", FUNCTIONAL)
    with manifest_path(root).open("a", encoding="utf-8") as manifest:
        manifest.write('[ontologies.x]\nsource = "x.ofn"\n')

    result = runner.invoke(app, ["endpoint", "up", "--project", str(root)])

    assert result.exit_code == 0
    assert "loaded x: " in result.output
    assert " 0 triples" not in result.output  # something really was loaded
    assert driver.status().running is True


def test_turtle_file_with_a_misleading_ending_is_still_read(tmp_path: Path) -> None:
    # Some projects save Turtle under the ending ".owl". The contents decide.
    turtle = (
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://example.org/x#Paper> a owl:Class .\n"
    )
    source = write(tmp_path / "x.owl", turtle)

    assert detect_format(source, turtle.encode()) == "turtle"
    assert list(load_ontology(source).classes) == [PAPER]

    # For the endpoint, a copy with a truthful ending is made.
    copy = rdf_version_of(source, tmp_path / "converted")
    assert copy.suffix == ".ttl"
    assert copy.read_text(encoding="utf-8") == turtle


# ----- JSON-LD: one graph, or several named ones --------------------------------------

# The class Paper, in the default graph of the file...
JSON_LD = """\
{
  "@context": {"owl": "http://www.w3.org/2002/07/owl#"},
  "@graph": [
    {"@id": "http://example.org/x#Paper", "@type": "owl:Class"}
  ]
}
"""

# ...and in a graph with a name of its own: the "@id" beside "@graph".
JSON_LD_WITH_A_NAMED_GRAPH = """\
{
  "@context": {"owl": "http://www.w3.org/2002/07/owl#"},
  "@id": "http://example.org/graph1",
  "@graph": [
    {"@id": "http://example.org/x#Paper", "@type": "owl:Class"}
  ]
}
"""


def test_json_ld_is_read(tmp_path: Path) -> None:
    ontology = load_ontology(write(tmp_path / "x.jsonld", JSON_LD))

    assert list(ontology.classes) == [PAPER]


def test_json_ld_with_statements_in_a_named_graph_is_refused(tmp_path: Path) -> None:
    # An ontology is one graph here. Read as one, this file would be an
    # ontology of no classes, and nothing would say that Paper was left out.
    source = write(tmp_path / "x.jsonld", JSON_LD_WITH_A_NAMED_GRAPH)

    with pytest.raises(OntologyError) as refusal:
        load_ontology(source)

    assert "holds statements in a named graph (<http://example.org/graph1>)" in str(refusal.value)
    assert "Write the file without named graphs" in str(refusal.value)


def test_json_ld_with_a_named_graph_beside_other_statements_is_refused(tmp_path: Path) -> None:
    # Paper is in the default graph, Review in a named one.
    source = write(
        tmp_path / "x.jsonld",
        """\
{
  "@context": {"owl": "http://www.w3.org/2002/07/owl#"},
  "@graph": [
    {"@id": "http://example.org/x#Paper", "@type": "owl:Class"},
    {
      "@id": "http://example.org/graph1",
      "@graph": [{"@id": "http://example.org/x#Review", "@type": "owl:Class"}]
    }
  ]
}
""",
    )

    with pytest.raises(OntologyError, match="holds statements in a named graph"):
        load_ontology(source)


# ----- a file that is saved anew while it is being read -------------------------
#
# You may save your file in an editor at the very moment the tool reads it,
# and another program may accept a change at that moment. What the tool
# returns must then be one state of the files: the statements and the
# fingerprint of the same bytes.

ONLY_PAPER_TTL = "<http://example.org/x#Paper> a <http://www.w3.org/2002/07/owl#Class> .\n"
ONLY_REVIEW_TTL = "<http://example.org/x#Review> a <http://www.w3.org/2002/07/owl#Class> .\n"
ONLY_PAPER_OFN = (
    "Prefix(:=<http://example.org/x#>)\nOntology(<http://example.org/x>\n"
    "Declaration(Class(:Paper))\n)\n"
)
ONLY_REVIEW_OFN = ONLY_PAPER_OFN.replace(":Paper", ":Review")


def save_anew_after_the_first_read(
    monkeypatch: pytest.MonkeyPatch, file: Path, new_text: str
) -> None:
    """Arrange that ``file`` holds ``new_text`` as soon as its bytes have been read once."""

    read_bytes = Path.read_bytes
    saved: list[bool] = []

    def read_and_then_save(path: Path) -> bytes:
        content = read_bytes(path)
        if path == file and not saved:
            saved.append(True)
            file.write_text(new_text, encoding="utf-8")
        return content

    monkeypatch.setattr(Path, "read_bytes", read_and_then_save)


def classes_in(graph: Graph) -> list[str]:
    """Return the IRIs of the classes a graph declares, sorted."""

    return sorted(str(subject) for subject in graph.subjects(RDF.type, OWL.Class))


@pytest.mark.parametrize(
    ("file_name", "old_text", "new_text"),
    [
        pytest.param("x.ttl", ONLY_PAPER_TTL, ONLY_REVIEW_TTL, id="turtle"),
        pytest.param("x.owl", ONLY_PAPER_TTL, ONLY_REVIEW_TTL, id="turtle-as-owl"),
        pytest.param("x.ofn", ONLY_PAPER_OFN, ONLY_REVIEW_OFN, id="functional"),
    ],
)
def test_a_file_saved_anew_while_it_is_read_gives_the_old_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_name: str, old_text: str, new_text: str
) -> None:
    source = write(tmp_path / file_name, old_text)
    old_fingerprint = fingerprint_of(source)
    save_anew_after_the_first_read(monkeypatch, source, new_text)

    graph, fingerprint = load_graph(source)

    assert source.read_text(encoding="utf-8") == new_text  # it was saved anew meanwhile
    # Both the statements and the fingerprint are those of the bytes that were read.
    assert classes_in(graph) == [PAPER]
    assert fingerprint == old_fingerprint


def test_a_removed_list_written_anew_while_it_is_read_gives_the_old_list_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write(tmp_path / "x.ttl", ONLY_PAPER_TTL + ONLY_REVIEW_TTL)
    removed = tmp_path / "x.removed.json"
    review_is_a_class = Removal(
        kind="statement", subject=REVIEW, predicate=str(RDF.type), object=str(OWL.Class)
    )
    write_removals(removed, [review_is_a_class])
    old_fingerprint = fingerprint_of(source, None, removed)
    # While the list is read, another program writes a list that takes nothing out.
    save_anew_after_the_first_read(monkeypatch, removed, '{"removals": []}\n')

    graph, fingerprint = load_graph(source, None, removed)

    # The statements are those of the old list, and so is the fingerprint.
    assert classes_in(graph) == [PAPER]
    assert fingerprint == old_fingerprint


# ----- writing a file safely ---------------------------------------------------


def test_two_writers_of_one_file_do_not_share_a_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "block.json"
    rename = Path.replace
    writers = []

    def rename_after_a_second_writer(unfinished: Path, final: Path) -> Path:
        # The first writer has written its temporary file and is about to
        # rename it. At this moment a second writer writes the same file,
        # from start to finish.
        writers.append(unfinished.name)
        if len(writers) == 1:
            write_safely(target, b"from the second writer")
        return rename(unfinished, final)

    monkeypatch.setattr(Path, "replace", rename_after_a_second_writer)

    # With one temporary file for both, the second writer would rename the
    # first one's file away, and the first one's own rename would fail.
    write_safely(target, b"from the first writer")

    assert writers[0] != writers[1]  # each had a temporary file of its own
    assert target.read_bytes() == b"from the first writer"  # it renamed last
    assert [path.name for path in tmp_path.iterdir()] == ["block.json"]  # nothing is left over


# A rename puts a new file in the place of the old one. Two things of the old
# file are kept all the same: its permissions, and that its name was a link.


def permissions_of(path: Path) -> int:
    """The permissions of a file as ``chmod`` sets them, such as 0o600."""

    return stat.S_IMODE(path.stat().st_mode)


def left_over(folder: Path) -> list[Path]:
    """The temporary files of ``write_safely`` that are still in ``folder`` or below it."""

    return [path for path in folder.rglob("*") if path.name.endswith(".part")]


# 0o666 and 0o777 are more open than the usual permissions of a new file on
# any machine, and 0o444 and 0o400 more closed: none of them is kept by chance.
@pytest.mark.parametrize("permissions", [0o600, 0o700, 0o640, 0o666, 0o777, 0o444, 0o400], ids=oct)
def test_a_file_that_is_written_again_keeps_its_permissions(
    tmp_path: Path, permissions: int
) -> None:
    target = tmp_path / "config.toml"
    target.write_bytes(b"old")
    target.chmod(permissions)

    write_safely(target, b"new")

    # Also a file that its owner may only read is replaced: a rename asks
    # the folder, not the file. It stays one that may only be read.
    assert target.read_bytes() == b"new"
    assert permissions_of(target) == permissions


def test_a_new_file_gets_the_usual_permissions(tmp_path: Path) -> None:
    # The usual ones: those of a file that is made in the plain way.
    plain = tmp_path / "plain.txt"
    plain.write_bytes(b"made in the plain way")

    write_safely(tmp_path / "new.txt", b"new")

    assert permissions_of(tmp_path / "new.txt") == permissions_of(plain)


@pytest.mark.parametrize("permissions", [0o600, 0o640, 0o666], ids=oct)
def test_the_new_text_is_at_no_moment_open_to_more_people_than_the_old_file_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permissions: int
) -> None:
    target = tmp_path / "models.toml"
    target.write_bytes(b"old")
    target.chmod(permissions)
    set_permissions = os.fchmod
    seen = []

    def look_at_the_temporary_file(descriptor: int, wanted: int) -> None:
        # What the temporary file is like at the moment its permissions
        # are set: how much it holds, and who else than its owner may
        # read or write it (0o077 are the bits of everybody else).
        file = os.fstat(descriptor)
        seen.append((file.st_size, stat.S_IMODE(file.st_mode) & 0o077, wanted))
        set_permissions(descriptor, wanted)

    monkeypatch.setattr(os, "fchmod", look_at_the_temporary_file)

    write_safely(target, b"a text that is not for everybody")

    # The permissions are set once: on a file that was still empty, and
    # that nobody but its owner could open until then.
    assert seen == [(0, 0, permissions)]
    assert permissions_of(target) == permissions


LINKS = pytest.mark.parametrize(
    "how", ["by its full path", "counted from the link's own folder", "through a second link"]
)


def a_settings_file_behind_a_link(folder: Path, how: str) -> tuple[Path, Path]:
    """Make a file in the folder ``dotfiles`` and a link to it in the folder ``home``.

    That is how somebody has it who keeps the settings of all programs in
    one folder. Returns the link and the file.
    """

    kept = folder / "dotfiles" / "semantic-agent.toml"
    kept.parent.mkdir()
    kept.write_bytes(b"old")
    kept.chmod(0o600)
    (folder / "home").mkdir()
    link = folder / "home" / "config.toml"
    if how == "by its full path":
        link.symlink_to(kept)
    elif how == "counted from the link's own folder":
        link.symlink_to(Path("..") / "dotfiles" / "semantic-agent.toml")
    else:
        second = folder / "home" / "second.toml"
        second.symlink_to(kept)
        link.symlink_to(second)
    return link, kept


@LINKS
def test_a_link_stays_a_link_and_the_file_it_leads_to_is_written(tmp_path: Path, how: str) -> None:
    link, kept = a_settings_file_behind_a_link(tmp_path, how)

    write_safely(link, b"new")

    # Renamed over the link, the new file would have taken its place, and
    # the file in `dotfiles` would still hold the old text.
    assert link.is_symlink()
    assert kept.read_bytes() == b"new"
    assert link.read_bytes() == b"new"
    assert permissions_of(kept) == 0o600
    assert not kept.is_symlink()
    assert left_over(tmp_path) == []


@LINKS
def test_the_file_behind_a_link_is_where_the_link_leads(tmp_path: Path, how: str) -> None:
    link, kept = a_settings_file_behind_a_link(tmp_path, how)

    assert file_behind(link) == kept
    # A name that is no link is the file itself, as it was given.
    assert file_behind(kept) is kept


def test_a_link_to_a_file_that_is_not_there_yet_gets_that_file(tmp_path: Path) -> None:
    # Neither the folder nor the file is there.
    meant = tmp_path / "dotfiles" / "semantic-agent.toml"
    link = tmp_path / "config.toml"
    link.symlink_to(meant)

    write_safely(link, b"new")

    assert link.is_symlink()
    assert meant.read_bytes() == b"new"
    assert left_over(tmp_path) == []


def test_links_that_lead_in_a_circle_cannot_be_written(tmp_path: Path) -> None:
    one, other = tmp_path / "one.toml", tmp_path / "other.toml"
    one.symlink_to(other)
    other.symlink_to(one)

    with pytest.raises(OSError, match="Too many levels of symbolic links"):
        write_safely(one, b"new")

    # Both are as they were, and nothing is left over.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one.toml", "other.toml"]
    assert one.is_symlink()
    assert other.is_symlink()


def test_a_link_to_a_folder_is_no_file_to_write(tmp_path: Path) -> None:
    folder = tmp_path / "notes"
    folder.mkdir()
    link = tmp_path / "notes.md"
    link.symlink_to(folder, target_is_directory=True)

    with pytest.raises(OSError, match="Is a directory"):
        write_safely(link, b"new")

    assert link.is_symlink()
    assert folder.is_dir()
    assert left_over(tmp_path) == []


def test_a_write_that_fails_leaves_the_file_its_permissions_and_the_link_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link, kept = a_settings_file_behind_a_link(tmp_path, "by its full path")

    def no_room(_unfinished: Path, _final: Path) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "replace", no_room)

    with pytest.raises(OSError, match="No space left on device"):
        write_safely(link, b"new")

    assert link.is_symlink()
    assert kept.read_bytes() == b"old"
    assert permissions_of(kept) == 0o600
    assert left_over(tmp_path) == []
