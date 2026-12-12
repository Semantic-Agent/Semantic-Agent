"""Tests for reading an ontology file into records, and for the inspect command.

Each test writes a small ontology into a temporary folder (``tmp_path``),
loads it, and checks the records that come out.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import Label, OntologyError, load_ontology
from semantic_agent.workspace import write_manifest

runner = CliRunner()

# A small ontology about people and papers, written in Turtle.
# It has two classes, three properties, labels in English and Chinese,
# and one class (Author) with a parent (Person).
PEOPLE_TTL = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix ex: <http://example.org/people#> .

ex:Person a owl:Class ;
    rdfs:label "Person"@en, "人"@zh ;
    rdfs:comment "A human being."@en .

ex:Author a owl:Class ;
    rdfs:label "Author"@en ;
    rdfs:subClassOf ex:Person .

ex:knows a owl:ObjectProperty ;
    rdfs:label "knows"@en ;
    rdfs:domain ex:Person ;
    rdfs:range ex:Person .

ex:hasName a owl:DatatypeProperty ;
    rdfs:domain ex:Person ;
    rdfs:range xsd:string .

ex:relatedTo a rdf:Property .
"""

PERSON = "http://example.org/people#Person"
AUTHOR = "http://example.org/people#Author"
KNOWS = "http://example.org/people#knows"
HAS_NAME = "http://example.org/people#hasName"
RELATED_TO = "http://example.org/people#relatedTo"


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` containing ``text`` and return the path."""

    path.write_text(text, encoding="utf-8")
    return path


def test_classes_are_found_with_their_parents(tmp_path: Path) -> None:
    ontology = load_ontology(write(tmp_path / "people.ttl", PEOPLE_TTL))

    assert list(ontology.classes) == [AUTHOR, PERSON]  # sorted by IRI
    assert ontology.classes[AUTHOR].parents == (PERSON,)
    assert ontology.classes[PERSON].parents == ()


def test_labels_are_kept_in_every_language(tmp_path: Path) -> None:
    ontology = load_ontology(write(tmp_path / "people.ttl", PEOPLE_TTL))
    person = ontology.classes[PERSON]

    assert person.labels == (Label("Person", "en"), Label("人", "zh"))
    assert person.label() == "Person"  # English is the default
    assert person.label("zh") == "人"
    assert person.definition == "A human being."


def test_something_without_a_label_is_shown_by_the_end_of_its_iri(tmp_path: Path) -> None:
    ontology = load_ontology(write(tmp_path / "people.ttl", PEOPLE_TTL))

    assert ontology.properties[HAS_NAME].labels == ()
    assert ontology.properties[HAS_NAME].label() == "hasName"


def test_properties_are_found_with_kind_domain_and_range(tmp_path: Path) -> None:
    ontology = load_ontology(write(tmp_path / "people.ttl", PEOPLE_TTL))

    knows = ontology.properties[KNOWS]
    assert knows.kind == "object"
    assert knows.domains == (PERSON,)
    assert knows.ranges == (PERSON,)

    assert ontology.properties[HAS_NAME].kind == "data"
    assert ontology.properties[HAS_NAME].ranges == ("http://www.w3.org/2001/XMLSchema#string",)

    # Declared only as rdf:Property, so we cannot tell what kind it is.
    assert ontology.properties[RELATED_TO].kind == "unknown"


def test_skos_concepts_are_read_like_classes(tmp_path: Path) -> None:
    vocabulary = """\
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <http://example.org/instruments#> .

ex:Instrument a skos:Concept ; skos:prefLabel "instrument"@en .
ex:Guqin a skos:Concept ;
    skos:prefLabel "guqin"@en, "古琴"@zh ;
    skos:definition "A plucked seven-string instrument."@en ;
    skos:broader ex:Instrument .
"""
    ontology = load_ontology(write(tmp_path / "instruments.ttl", vocabulary))
    guqin = ontology.classes["http://example.org/instruments#Guqin"]

    assert guqin.label("zh") == "古琴"
    assert guqin.definition == "A plucked seven-string instrument."
    assert guqin.parents == ("http://example.org/instruments#Instrument",)


def test_fingerprint_changes_only_when_the_file_changes(tmp_path: Path) -> None:
    first = load_ontology(write(tmp_path / "a.ttl", PEOPLE_TTL))
    same = load_ontology(write(tmp_path / "b.ttl", PEOPLE_TTL))
    different = load_ontology(write(tmp_path / "c.ttl", PEOPLE_TTL + "\n# a comment\n"))

    assert first.content_hash == same.content_hash
    assert first.content_hash != different.content_hash


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(OntologyError, match="cannot read"):
        load_ontology(tmp_path / "nowhere.ttl")


def test_file_that_is_not_rdf_is_reported(tmp_path: Path) -> None:
    with pytest.raises(OntologyError, match="cannot parse"):
        load_ontology(write(tmp_path / "broken.ttl", "this is not turtle\n"))


def test_owl_file_in_rdf_xml_format_is_read(tmp_path: Path) -> None:
    # This is how most ".owl" files are written, including the OAEI ones.
    rdf_xml = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xml:base="http://example.org/conf">
  <owl:Ontology rdf:about=""/>
  <owl:Class rdf:ID="Paper"/>
  <owl:Class rdf:ID="Review"><rdfs:subClassOf rdf:resource="#Paper"/></owl:Class>
</rdf:RDF>
"""
    ontology = load_ontology(write(tmp_path / "conf.owl", rdf_xml))

    assert list(ontology.classes) == [
        "http://example.org/conf#Paper",
        "http://example.org/conf#Review",
    ]
    assert ontology.classes["http://example.org/conf#Review"].parents == (
        "http://example.org/conf#Paper",
    )


# ----- relative IRIs ------------------------------------------------------------------
#
# A relative IRI such as <#Book> is completed with the address of the file it
# is in: its "base". A file that does not say what its base is would get the
# place where it happens to lie, so the same file would name its things
# differently in another folder or on another machine. Such a file is refused.

# The class Book, named by a relative IRI, in every format that can do so.
RELATIVE_TTL = """\
@prefix : <#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
"""
RELATIVE_RDF_XML = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="#Book"/>
</rdf:RDF>
"""
RELATIVE_JSON_LD = """\
{
  "@context": {"owl": "http://www.w3.org/2002/07/owl#"},
  "@graph": [{"@id": "#Book", "@type": "owl:Class"}]
}
"""
RELATIVE_OWL_XML = """\
<?xml version="1.0"?>
<Ontology xmlns="http://www.w3.org/2002/07/owl#">
  <Declaration><Class IRI="#Book"/></Declaration>
</Ontology>
"""

RELATIVE_CASES = [
    pytest.param("lib.ttl", RELATIVE_TTL, id="turtle"),
    # Turtle under the ending ".owl" is read from a copy in a temporary folder.
    pytest.param("lib.owl", RELATIVE_TTL, id="turtle-as-owl"),
    pytest.param("lib.rdf", RELATIVE_RDF_XML, id="rdf-xml"),
    pytest.param("lib.jsonld", RELATIVE_JSON_LD, id="json-ld"),
    pytest.param("lib.owx", RELATIVE_OWL_XML, id="owl-xml"),
]


@pytest.mark.parametrize(("file_name", "text"), RELATIVE_CASES)
def test_a_file_with_relative_iris_and_no_base_is_refused(
    tmp_path: Path, file_name: str, text: str
) -> None:
    (tmp_path / "here").mkdir()
    (tmp_path / "there").mkdir()
    here = write(tmp_path / "here" / file_name, text)
    there = write(tmp_path / "there" / file_name, text)

    # The same file read twice, and the same text in another folder.
    refusals = []
    for source in (here, here, there):
        with pytest.raises(OntologyError) as refusal:
            load_ontology(source)
        refusals.append(str(refusal.value).replace(str(source), "FILE"))

    assert refusals[0].startswith(
        "cannot read FILE: it uses relative IRIs, such as <#Book>, and does not say"
    )
    assert "Give the file a base" in refusals[0]
    # The same refusal every time, wherever the file lies.
    assert refusals[1] == refusals[0]
    assert refusals[2] == refusals[0]


def test_every_kind_of_relative_iri_is_noticed(tmp_path: Path) -> None:
    # Not only "#Name": a bare name, the file itself ("<>"), a path that
    # starts at the top ("/..."), and the type of a value.
    cases = {
        "<Book> a owl:Class .": "<Book>",
        "<> a owl:Ontology .": "<>",
        "</shelf/Book> a owl:Class .": "<shelf/Book>",
        'ex:Book ex:pages "12"^^<#count> .': "<#count>",
    }
    for number, (statement, shown) in enumerate(cases.items()):
        turtle = (
            "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
            "@prefix ex: <http://example.org/lib#> .\n" + statement + "\n"
        )
        source = write(tmp_path / f"case{number}.ttl", turtle)

        with pytest.raises(OntologyError, match="it uses relative IRIs") as refusal:
            load_ontology(source)

        assert f"such as {shown}," in str(refusal.value)


BASED_CASES = [
    pytest.param(
        "lib.ttl", "@base <http://example.org/lib> .\n" + RELATIVE_TTL, id="turtle-with-base"
    ),
    pytest.param(
        "lib.owl", "@base <http://example.org/lib> .\n" + RELATIVE_TTL, id="turtle-as-owl"
    ),
    pytest.param(
        "lib.rdf",
        RELATIVE_RDF_XML.replace("<rdf:RDF ", '<rdf:RDF xml:base="http://example.org/lib" '),
        id="rdf-xml-with-xml-base",
    ),
    pytest.param(
        "lib.jsonld",
        RELATIVE_JSON_LD.replace(
            '"@context": {', '"@context": {"@base": "http://example.org/lib", '
        ),
        id="json-ld-with-base",
    ),
    # For OWL/XML, the IRI of the ontology is the base.
    pytest.param(
        "lib.owx",
        RELATIVE_OWL_XML.replace("<Ontology ", '<Ontology ontologyIRI="http://example.org/lib" '),
        id="owl-xml-with-ontology-iri",
    ),
]


@pytest.mark.parametrize(("file_name", "text"), BASED_CASES)
def test_a_file_that_says_its_base_gives_the_same_iris_everywhere(
    tmp_path: Path, file_name: str, text: str
) -> None:
    (tmp_path / "here").mkdir()
    (tmp_path / "there").mkdir()
    here = write(tmp_path / "here" / file_name, text)
    there = write(tmp_path / "there" / file_name, text)

    for source in (here, here, there):
        assert list(load_ontology(source).classes) == ["http://example.org/lib#Book"]


def test_a_full_iri_of_a_file_is_not_taken_for_a_relative_one(tmp_path: Path) -> None:
    # Written out in full, the IRI is the same wherever the file is read.
    turtle = (
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<file:///data/coins/lib.ttl#Book> a owl:Class .\n"
    )

    ontology = load_ontology(write(tmp_path / "lib.ttl", turtle))

    assert list(ontology.classes) == ["file:///data/coins/lib.ttl#Book"]


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` that declares the people ontology."""

    write(root / "people.ttl", PEOPLE_TTL)
    write_manifest(root, '[ontologies.people]\nsource = "people.ttl"\n')


def test_inspect_lists_classes_and_properties(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    result = runner.invoke(app, ["inspect", "people", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "people: 2 classes, 3 properties, 0 individuals" in result.output
    # A class line, followed by an indented detail line.
    assert f"  Author  <{AUTHOR}>\n      subclass of: Person\n" in result.output
    assert f"  Person  <{PERSON}>" in result.output
    assert (
        f"  knows (object)  <{KNOWS}>\n      domain: Person\n      range: Person\n" in result.output
    )
    assert f"  relatedTo (unknown)  <{RELATED_TO}>" in result.output


def test_inspect_rejects_a_name_that_is_not_in_the_manifest(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    result = runner.invoke(app, ["inspect", "papers", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "no ontology named 'papers'" in result.output
    assert "declared: people" in result.output
