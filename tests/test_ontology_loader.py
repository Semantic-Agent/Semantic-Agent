"""Tests for reading an ontology file into records, and for the inspect command.

Each test writes a small ontology into a temporary folder (``tmp_path``),
loads it, and checks the records that come out.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import Label, OntologyError, load_ontology
from semantic_agent.workspace import MANIFEST_NAME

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


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` that declares the people ontology."""

    write(root / "people.ttl", PEOPLE_TTL)
    write(root / MANIFEST_NAME, '[ontologies.people]\nsource = "people.ttl"\n')


def test_inspect_lists_classes_and_properties(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    result = runner.invoke(app, ["inspect", "people", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "people: 2 classes, 3 properties, 0 individuals" in result.output
    # A class line, followed by an indented detail line.
    assert f"  Author  <{AUTHOR}>\n      parents: Person\n" in result.output
    assert f"  Person  <{PERSON}>" in result.output
    assert (
        f"  knows (object)  <{KNOWS}>\n      domain: Person\n      range: Person\n" in result.output
    )
    assert f"  relatedTo (unknown)  <{RELATED_TO}>" in result.output


def test_inspect_rejects_a_name_that_is_not_in_the_manifest(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    result = runner.invoke(app, ["inspect", "papers", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "no ontology named 'papers'" in result.output
    assert "declared: people" in result.output
