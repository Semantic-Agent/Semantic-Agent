"""Tests that the loader understands the OWL 1 and OWL 2 language features.

One ontology about a conference (``CONFERENCE_TTL`` below) uses every feature
we support. It is loaded once per test through the ``conference`` fixture,
and each test checks one group of features.

To keep the checks readable, formulas are compared in their text form, for
example ``"writes some Paper"``.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from semantic_agent.ontology import Ontology, load_ontology

NS = "http://example.org/conf#"  # every name in the test ontology starts with this

CONFERENCE_TTL = """\
@prefix : <http://example.org/conf#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

# ----- the ontology itself -----
<http://example.org/conf> a owl:Ontology ;
    owl:versionIRI <http://example.org/conf/1.0> ;
    owl:imports <http://example.org/base> .

# ----- classes -----
:Person a owl:Class ; owl:hasKey ( :email ) .
:Paper a owl:Class ; owl:disjointWith :Person .

:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Paper ] .

:Reviewer a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :reviews ;
          owl:minQualifiedCardinality "2"^^xsd:nonNegativeInteger ; owl:onClass :Paper ] .

:Participant a owl:Class ;
    owl:equivalentClass [ a owl:Class ; owl:unionOf ( :Author :Reviewer ) ] .

:AuthorReviewer a owl:Class ;
    owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( :Author :Reviewer ) ] .

:NonAuthor a owl:Class ;
    owl:equivalentClass [ a owl:Class ; owl:complementOf :Author ] .

:Adult a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :age ; owl:someValuesFrom
        [ a rdfs:Datatype ; owl:onDatatype xsd:integer ;
          owl:withRestrictions ( [ xsd:minInclusive 18 ] ) ] ] .

:SelfCiter a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :cites ; owl:hasSelf true ] .

:ReviewedPaper a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ;
        owl:onProperty [ owl:inverseOf :reviews ] ; owl:allValuesFrom :Reviewer ] .

:SoloPaper a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :writtenBy ;
        owl:cardinality "1"^^xsd:nonNegativeInteger ] .

:AcceptedPaper a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :hasDecision ; owl:hasValue :accept ] .

:Decision a owl:Class ;
    owl:equivalentClass [ a owl:Class ; owl:oneOf ( :accept :reject ) ] .

:Track a owl:Class ; owl:disjointUnionOf ( :MainTrack :Workshop ) .
:MainTrack a owl:Class .
:Workshop a owl:Class .

:Poster a owl:Class .
:Demo a owl:Class .
:Talk a owl:Class .
[] a owl:AllDisjointClasses ; owl:members ( :Poster :Demo :Talk ) .

:OldThing a owl:Class ; owl:deprecated true .
:OlderThing a owl:DeprecatedClass .

# ----- properties -----
:writes a owl:ObjectProperty ;
    rdfs:domain :Author ; rdfs:range :Paper ; owl:inverseOf :writtenBy .
:writtenBy a owl:ObjectProperty .

:reviews a owl:ObjectProperty , owl:AsymmetricProperty , owl:IrreflexiveProperty ;
    rdfs:domain [ a owl:Class ; owl:unionOf ( :Author :Reviewer ) ] ;
    owl:propertyDisjointWith :writes .

:cites a owl:ObjectProperty , owl:TransitiveProperty .
:colleagueOf a owl:SymmetricProperty .
:coAuthorOf a owl:ObjectProperty ; owl:propertyChainAxiom ( :writes :writtenBy ) .
:authorOf a owl:ObjectProperty ; owl:equivalentProperty :writes .
:hasDecision a owl:ObjectProperty , owl:FunctionalProperty .

:email a owl:DatatypeProperty , owl:FunctionalProperty ; rdfs:range xsd:string .
:age a owl:DatatypeProperty .

# ----- individuals -----
:accept a owl:NamedIndividual , :Decision .
:reject a owl:NamedIndividual , :Decision .
:alice a :Author ; rdfs:label "Alice" .
"""

# The same ontology again, written in OWL 2 functional syntax. The last test
# in this file checks that both versions give exactly the same records.
CONFERENCE_OFN = """\
Prefix(:=<http://example.org/conf#>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)
Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)
Prefix(xsd:=<http://www.w3.org/2001/XMLSchema#>)
Ontology(<http://example.org/conf> <http://example.org/conf/1.0>
Import(<http://example.org/base>)
Declaration(Class(:Person))
Declaration(Class(:Paper))
Declaration(Class(:Author))
Declaration(Class(:Reviewer))
Declaration(Class(:Participant))
Declaration(Class(:AuthorReviewer))
Declaration(Class(:NonAuthor))
Declaration(Class(:Adult))
Declaration(Class(:SelfCiter))
Declaration(Class(:ReviewedPaper))
Declaration(Class(:SoloPaper))
Declaration(Class(:AcceptedPaper))
Declaration(Class(:Decision))
Declaration(Class(:Track))
Declaration(Class(:MainTrack))
Declaration(Class(:Workshop))
Declaration(Class(:Poster))
Declaration(Class(:Demo))
Declaration(Class(:Talk))
Declaration(Class(:OldThing))
Declaration(Class(:OlderThing))
Declaration(ObjectProperty(:writes))
Declaration(ObjectProperty(:writtenBy))
Declaration(ObjectProperty(:reviews))
Declaration(ObjectProperty(:cites))
Declaration(ObjectProperty(:colleagueOf))
Declaration(ObjectProperty(:coAuthorOf))
Declaration(ObjectProperty(:authorOf))
Declaration(ObjectProperty(:hasDecision))
Declaration(DataProperty(:email))
Declaration(DataProperty(:age))
Declaration(NamedIndividual(:accept))
Declaration(NamedIndividual(:reject))
Declaration(NamedIndividual(:alice))
HasKey(:Person () (:email))
DisjointClasses(:Paper :Person)
SubClassOf(:Author :Person)
SubClassOf(:Author ObjectSomeValuesFrom(:writes :Paper))
SubClassOf(:Reviewer :Person)
SubClassOf(:Reviewer ObjectMinCardinality(2 :reviews :Paper))
EquivalentClasses(:Participant ObjectUnionOf(:Author :Reviewer))
EquivalentClasses(:AuthorReviewer ObjectIntersectionOf(:Author :Reviewer))
EquivalentClasses(:NonAuthor ObjectComplementOf(:Author))
SubClassOf(:Adult DataSomeValuesFrom(:age
    DatatypeRestriction(xsd:integer xsd:minInclusive "18"^^xsd:integer)))
SubClassOf(:SelfCiter ObjectHasSelf(:cites))
SubClassOf(:ReviewedPaper ObjectAllValuesFrom(ObjectInverseOf(:reviews) :Reviewer))
SubClassOf(:SoloPaper ObjectExactCardinality(1 :writtenBy))
SubClassOf(:AcceptedPaper ObjectHasValue(:hasDecision :accept))
EquivalentClasses(:Decision ObjectOneOf(:accept :reject))
DisjointUnion(:Track :MainTrack :Workshop)
DisjointClasses(:Poster :Demo :Talk)
AnnotationAssertion(owl:deprecated :OldThing "true"^^xsd:boolean)
AnnotationAssertion(owl:deprecated :OlderThing "true"^^xsd:boolean)
ObjectPropertyDomain(:writes :Author)
ObjectPropertyRange(:writes :Paper)
InverseObjectProperties(:writes :writtenBy)
AsymmetricObjectProperty(:reviews)
IrreflexiveObjectProperty(:reviews)
ObjectPropertyDomain(:reviews ObjectUnionOf(:Author :Reviewer))
DisjointObjectProperties(:reviews :writes)
TransitiveObjectProperty(:cites)
SymmetricObjectProperty(:colleagueOf)
SubObjectPropertyOf(ObjectPropertyChain(:writes :writtenBy) :coAuthorOf)
EquivalentObjectProperties(:authorOf :writes)
FunctionalObjectProperty(:hasDecision)
FunctionalDataProperty(:email)
DataPropertyRange(:email xsd:string)
ClassAssertion(:Decision :accept)
ClassAssertion(:Decision :reject)
ClassAssertion(:Author :alice)
AnnotationAssertion(rdfs:label :alice "Alice")
)
"""


@pytest.fixture
def conference(tmp_path: Path) -> Ontology:
    """The conference ontology, loaded into records."""

    path = tmp_path / "conference.ttl"
    path.write_text(CONFERENCE_TTL, encoding="utf-8")
    return load_ontology(path)


def superclass_texts(ontology: Ontology, class_name: str) -> list[str]:
    """Return the superclass formulas of a class, as text."""

    record = ontology.classes[NS + class_name]
    return [expression.text() for expression in record.superclass_expressions]


def equivalent_texts(ontology: Ontology, class_name: str) -> list[str]:
    """Return the "equivalent to" entries of a class, as text."""

    record = ontology.classes[NS + class_name]
    return [expression.text() for expression in record.equivalent_to]


# ----- the ontology header ---------------------------------------------------


def test_ontology_iri_version_and_imports_are_read(conference: Ontology) -> None:
    assert conference.iri == "http://example.org/conf"
    assert conference.version_iri == "http://example.org/conf/1.0"
    assert conference.imports == ("http://example.org/base",)


# ----- restrictions (formulas about one property) ----------------------------


def test_some_and_only_restrictions(conference: Ontology) -> None:
    assert superclass_texts(conference, "Author") == ["writes some Paper"]
    # The named parent stays in `parents`; only the formula is an expression.
    assert conference.classes[NS + "Author"].parents == (NS + "Person",)

    # "inverse reviews" means the property is followed backwards.
    assert superclass_texts(conference, "ReviewedPaper") == ["inverse reviews only Reviewer"]


def test_cardinality_restrictions(conference: Ontology) -> None:
    # OWL 2 "qualified" cardinality: says what is counted (Paper).
    assert superclass_texts(conference, "Reviewer") == ["reviews min 2 Paper"]
    # OWL 1 plain cardinality: only the number.
    assert superclass_texts(conference, "SoloPaper") == ["writtenBy exactly 1"]

    restriction = conference.classes[NS + "Reviewer"].superclass_expressions[0]
    assert restriction.kind == "min"
    assert restriction.number == 2
    assert restriction.property == NS + "reviews"


def test_value_and_self_restrictions(conference: Ontology) -> None:
    assert superclass_texts(conference, "AcceptedPaper") == ["hasDecision value accept"]
    assert superclass_texts(conference, "SelfCiter") == ["cites Self"]


def test_datatype_with_limits(conference: Ontology) -> None:
    assert superclass_texts(conference, "Adult") == ["age some integer[minInclusive 18]"]


# ----- formulas that combine classes -----------------------------------------


def test_union_intersection_complement_and_one_of(conference: Ontology) -> None:
    assert equivalent_texts(conference, "Participant") == ["(Author or Reviewer)"]
    assert equivalent_texts(conference, "AuthorReviewer") == ["(Author and Reviewer)"]
    assert equivalent_texts(conference, "NonAuthor") == ["not Author"]
    assert equivalent_texts(conference, "Decision") == ["{accept, reject}"]


# ----- disjointness, keys, deprecation ---------------------------------------


def test_disjointness_is_read_in_all_three_forms(conference: Ontology) -> None:
    classes = conference.classes

    # 1. A single pair, stated on Paper; it must show on both sides.
    assert classes[NS + "Paper"].disjoint_with == (NS + "Person",)
    assert classes[NS + "Person"].disjoint_with == (NS + "Paper",)

    # 2. A group of three (owl:AllDisjointClasses).
    assert classes[NS + "Poster"].disjoint_with == (NS + "Demo", NS + "Talk")

    # 3. A disjoint union: the parts are disjoint, and the whole equals their union.
    assert classes[NS + "MainTrack"].disjoint_with == (NS + "Workshop",)
    assert equivalent_texts(conference, "Track") == ["(MainTrack or Workshop)"]


def test_keys_and_deprecation(conference: Ontology) -> None:
    assert conference.classes[NS + "Person"].keys == ((NS + "email",),)

    assert conference.classes[NS + "OldThing"].deprecated is True  # OWL 2 style
    assert conference.classes[NS + "OlderThing"].deprecated is True  # OWL 1 style
    assert conference.classes[NS + "Person"].deprecated is False


# ----- properties ------------------------------------------------------------


def test_property_characteristics(conference: Ontology) -> None:
    properties = conference.properties

    assert properties[NS + "reviews"].characteristics == ("asymmetric", "irreflexive")
    assert properties[NS + "cites"].characteristics == ("transitive",)
    assert properties[NS + "email"].characteristics == ("functional",)
    assert properties[NS + "email"].kind == "data"

    # Declared only as symmetric. Only object properties can be symmetric,
    # so the loader works out the kind by itself.
    assert properties[NS + "colleagueOf"].kind == "object"
    assert properties[NS + "colleagueOf"].characteristics == ("symmetric",)


def test_inverse_equivalent_and_disjoint_properties_show_on_both_sides(
    conference: Ontology,
) -> None:
    properties = conference.properties

    # Each of these is stated once in the file, on one of the two properties.
    assert properties[NS + "writes"].inverse_of == (NS + "writtenBy",)
    assert properties[NS + "writtenBy"].inverse_of == (NS + "writes",)

    assert properties[NS + "authorOf"].equivalent_to == (NS + "writes",)
    assert properties[NS + "writes"].equivalent_to == (NS + "authorOf",)

    assert properties[NS + "reviews"].disjoint_with == (NS + "writes",)
    assert properties[NS + "writes"].disjoint_with == (NS + "reviews",)


def test_property_chain_and_formula_domain(conference: Ontology) -> None:
    properties = conference.properties

    assert properties[NS + "coAuthorOf"].chains == ((NS + "writes", NS + "writtenBy"),)

    # The domain of "reviews" is a formula, so it is not in `domains`.
    reviews = properties[NS + "reviews"]
    assert reviews.domains == ()
    assert [expression.text() for expression in reviews.domain_expressions] == [
        "(Author or Reviewer)"
    ]


# ----- individuals -----------------------------------------------------------


def test_individuals_are_found_with_their_types(conference: Ontology) -> None:
    individuals = conference.individuals

    assert list(individuals) == [NS + "accept", NS + "alice", NS + "reject"]
    assert individuals[NS + "accept"].types == (NS + "Decision",)

    # alice has no owl:NamedIndividual mark (OWL 1 style); she is found
    # because her type, Author, is a class of this ontology.
    assert individuals[NS + "alice"].types == (NS + "Author",)
    assert individuals[NS + "alice"].label() == "Alice"


# ----- the same ontology in an OWL-only format --------------------------------


def test_functional_syntax_version_gives_exactly_the_same_records(
    conference: Ontology, tmp_path: Path
) -> None:
    # This checks the whole conversion path at once: every feature above must
    # survive being written in functional syntax and converted to RDF.
    path = tmp_path / "conference.ofn"
    path.write_text(CONFERENCE_OFN, encoding="utf-8")
    converted = load_ontology(path)

    assert converted.classes == conference.classes
    assert converted.properties == conference.properties
    assert converted.individuals == conference.individuals
    assert converted.iri == conference.iri
    assert converted.version_iri == conference.version_iri
    assert converted.imports == conference.imports


def test_group_of_disjoint_classes_survives_conversion(tmp_path: Path) -> None:
    # One statement makes four classes disjoint, and every pair must be known
    # afterwards. (py-horned-owl 2 kept only the pairs with the first class, A;
    # version 3 keeps the whole group.)
    path = tmp_path / "groups.ofn"
    path.write_text(
        "Prefix(:=<http://example.org/conf#>)\n"
        "Ontology(<http://example.org/groups>\n"
        "Declaration(Class(:A)) Declaration(Class(:B))\n"
        "Declaration(Class(:C)) Declaration(Class(:D))\n"
        "DisjointClasses(:A :B :C :D)\n"
        ")\n",
        encoding="utf-8",
    )
    classes = load_ontology(path).classes

    assert classes[NS + "A"].disjoint_with == (NS + "B", NS + "C", NS + "D")
    assert classes[NS + "C"].disjoint_with == (NS + "A", NS + "B", NS + "D")


# ----- formulas that read alike ------------------------------------------------

# What is shown of a formula is short: "x" for the x of any vocabulary, and a
# text without its language. So two different formulas can read alike.
ALIKE_START = """\
@prefix : <http://example.org/conf#> .
@prefix other: <http://example.org/other#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

OTHER = "http://example.org/other#"
XSD = "http://www.w3.org/2001/XMLSchema#"


def test_formulas_that_read_alike_but_differ_in_a_value_are_all_kept(tmp_path: Path) -> None:
    # Seven formulas on one class. Shortened, they read as four.
    path = tmp_path / "alike.ttl"
    path.write_text(
        ALIKE_START + ":C a owl:Class ; rdfs:subClassOf\n"
        "    [ a owl:Restriction ; owl:onProperty :p ; owl:hasValue :x ] ,\n"
        "    [ a owl:Restriction ; owl:onProperty :p ; owl:hasValue other:x ] ,\n"
        '    [ a owl:Restriction ; owl:onProperty :q ; owl:hasValue "chat"@fr ] ,\n'
        '    [ a owl:Restriction ; owl:onProperty :q ; owl:hasValue "chat"@en ] ,\n'
        '    [ a owl:Restriction ; owl:onProperty :q ; owl:hasValue "1" ] ,\n'
        "    [ a owl:Class ; owl:oneOf ( :x :y ) ] ,\n"
        "    [ a owl:Class ; owl:oneOf ( other:x other:y ) ] .\n",
        encoding="utf-8",
    )

    formulas = load_ontology(path).classes[NS + "C"].superclass_expressions

    # All seven are there, and what is shown of them is as short as before ...
    assert [formula.text() for formula in formulas] == [
        "p value x",
        "p value x",
        'q value "1"',
        'q value "chat"',
        'q value "chat"',
        "{x, y}",
        "{x, y}",
    ]
    # ... while each keeps its values in full.
    assert [formula.full_values for formula in formulas] == [
        (NS + "x",),
        (OTHER + "x",),
        ('"1"',),
        ('"chat"@en',),
        ('"chat"@fr',),
        (NS + "x", NS + "y"),
        (OTHER + "x", OTHER + "y"),
    ]


def test_datatypes_whose_limits_read_alike_are_both_kept(tmp_path: Path) -> None:
    # "From 18 upwards", once with the whole number 18 and once with the
    # decimal number 18: both are shown as "18".
    path = tmp_path / "limits.ttl"
    path.write_text(
        ALIKE_START + ":C a owl:Class ; rdfs:subClassOf\n"
        "    [ a owl:Restriction ; owl:onProperty :age ; owl:someValuesFrom\n"
        "        [ a rdfs:Datatype ; owl:onDatatype xsd:decimal ;\n"
        "          owl:withRestrictions ( [ xsd:minInclusive 18 ] ) ] ] ,\n"
        "    [ a owl:Restriction ; owl:onProperty :age ; owl:someValuesFrom\n"
        "        [ a rdfs:Datatype ; owl:onDatatype xsd:decimal ;\n"
        '          owl:withRestrictions ( [ xsd:minInclusive "18"^^xsd:decimal ] ) ] ] .\n',
        encoding="utf-8",
    )

    formulas = load_ontology(path).classes[NS + "C"].superclass_expressions

    assert [formula.text() for formula in formulas] == [
        "age some decimal[minInclusive 18]",
        "age some decimal[minInclusive 18]",
    ]
    limits = [formula.filler.full_values for formula in formulas if formula.filler is not None]
    assert limits == [
        (f'{XSD}minInclusive "18"^^<{XSD}decimal>',),
        (f'{XSD}minInclusive "18"^^<{XSD}integer>',),
    ]


# A program that loads an ontology and prints the classes that its class
# Person is equivalent to, one IRI on each line.
PRINT_THE_EQUIVALENTS = """
import sys
from pathlib import Path
from semantic_agent.ontology import load_ontology

person = load_ontology(Path(sys.argv[1])).classes["http://example.org/conf#Person"]
for formula in person.equivalent_to:
    print(formula.iri)
"""


def test_classes_of_the_same_short_name_come_in_the_same_order_in_every_run(
    tmp_path: Path,
) -> None:
    # Four classes called Person, of four vocabularies. All four read "Person".
    path = tmp_path / "persons.ttl"
    path.write_text(
        ALIKE_START + ":Person a owl:Class ; owl:equivalentClass\n"
        "    <http://xmlns.com/foaf/0.1/Person> , <https://schema.org/Person> ,\n"
        "    <http://www.w3.org/ns/prov#Person> , <http://purl.org/dc/terms/Person> .\n",
        encoding="utf-8",
    )

    # The same file in eight runs of the program. Python puts the entries of
    # a set in an order that it draws anew for every run; PYTHONHASHSEED sets
    # what it draws, so that the runs differ for certain.
    orders = []
    for seed in ("1", "2", "3", "4", "5", "6", "7", "8"):
        finished = subprocess.run(
            [sys.executable, "-c", PRINT_THE_EQUIVALENTS, str(path)],
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        orders.append(finished.stdout.split())

    # Where the short names are the same, the full IRIs decide.
    for order in orders:
        assert order == [
            "http://purl.org/dc/terms/Person",
            "http://www.w3.org/ns/prov#Person",
            "http://xmlns.com/foaf/0.1/Person",
            "https://schema.org/Person",
        ]


# ----- damaged or unusual files ------------------------------------------------


def test_list_that_loops_back_into_itself_does_not_stop_the_loader(tmp_path: Path) -> None:
    # A damaged file: the list of union members points back to its own start.
    path = tmp_path / "loop.ttl"
    path.write_text(
        "@prefix : <http://example.org/conf#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
        ":A a owl:Class ; owl:equivalentClass [ owl:unionOf _:list ] .\n"
        "_:list rdf:first :A ; rdf:rest _:list .\n",
        encoding="utf-8",
    )

    ontology = load_ontology(path)

    assert list(ontology.classes) == [NS + "A"]  # loaded, without an endless loop


def test_ontology_without_an_iri_still_reports_its_imports(tmp_path: Path) -> None:
    path = tmp_path / "anonymous.ttl"
    path.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "[] a owl:Ontology ; owl:imports <http://example.org/base> .\n",
        encoding="utf-8",
    )

    ontology = load_ontology(path)

    assert ontology.iri is None
    assert ontology.imports == ("http://example.org/base",)
