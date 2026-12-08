"""Tests for the Python classes generated from an ontology (the "class core").

One small ontology (``LIBRARY_TTL``) is loaded and turned into classes by the
``models`` fixture. The tests then use those classes the way ordinary code
would: create objects, check that bad data is refused, look at the JSON
Schema, and turn an object back into triples.
"""

import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from rdflib import RDF, XSD, Literal, URIRef
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import ClassCore, OntologyThing, build_class_core, load_ontology
from semantic_agent.workspace import write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

:Person a owl:Class ; rdfs:comment "A human being." .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Reviewer a owl:Class ; rdfs:subClassOf :Person .
:AuthorReviewer a owl:Class ; rdfs:subClassOf :Author , :Reviewer .
:Book a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :publishedBy ;
                      owl:maxCardinality "1"^^xsd:nonNegativeInteger ] .

# data properties
:email a owl:DatatypeProperty , owl:FunctionalProperty ;
    rdfs:domain :Person ; rdfs:range xsd:string ; rdfs:comment "Contact address." .
:age a owl:DatatypeProperty , owl:FunctionalProperty ;
    rdfs:domain :Person ; rdfs:range xsd:integer .
:nickname a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .
:published a owl:DatatypeProperty , owl:FunctionalProperty ;
    rdfs:domain :Book ; rdfs:range xsd:date .

# object properties
:knows a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Person .
:writes a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Book .
:reviews a owl:ObjectProperty ;
    rdfs:domain [ a owl:Class ; owl:unionOf ( :Author :Reviewer ) ] .
:publishedBy a owl:ObjectProperty .

# property names that are awkward in Python
:class a owl:DatatypeProperty ; rdfs:domain :Book .
:copy a owl:DatatypeProperty ; rdfs:domain :Book .
:has-part a owl:ObjectProperty ; rdfs:domain :Book .

# a note, not a data field
:editorNote a owl:AnnotationProperty ; rdfs:domain :Book .
"""


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` containing ``text`` and return the path."""

    path.write_text(text, encoding="utf-8")
    return path


# The prefixes that every small test ontology below starts with.
PREFIXES = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""


def build_core(folder: Path, turtle: str) -> ClassCore:
    """Load a small ontology, given as Turtle without its prefixes, and build its classes."""

    path = write(folder / "small.ttl", PREFIXES + turtle)
    return build_class_core(load_ontology(path))


@pytest.fixture
def models(tmp_path: Path) -> dict[str, type[OntologyThing]]:
    """The generated classes of the library ontology, by short name.

    For example ``models["Author"]`` is the Python class for ``:Author``.
    """

    ontology = load_ontology(write(tmp_path / "library.ttl", LIBRARY_TTL))
    core = build_class_core(ontology)
    return {iri.removeprefix(NS): model for iri, model in core.models.items()}


# ----- shape of the classes ---------------------------------------------------


def test_every_ontology_class_gets_a_python_class(models: dict[str, type[OntologyThing]]) -> None:
    assert sorted(models) == ["Author", "AuthorReviewer", "Book", "Person", "Reviewer"]
    assert models["Person"].__name__ == "Person"
    assert models["Person"].class_iri == NS + "Person"
    assert models["Person"].__doc__ == "A human being."


def test_subclasses_inherit_from_their_parents(models: dict[str, type[OntologyThing]]) -> None:
    assert issubclass(models["Author"], models["Person"])
    # Two parents in the ontology become two base classes in Python.
    assert issubclass(models["AuthorReviewer"], models["Author"])
    assert issubclass(models["AuthorReviewer"], models["Reviewer"])


def test_fields_come_from_domains_and_are_inherited(
    models: dict[str, type[OntologyThing]],
) -> None:
    person_fields = set(models["Person"].model_fields)
    author_fields = set(models["Author"].model_fields)

    assert person_fields == {"iri", "email", "age", "nickname", "knows"}
    # Author adds its own two fields to the ones inherited from Person.
    assert author_fields == person_fields | {"writes", "reviews"}
    # "reviews" has the domain "(Author or Reviewer)", so Reviewer has it too.
    assert "reviews" in models["Reviewer"].model_fields
    assert "reviews" not in models["Person"].model_fields


def test_awkward_property_names_become_valid_field_names(
    models: dict[str, type[OntologyThing]],
) -> None:
    book_fields = set(models["Book"].model_fields)

    assert "class_" in book_fields  # "class" is a reserved word in Python
    assert "copy_2" in book_fields  # "copy" is already used by pydantic
    assert "has_part" in book_fields  # "-" is not allowed in a name
    assert "editorNote" not in book_fields  # annotations are not data fields


# ----- creating and checking objects ------------------------------------------
#
# The classes are created while the program runs, so their fields are not
# known in advance. We therefore fill them from a dict with `model_validate`,
# which is also how a language model's JSON answer will be checked.


def test_object_with_good_values_is_accepted(models: dict[str, type[OntologyThing]]) -> None:
    author = models["Author"].model_validate(
        {
            "iri": "http://example.org/alice",
            "email": "alice@example.org",
            "age": 41,
            "nickname": ["Al", "Ally"],
            "writes": ["http://example.org/book1"],
        }
    )

    # `model_dump` gives the object's values as a plain dict.
    values = author.model_dump()
    assert values["email"] == "alice@example.org"
    assert values["age"] == 41
    assert values["nickname"] == ["Al", "Ally"]
    assert values["knows"] == []  # not given: an empty list
    assert values["writes"] == ["http://example.org/book1"]


def test_functional_property_holds_one_value_and_others_hold_a_list(
    models: dict[str, type[OntologyThing]],
) -> None:
    person = models["Person"]

    # email is functional: one value, or None when not known.
    assert person().model_dump()["email"] is None
    with pytest.raises(ValidationError):
        person.model_validate({"email": ["a@example.org", "b@example.org"]})

    # nickname is not functional: always a list.
    with pytest.raises(ValidationError):
        person.model_validate({"nickname": "Al"})


def test_max_one_restriction_on_the_class_gives_a_single_value(
    models: dict[str, type[OntologyThing]],
) -> None:
    # publishedBy has no domain. It is a field of Book only because Book has
    # the restriction "publishedBy max 1", which also makes it single-valued.
    book = models["Book"].model_validate({"publishedBy": "http://example.org/press"})

    assert book.model_dump()["publishedBy"] == "http://example.org/press"


def test_values_of_the_wrong_type_are_refused(models: dict[str, type[OntologyThing]]) -> None:
    with pytest.raises(ValidationError):
        models["Person"].model_validate({"age": "very old"})  # must be a whole number

    with pytest.raises(ValidationError):
        models["Book"].model_validate({"published": "not a date"})


def test_unknown_field_is_refused(models: dict[str, type[OntologyThing]]) -> None:
    # Person has no "writes"; only Author does.
    with pytest.raises(ValidationError):
        models["Person"].model_validate({"writes": ["http://example.org/book1"]})


# ----- JSON Schema and triples -------------------------------------------------


def test_json_schema_describes_the_class_and_each_field(
    models: dict[str, type[OntologyThing]],
) -> None:
    schema = models["Person"].model_json_schema()

    # The class: its label, its definition, and the IRI of the ontology class.
    assert schema["title"] == "Person"
    assert schema["description"] == "A human being."
    assert schema["iri"] == NS + "Person"

    # A data property: label, definition, property IRI, and its range.
    email = schema["properties"]["email"]
    assert email["title"] == "email"  # the label; not pydantic's made-up "Email"
    assert email["description"] == "Contact address."
    assert email["iri"] == NS + "email"
    assert email["kind"] == "data"
    assert email["range"] == ["http://www.w3.org/2001/XMLSchema#string"]

    # An object property: the range says which class the values should belong to.
    knows = schema["properties"]["knows"]
    assert knows["kind"] == "object"
    assert knows["range"] == [NS + "Person"]
    assert "description" not in knows  # the ontology gives "knows" no definition


def test_json_schema_uses_labels_as_titles(tmp_path: Path) -> None:
    core = build_core(
        tmp_path,
        """
:E21 a owl:Class ; rdfs:label "Person"@en .
:P98 a owl:ObjectProperty ; rdfs:label "was born"@en ; rdfs:domain :E21 .
""",
    )
    schema = core.models[NS + "E21"].model_json_schema()

    # The Python names stay close to the IRIs; the titles are for people.
    assert core.models[NS + "E21"].__name__ == "E21"
    assert schema["title"] == "Person"
    assert schema["properties"]["P98"]["title"] == "was born"
    assert "description" not in schema  # no definition, so no description


def test_object_is_turned_into_triples(models: dict[str, type[OntologyThing]]) -> None:
    book = models["Book"].model_validate(
        {
            "iri": "http://example.org/book1",
            "published": datetime.date(2024, 5, 1),
            "publishedBy": "http://example.org/press",
        }
    )
    subject = URIRef("http://example.org/book1")

    assert sorted(book.to_triples()) == sorted(
        [
            (subject, RDF.type, URIRef(NS + "Book")),
            (subject, URIRef(NS + "published"), Literal("2024-05-01", datatype=XSD.date)),
            # An object property's value is written as an IRI, not as text.
            (subject, URIRef(NS + "publishedBy"), URIRef("http://example.org/press")),
        ]
    )


def test_triples_need_an_iri(models: dict[str, type[OntologyThing]]) -> None:
    with pytest.raises(ValueError, match="needs an iri"):
        models["Person"].model_validate({"email": "a@example.org"}).to_triples()


# ----- unusual hierarchies ------------------------------------------------------


def test_class_that_is_its_own_ancestor_is_still_built(tmp_path: Path) -> None:
    # A is a subclass of B and B is a subclass of A. OWL allows this (it means
    # the two are the same); Python inheritance does not.
    looped = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:A a owl:Class ; rdfs:subClassOf :B .
:B a owl:Class ; rdfs:subClassOf :A .
"""
    core = build_class_core(load_ontology(write(tmp_path / "loop.ttl", looped)))

    assert sorted(core.models) == [NS + "A", NS + "B"]


def test_redundant_parent_does_not_prevent_inheritance(tmp_path: Path) -> None:
    # C lists both A and B as parents, although B is already a kind of A.
    # Ontologies often do this. Python would refuse the base classes (A, B),
    # so the builder keeps only the closest parent, B.
    core = build_core(
        tmp_path,
        """
:A a owl:Class .
:B a owl:Class ; rdfs:subClassOf :A .
:C a owl:Class ; rdfs:subClassOf :A , :B .
""",
    )

    assert core.flattened == ()
    assert core.models[NS + "C"].__bases__ == (core.models[NS + "B"],)
    assert issubclass(core.models[NS + "C"], core.models[NS + "A"])  # through B


def test_hierarchy_python_cannot_express_falls_back_to_a_flat_class(tmp_path: Path) -> None:
    # Q puts C before K. R puts A before C, and A is a kind of K, so R needs K
    # before C. S inherits from both Q and R, and Python cannot satisfy both
    # orders. S is then built without inheritance, with every inherited field.
    core = build_core(
        tmp_path,
        """
:K a owl:Class .
:A a owl:Class ; rdfs:subClassOf :K .
:C a owl:Class .
:Q a owl:Class ; rdfs:subClassOf :C , :K .
:R a owl:Class ; rdfs:subClassOf :A , :C .
:S a owl:Class ; rdfs:subClassOf :Q , :R .
:name a owl:DatatypeProperty ; rdfs:domain :K .
:size a owl:DatatypeProperty ; rdfs:domain :C .
""",
    )

    assert core.flattened == (NS + "S",)
    flat = core.models[NS + "S"]
    assert {"name", "size"} <= set(flat.model_fields)
    assert not issubclass(flat, core.models[NS + "K"])  # the price of the fallback


def test_class_defined_by_a_formula_inherits_from_the_class_in_it(tmp_path: Path) -> None:
    # "QuietBook is the same as (Book and (hasNoise max 0))" never says that
    # QuietBook is a subclass of Book, but it follows from the definition.
    core = build_core(
        tmp_path,
        """
:Book a owl:Class .
:title a owl:DatatypeProperty ; rdfs:domain :Book .
:hasNoise a owl:ObjectProperty .
:QuietBook a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf (
    :Book
    [ a owl:Restriction ; owl:onProperty :hasNoise ;
      owl:maxCardinality "0"^^xsd:nonNegativeInteger ] ) ] .
""",
    )
    quiet_book = core.models[NS + "QuietBook"]

    assert issubclass(quiet_book, core.models[NS + "Book"])
    # "title" is inherited; "hasNoise" comes from the restriction in the formula.
    assert {"title", "hasNoise"} <= set(quiet_book.model_fields)


# ----- rules for fields --------------------------------------------------------


def test_two_properties_with_the_same_short_name_get_different_fields(tmp_path: Path) -> None:
    # ":name" is defined on Parent and "other:name" on Child. If both became
    # the field "name", the child's would silently replace the parent's.
    core = build_core(
        tmp_path,
        """
@prefix other: <http://example.org/other#> .
:Parent a owl:Class .
:Child a owl:Class ; rdfs:subClassOf :Parent .
:name a owl:DatatypeProperty ; rdfs:domain :Parent ; rdfs:range xsd:integer .
other:name a owl:DatatypeProperty ; rdfs:domain :Child ; rdfs:range xsd:string .
""",
    )

    assert core.field_names == {
        NS + "name": "name",
        "http://example.org/other#name": "name_2",
    }
    child = core.models[NS + "Child"].model_validate({"name": [7], "name_2": ["seven"]})
    assert child.model_dump() == {"iri": None, "name": [7], "name_2": ["seven"]}


def test_restriction_on_an_inverse_property_adds_no_field(tmp_path: Path) -> None:
    # "inverse reviews some Person" is about links that point TO a paper.
    # A "reviews" field on Paper would wrongly say the paper reviews something.
    core = build_core(
        tmp_path,
        """
:Person a owl:Class .
:reviews a owl:ObjectProperty .
:Paper a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty [ owl:inverseOf :reviews ] ; owl:someValuesFrom :Person ] .
""",
    )

    assert set(core.models[NS + "Paper"].model_fields) == {"iri"}


def test_limit_to_one_value_is_inherited_and_read_precisely(tmp_path: Path) -> None:
    core = build_core(
        tmp_path,
        """
:X a owl:Class .
:p a owl:ObjectProperty .
:q a owl:ObjectProperty ; rdfs:range :X .

# Parent limits p to one value.
:Parent a owl:Class ; rdfs:subClassOf
    [ a owl:Restriction ; owl:onProperty :p ; owl:maxCardinality 1 ] .

# Child mentions p again. It must not loosen the parent's limit.
:Child a owl:Class ; rdfs:subClassOf :Parent ,
    [ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :X ] .

# "p max 1 X" only limits the values that are X; p has no range, so other
# values are possible and the field stays a list.
:Loose a owl:Class ; rdfs:subClassOf
    [ a owl:Restriction ; owl:onProperty :p ; owl:maxQualifiedCardinality 1 ; owl:onClass :X ] .

# "q max 1 X" does limit q to one value, because every value of q is an X.
:Tight a owl:Class ; rdfs:subClassOf
    [ a owl:Restriction ; owl:onProperty :q ; owl:maxQualifiedCardinality 1 ; owl:onClass :X ] .
""",
    )

    def default_of(class_name: str, field_name: str) -> object:
        """Return what a field holds when no value is given: None or an empty list."""

        return core.models[NS + class_name]().model_dump()[field_name]

    assert default_of("Parent", "p") is None  # one value
    assert default_of("Child", "p") is None  # still one value
    assert default_of("Loose", "p") == []  # a list
    assert default_of("Tight", "q") is None  # one value


def test_plain_rdf_property_is_treated_by_its_range(tmp_path: Path) -> None:
    # RDFS ontologies (CIDOC-CRM is one) declare every property simply as
    # rdf:Property. Whether the values are things or data must then be read
    # from the range.
    core = build_core(
        tmp_path,
        """
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
:Object a rdfs:Class .
:Place a rdfs:Class .
:locatedAt a rdf:Property ; rdfs:domain :Object ; rdfs:range :Place .
:note a rdf:Property ; rdfs:domain :Object ; rdfs:range rdfs:Literal .
""",
    )
    thing = core.models[NS + "Object"].model_validate(
        {
            "iri": "http://example.org/vase",
            "locatedAt": ["http://example.org/hall3"],
            "note": ["fragile"],
        }
    )
    subject = URIRef("http://example.org/vase")

    assert (subject, URIRef(NS + "locatedAt"), URIRef("http://example.org/hall3")) in (
        thing.to_triples()
    )
    assert (subject, URIRef(NS + "note"), Literal("fragile")) in thing.to_triples()


def test_values_that_must_be_iris_are_checked(tmp_path: Path) -> None:
    core = build_core(
        tmp_path,
        """
:Person a owl:Class .
:knows a owl:ObjectProperty ; rdfs:domain :Person .
""",
    )
    person = core.models[NS + "Person"]

    person.model_validate({"iri": "urn:example:alice", "knows": ["http://example.org/bob"]})

    with pytest.raises(ValidationError):
        person.model_validate({"knows": ["Bob"]})  # a name, not an IRI
    with pytest.raises(ValidationError):
        person.model_validate({"iri": "http://example.org/a b"})  # contains a space


def test_data_values_are_written_with_the_datatype_of_the_range(tmp_path: Path) -> None:
    core = build_core(
        tmp_path,
        """
:Item a owl:Class .
:weight a owl:DatatypeProperty ; rdfs:domain :Item ; rdfs:range xsd:float .
:price a owl:DatatypeProperty ; rdfs:domain :Item ; rdfs:range xsd:decimal .
:label a owl:DatatypeProperty ; rdfs:domain :Item ; rdfs:range xsd:string .
""",
    )
    item = core.models[NS + "Item"].model_validate(
        {"iri": "http://example.org/i1", "weight": [1.5], "price": ["19.90"], "label": ["cup"]}
    )
    written = {str(predicate): value for _subject, predicate, value in item.to_triples()}

    # xsd:float as the ontology says, not xsd:double, which rdflib would pick by itself.
    assert written[NS + "weight"] == Literal("1.5", datatype=XSD.float)
    # Exact: a decimal is not rounded the way a float would be.
    assert written[NS + "price"] == Literal("19.90", datatype=XSD.decimal)
    # Plain text carries no datatype mark.
    assert written[NS + "label"] == Literal("cup")


# ----- the schema command -------------------------------------------------------


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` that declares the library ontology."""

    write(root / "library.ttl", LIBRARY_TTL)
    write_manifest(root, '[ontologies.library]\nsource = "library.ttl"\n')


def test_schema_command_prints_the_json_schema_of_a_class(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    # The class is found by its short name, whatever the letter case.
    result = runner.invoke(app, ["schema", "library", "author", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert '"title": "Author"' in result.output
    assert f'"iri": "{NS}writes"' in result.output


def test_schema_command_rejects_an_unknown_class(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    result = runner.invoke(app, ["schema", "library", "Unicorn", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "no class is called 'Unicorn'" in result.output
