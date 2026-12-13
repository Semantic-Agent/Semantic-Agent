"""Tests for the entity card (``ontology/card.py``), and for ``describe --size`` on it.

A thing is written in one of three sizes: a line, a paragraph, or in full.
These tests read each size of a class, a property and an individual letter
by letter; then the parts of a card (which label, how much of a
definition, how many superclasses and siblings); then the command and the
tool.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import Label, Ontology
from semantic_agent.ontology.card import Size, beginning_of, card_of
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.names import one_label
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/food#"

HEAD = """\
@prefix : <http://example.org/food#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

"""

# A small ontology of pizzas:
#
#     Food
#       Pizza                (a long definition; an English label that is its name)
#         NamedPizza
#           Margherita       (also a VegetarianDish; three labels)
#           Capricciosa, Diavola, Marinara, Napoletana
#         OldPizza           (deprecated)
#         CheesyPizza        (defined as "Pizza and ...")
#         SpicyPizza         (a subclass of Pizza and of a formula)
#       VegetarianDish       (a French label only)
#     Topping                (a German label and one in no language)
#       CheeseTopping
FOOD = (
    HEAD
    + """\
:Food a owl:Class .
:Pizza a owl:Class ; rdfs:subClassOf :Food ;
    rdfs:label "Pizza"@en , "Pizza pie"@en , "Pizza"@it ;
    skos:definition \"\"\"Scope note:
A flat round bread, baked in a very hot oven, that carries a sauce, a cheese and
other toppings. It is eaten warm and is cut into slices.

Examples:
- the pizza that Ann ate on Monday
- every pizza of the restaurant by the harbour
\"\"\"@en .
:VegetarianDish a owl:Class ; rdfs:subClassOf :Food ; rdfs:label "Plat végétarien"@fr .
:NamedPizza a owl:Class ; rdfs:subClassOf :Pizza .
:Margherita a owl:Class ; rdfs:subClassOf :NamedPizza , :VegetarianDish ;
    rdfs:label "The classic"@en , "Margherita pizza"@en , "Pizza Margherita"@it ;
    skos:definition "A pizza with tomato and mozzarella."@en .
:Capricciosa a owl:Class ; rdfs:subClassOf :NamedPizza .
:Diavola a owl:Class ; rdfs:subClassOf :NamedPizza .
:Marinara a owl:Class ; rdfs:subClassOf :NamedPizza .
:Napoletana a owl:Class ; rdfs:subClassOf :NamedPizza .
:OldPizza a owl:Class ; rdfs:subClassOf :Pizza ; owl:deprecated true .
:Topping a owl:Class ; rdfs:label "Belag"@de , "Topping of a pizza" .
:CheeseTopping a owl:Class ; rdfs:subClassOf :Topping .
:CheesyPizza a owl:Class ; owl:equivalentClass [ a owl:Class ;
    owl:intersectionOf ( :Pizza [ a owl:Restriction ;
        owl:onProperty :hasTopping ; owl:someValuesFrom :CheeseTopping ] ) ] .
:SpicyPizza a owl:Class ; rdfs:subClassOf :Pizza , [ a owl:Restriction ;
        owl:onProperty :hasTopping ; owl:someValuesFrom :Topping ] .

:hasIngredient a owl:ObjectProperty .
:hasTopping a owl:ObjectProperty ; rdfs:subPropertyOf :hasIngredient ;
    rdfs:domain :Pizza ; rdfs:range :Topping ; owl:inverseOf :isToppingOf ;
    rdfs:label "has topping"@en ;
    skos:definition "Links a pizza to a topping that lies on it."@en .
:isToppingOf a owl:ObjectProperty .
:hasPrice a owl:DatatypeProperty ; rdfs:domain :Food .

:myLunch a owl:NamedIndividual , :Margherita ; rdfs:label "My lunch"@en .
:plain a owl:NamedIndividual .
"""
)


# The three sizes of a card.
THE_SIZES: tuple[Size, ...] = ("line", "paragraph", "full")

# The words of a command that writes a block about Pizza.
WRITE_A_BLOCK = ["block", "write", "--ontology", "food", "--about", "Pizza", "--text", "A note."]


def a_project(folder: Path, turtle: str = FOOD) -> Path:
    """Make a project with one ontology, ``food``, and return its folder."""

    (folder / "food.ttl").write_text(turtle, encoding="utf-8")
    write_manifest(folder, '[ontologies.food]\nsource = "food.ttl"\n')
    return folder


def the_ontology(folder: Path, turtle: str = FOOD) -> Ontology:
    """Make the project, and return the records of its ontology."""

    return Workspace.load(a_project(folder, turtle)).load_snapshot("food").ontology


def describe(folder: Path, thing: str, *options: str) -> str:
    """Run ``semantic-agent describe food THING`` and return what it prints."""

    result = runner.invoke(app, ["describe", "food", thing, *options, "--project", str(folder)])
    assert result.exit_code == 0, result.output
    return result.output


# ----- a class ---------------------------------------------------------------------------


def test_a_class_in_a_line(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    # The sort, the name, one label, and what it is directly a subclass of.
    # (VegetarianDish has a French label only, which shares no word with
    # its name: the label stands beside the name. See test_names.py.)
    assert card_of(ontology, NS + "Margherita", "line") == (
        'class Margherita "Margherita pizza": '
        'subclass of NamedPizza, VegetarianDish "Plat végétarien"'
    )
    # A label that says the same as the name is left out.
    assert card_of(ontology, NS + "Pizza", "line") == "class Pizza: subclass of Food"
    # No label and no superclass: the sort and the name.
    assert card_of(ontology, NS + "Food", "line") == "class Food"
    # A class that is no longer in use says so.
    assert card_of(ontology, NS + "OldPizza", "line") == (
        "class OldPizza (deprecated): subclass of Pizza"
    )
    # A class defined as "Pizza and ..." is a subclass of Pizza.
    assert card_of(ontology, NS + "CheesyPizza", "line") == "class CheesyPizza: subclass of Pizza"


def test_a_class_in_a_paragraph(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "Margherita", "paragraph").splitlines() == [
        f"class Margherita  <{NS}Margherita>",
        "  label: Margherita pizza",
        '  subclass of: NamedPizza, VegetarianDish "Plat végétarien"',
        "  indirect superclasses: Food, Pizza",
        "  definition: A pizza with tomato and mozzarella.",
        # The other subclasses of NamedPizza and of VegetarianDish: four,
        # of which three are named.
        "  siblings: Capricciosa, Diavola, Marinara and 1 more",
    ]


def test_a_paragraph_has_the_formulas_of_a_class(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    # A formula it is a subclass of stands after the named classes.
    assert card_of(ontology, NS + "SpicyPizza", "paragraph").splitlines() == [
        f"class SpicyPizza  <{NS}SpicyPizza>",
        "  subclass of: Pizza, hasTopping some Topping",
        "  indirect superclasses: Food",
        "  siblings: CheesyPizza, NamedPizza, OldPizza",
    ]
    # A formula it is defined by has a line of its own.
    assert card_of(ontology, NS + "CheesyPizza", "paragraph").splitlines() == [
        f"class CheesyPizza  <{NS}CheesyPizza>",
        "  subclass of: Pizza",
        "  indirect superclasses: Food",
        "  equivalent to: (Pizza and hasTopping some CheeseTopping)",
        "  siblings: NamedPizza, OldPizza, SpicyPizza",
    ]


def test_a_paragraph_of_a_class_with_nothing_but_its_name(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    # No label, no definition, no superclass, and so no sibling.
    assert card_of(ontology, NS + "Food", "paragraph") == f"class Food  <{NS}Food>"
    # A deprecated class says so on a line of its own.
    assert card_of(ontology, NS + "OldPizza", "paragraph").splitlines()[:2] == [
        f"class OldPizza  <{NS}OldPizza>",
        "  deprecated",
    ]


def test_a_class_in_full(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "NamedPizza", "full").splitlines() == [
        f"class NamedPizza  <{NS}NamedPizza>",
        "  subclass of: Pizza",
        "  ancestors: Pizza, Food",
        "  subclasses: Capricciosa, Diavola, Margherita, Marinara, Napoletana",
    ]
    # Every label, the definition whole, and how many classes lie below.
    of_pizza = card_of(ontology, NS + "Pizza", "full")
    assert '  labels: "Pizza"@en, "Pizza pie"@en, "Pizza"@it' in of_pizza
    assert "- every pizza of the restaurant by the harbour" in of_pizza
    assert "  subclasses: CheesyPizza, NamedPizza, OldPizza, SpicyPizza" in of_pizza
    assert "  descendants: 9 classes" in of_pizza
    # The properties it is the domain of, each with its range; one that
    # states no range would be named alone.
    assert "  domain of: hasTopping (range Topping)" in of_pizza
    assert "  domain of: hasPrice" in card_of(ontology, NS + "Food", "full").splitlines()
    # The properties it is the range of, each with its domain.
    assert "  range of: hasTopping (domain Pizza)" in card_of(ontology, NS + "Topping", "full")
    assert "  (the properties of its superclasses apply to it as well)" in of_pizza


# ----- a property ------------------------------------------------------------------------


def test_a_property_in_a_line(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "hasTopping", "line") == (
        'object property hasTopping "has topping": '
        "subproperty of hasIngredient; domain Pizza; range Topping"
    )
    # Only what the ontology states: this one has a domain and no range ...
    assert card_of(ontology, NS + "hasPrice", "line") == "data property hasPrice: domain Food"
    # ... and this one has neither.
    assert card_of(ontology, NS + "hasIngredient", "line") == "object property hasIngredient"


def test_a_property_in_a_paragraph(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "hasTopping", "paragraph").splitlines() == [
        f"object property hasTopping  <{NS}hasTopping>",
        "  label: has topping",
        "  definition: Links a pizza to a topping that lies on it.",
        "  subproperty of: hasIngredient",
        "  domain: Pizza",
        "  range: Topping",
        "  inverse of: isToppingOf",
    ]
    assert card_of(ontology, NS + "hasIngredient", "paragraph") == (
        f"object property hasIngredient  <{NS}hasIngredient>"
    )


def test_a_property_in_full(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "hasTopping", "full").splitlines() == [
        f"object property hasTopping  <{NS}hasTopping>",
        '  labels: "has topping"@en',
        "  definition: Links a pizza to a topping that lies on it.",
        "  subproperty of: hasIngredient",
        "  domain: Pizza",
        "  range: Topping",
        "  inverse of: isToppingOf",
    ]


# ----- an individual ---------------------------------------------------------------------


def test_an_individual_in_the_three_sizes(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "myLunch", "line") == (
        'individual myLunch "My lunch": type Margherita'
    )
    assert card_of(ontology, NS + "myLunch", "paragraph").splitlines() == [
        f"individual myLunch  <{NS}myLunch>",
        "  label: My lunch",
        "  types: Margherita",
    ]
    assert card_of(ontology, NS + "myLunch", "full").splitlines() == [
        f"individual myLunch  <{NS}myLunch>",
        '  labels: "My lunch"@en',
        "  types: Margherita",
    ]
    # An individual with no label and no class.
    assert card_of(ontology, NS + "plain", "line") == "individual plain"
    assert card_of(ontology, NS + "plain", "paragraph") == f"individual plain  <{NS}plain>"


# ----- which label is shown --------------------------------------------------------------


def test_the_one_label_is_the_english_one_and_of_several_the_first_by_the_alphabet() -> None:
    english = (Label("The classic", "en"), Label("Margherita pizza", "en"), Label("Pizza", "it"))
    british = (Label("Colour", "en-GB"), Label("Farbe", "de"))
    in_no_language = (Label("Belag", "de"), Label("Topping of a pizza", ""))
    in_other_languages = (Label("Plat végétarien", "fr"), Label("Gemüsegericht", "de"))

    assert one_label(english) == "Margherita pizza"
    # A label marked as the English of one country is an English one.
    assert one_label(british) == "Colour"
    # No English one: the one that names no language.
    assert one_label(in_no_language) == "Topping of a pizza"
    # Neither: the first the records hold.
    assert one_label(in_other_languages) == "Plat végétarien"
    assert one_label(()) is None


def test_a_card_shows_the_one_label(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    assert card_of(ontology, NS + "Topping", "line") == 'class Topping "Topping of a pizza"'
    assert card_of(ontology, NS + "VegetarianDish", "line") == (
        'class VegetarianDish "Plat végétarien": subclass of Food'
    )


# ----- how much of a definition a paragraph shows ----------------------------------------


def test_a_short_definition_is_shown_whole_on_one_line() -> None:
    assert beginning_of("A pizza with tomato.") == "A pizza with tomato."
    # Line breaks are taken out, and a leading "Scope note:" is left off.
    assert beginning_of("Scope note:\nA pizza\nwith   tomato.\n") == "A pizza with tomato."


def test_a_long_definition_is_cut_at_the_end_of_a_word(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    lines = card_of(ontology, NS + "Pizza", "paragraph").splitlines()

    # Twelve lines in the file; one line here, of at most 200 characters and three dots.
    assert lines[3] == (
        "  definition: A flat round bread, baked in a very hot oven, that carries a sauce, "
        "a cheese and other toppings. It is eaten warm and is cut into slices. Examples: "
        "- the pizza that Ann ate on Monday - every pizza of ..."
    )
    shown = lines[3].removeprefix("  definition: ").removesuffix(" ...")
    assert len(shown) <= 200


def test_where_a_definition_is_cut() -> None:
    exactly_200 = "word " * 39 + "words"
    one_more = exactly_200 + "!"
    cut_falls_on_a_space = "a" * 200 + " and more"
    one_long_word = "a" * 300

    # 200 characters fit.
    assert len(exactly_200) == 200
    assert beginning_of(exactly_200) == exactly_200
    # One more does not: the last word, which would be cut, is left off.
    assert beginning_of(one_more) == "word " * 38 + "word ..."
    # A cut between two words keeps the word before it whole.
    assert beginning_of(cut_falls_on_a_space) == "a" * 200 + " ..."
    # A text with no space at all is cut where it is.
    assert beginning_of(one_long_word) == "a" * 200 + " ..."


# ----- how many superclasses and siblings a paragraph names ------------------------------


def test_a_paragraph_names_the_ten_nearest_indirect_superclasses(tmp_path: Path) -> None:
    # A chain of fourteen classes: Level13 is a subclass of Level12, and so on up to Level0.
    chain = HEAD + ":Level0 a owl:Class .\n"
    for number in range(1, 14):
        chain += f":Level{number} a owl:Class ; rdfs:subClassOf :Level{number - 1} .\n"
    ontology = the_ontology(tmp_path, chain)

    paragraph = card_of(ontology, NS + "Level13", "paragraph").splitlines()
    full = card_of(ontology, NS + "Level13", "full").splitlines()

    assert paragraph == [
        f"class Level13  <{NS}Level13>",
        "  subclass of: Level12",
        # Twelve classes above Level12: the ten nearest, the nearest first.
        "  indirect superclasses: Level11, Level10, Level9, Level8, Level7, Level6, Level5, "
        "Level4, Level3, Level2 and 2 more",
    ]
    # In full, every class above is named.
    assert full[2].startswith("  ancestors: Level12, Level11, ")
    assert full[2].endswith("Level1, Level0")


def test_a_paragraph_has_no_line_for_what_there_is_none_of(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    # Pizza has one sibling, and nothing above its direct superclass.
    lines = card_of(ontology, NS + "Pizza", "paragraph").splitlines()

    assert lines[4:] == ['  siblings: VegetarianDish "Plat végétarien"']
    assert not [line for line in lines if line.startswith("  indirect superclasses:")]


# ----- the function ----------------------------------------------------------------------


def test_a_hierarchy_that_is_handed_over_gives_the_same_card(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)
    hierarchy = hierarchy_of(ontology)

    for size in THE_SIZES:
        with_it = card_of(ontology, NS + "Margherita", size, hierarchy)
        without_it = card_of(ontology, NS + "Margherita", size)
        assert with_it == without_it


def test_a_thing_the_ontology_does_not_have_has_no_card(tmp_path: Path) -> None:
    ontology = the_ontology(tmp_path)

    with pytest.raises(KeyError):
        card_of(ontology, NS + "Calzone", "line")


# ----- the command and the tool ----------------------------------------------------------


def test_describe_prints_the_card_in_the_size_asked_for(tmp_path: Path) -> None:
    project = a_project(tmp_path)
    ontology = Workspace.load(project).load_snapshot("food").ontology

    for size in THE_SIZES:
        printed = describe(project, "Margherita", "--size", size)
        assert printed == card_of(ontology, NS + "Margherita", size) + "\n"


def test_describe_is_in_full_unless_told_otherwise(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    assert describe(project, "Margherita") == describe(project, "Margherita", "--size", "full")


def test_describe_refuses_a_size_there_is_not(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    result = runner.invoke(
        app, ["describe", "food", "Pizza", "--size", "big", "--project", str(project)]
    )

    assert result.exit_code == 1
    assert result.output == "Error: --size must be line, paragraph or full\n"


def test_the_tool_takes_the_size_and_refuses_one_there_is_not(tmp_path: Path) -> None:
    context = ToolContext(workspace=Workspace.load(a_project(tmp_path)))
    registry = default_registry()

    in_a_line = registry.run(
        context, "describe_entity", {"ontology": "food", "entity": "Pizza", "size": "line"}
    )
    refused = registry.run(
        context, "describe_entity", {"ontology": "food", "entity": "Pizza", "size": "big"}
    )

    assert in_a_line.text == "class Pizza: subclass of Food"
    assert not refused.ok
    assert "size" in refused.text


def test_only_a_full_description_names_what_was_written_about_the_thing(tmp_path: Path) -> None:
    project = a_project(tmp_path)
    written = runner.invoke(
        app,
        [*WRITE_A_BLOCK, "--project", str(project)],
    )
    assert written.exit_code == 0, written.output

    assert "Written about this" in describe(project, "Pizza")
    assert "Written about this" not in describe(project, "Pizza", "--size", "paragraph")
    assert "Written about this" not in describe(project, "Pizza", "--size", "line")
