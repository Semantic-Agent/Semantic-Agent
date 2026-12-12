"""Tests for the hierarchy around a class (``ontology/hierarchy.py``).

Which class is a kind of which is read from the records, with no reasoner:
the parents a file states, and a class that is defined as "exactly B and
something more", or stated as a subclass of that, is a kind of B. These
tests go through the four lists
(parents, ancestors, children, descendants), what counts and what does
not, the two lines ``describe`` has for it, the tree, and the debug log.
"""

from pathlib import Path

from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import Ontology
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.tree import class_tree, classes_standing_alone
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

FOOD = "http://example.org/food#"

HEAD = """\
@prefix : <http://example.org/food#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

"""

# A small hierarchy with one class that has two parents:
#
#     Food
#       Pizza
#         NamedPizza
#           Margherita        (also a VegetarianDish)
#       VegetarianDish
#         Margherita
PIZZAS = (
    HEAD
    + """\
:Food a owl:Class .
:Pizza a owl:Class ; rdfs:subClassOf :Food .
:VegetarianDish a owl:Class ; rdfs:subClassOf :Food .
:NamedPizza a owl:Class ; rdfs:subClassOf :Pizza .
:Margherita a owl:Class ; rdfs:subClassOf :NamedPizza, :VegetarianDish .
:Topping a owl:Class .
:hasTopping a owl:ObjectProperty .
"""
)


def the_ontology(folder: Path, turtle: str) -> Ontology:
    """Make a project with one ontology, ``food``, and return its records."""

    (folder / "food.ttl").write_text(turtle, encoding="utf-8")
    write_manifest(folder, '[ontologies.food]\nsource = "food.ttl"\n')
    return Workspace.load(folder).load_snapshot("food").ontology


def names(iris: object) -> list[str]:
    """The last part of each IRI, in the order given."""

    return [iri.removeprefix(FOOD) for iri in iris]  # type: ignore[attr-defined]


def describe(folder: Path, thing: str) -> list[str]:
    """The lines of ``semantic-agent describe food THING``."""

    result = runner.invoke(app, ["describe", "food", thing, "--project", str(folder)])
    assert result.exit_code == 0
    return result.output.splitlines()


# ----- the four lists ---------------------------------------------------------------


def test_the_parents_and_the_children_of_a_class(tmp_path: Path) -> None:
    hierarchy = hierarchy_of(the_ontology(tmp_path, PIZZAS))

    assert names(hierarchy.parents_of(FOOD + "Margherita")) == ["NamedPizza", "VegetarianDish"]
    assert names(hierarchy.children_of(FOOD + "Food")) == ["Pizza", "VegetarianDish"]
    # A class at the top has no parent, and one at the bottom no child.
    assert hierarchy.parents_of(FOOD + "Food") == ()
    assert hierarchy.children_of(FOOD + "Margherita") == ()


def test_the_ancestors_are_every_class_above_the_nearest_first_and_each_once(
    tmp_path: Path,
) -> None:
    hierarchy = hierarchy_of(the_ontology(tmp_path, PIZZAS))

    # Level by level: its parents, then theirs. Food is reached by two
    # ways and named once.
    assert names(hierarchy.ancestors_of(FOOD + "Margherita")) == [
        "NamedPizza",
        "VegetarianDish",
        "Food",
        "Pizza",
    ]
    assert hierarchy.ancestors_of(FOOD + "Food") == []


def test_the_descendants_are_every_class_below_the_nearest_first_and_each_once(
    tmp_path: Path,
) -> None:
    hierarchy = hierarchy_of(the_ontology(tmp_path, PIZZAS))

    assert names(hierarchy.descendants_of(FOOD + "Food")) == [
        "Pizza",
        "VegetarianDish",
        "Margherita",
        "NamedPizza",
    ]
    assert hierarchy.descendants_of(FOOD + "Topping") == []


def test_a_ring_in_a_damaged_file_ends(tmp_path: Path) -> None:
    ring = HEAD + (
        ":A a owl:Class ; rdfs:subClassOf :B .\n"
        ":B a owl:Class ; rdfs:subClassOf :C .\n"
        ":C a owl:Class ; rdfs:subClassOf :A .\n"
    )
    hierarchy = hierarchy_of(the_ontology(tmp_path, ring))

    # Every other class of the ring, and never the class itself.
    assert names(hierarchy.ancestors_of(FOOD + "A")) == ["B", "C"]
    assert names(hierarchy.descendants_of(FOOD + "A")) == ["C", "B"]


# ----- what counts as "is a kind of" --------------------------------------------------


def test_a_class_defined_as_exactly_b_and_something_more_is_a_kind_of_b(tmp_path: Path) -> None:
    defined = PIZZAS + (
        ":CheesyPizza a owl:Class ; owl:equivalentClass [ a owl:Class ;\n"
        "    owl:intersectionOf ( :Pizza [ a owl:Restriction ;\n"
        "        owl:onProperty :hasTopping ; owl:someValuesFrom :Topping ] ) ] .\n"
    )
    ontology = the_ontology(tmp_path, defined)
    hierarchy = hierarchy_of(ontology)

    # The file states no subClassOf for it: the record has no parent.
    assert ontology.classes[FOOD + "CheesyPizza"].parents == ()
    # The hierarchy reads the definition.
    assert names(hierarchy.parents_of(FOOD + "CheesyPizza")) == ["Pizza"]
    assert names(hierarchy.ancestors_of(FOOD + "CheesyPizza")) == ["Pizza", "Food"]
    assert "CheesyPizza" in names(hierarchy.children_of(FOOD + "Pizza"))


def test_a_class_stated_as_a_subclass_of_b_and_something_more_is_a_kind_of_b_too(
    tmp_path: Path,
) -> None:
    stated = PIZZAS + (
        ":SpicyPizza a owl:Class ; rdfs:subClassOf [ a owl:Class ;\n"
        "    owl:intersectionOf ( :Pizza [ a owl:Restriction ;\n"
        "        owl:onProperty :hasTopping ; owl:someValuesFrom :Topping ] ) ] .\n"
        # A subclass of a formula with no "and" in it has no parent from it.
        ":Topped a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;\n"
        "    owl:onProperty :hasTopping ; owl:someValuesFrom :Topping ] .\n"
    )
    ontology = the_ontology(tmp_path, stated)
    hierarchy = hierarchy_of(ontology)

    assert ontology.classes[FOOD + "SpicyPizza"].parents == ()
    assert names(hierarchy.parents_of(FOOD + "SpicyPizza")) == ["Pizza"]
    assert names(hierarchy.ancestors_of(FOOD + "SpicyPizza")) == ["Pizza", "Food"]
    assert hierarchy.parents_of(FOOD + "Topped") == ()


def test_an_and_inside_an_and_is_read_too_and_a_stated_parent_is_kept(tmp_path: Path) -> None:
    defined = PIZZAS + (
        ":Special a owl:Class ; rdfs:subClassOf :Topping ; owl:equivalentClass [ a owl:Class ;\n"
        "    owl:intersectionOf ( :Pizza [ a owl:Class ;\n"
        "        owl:intersectionOf ( :VegetarianDish :NamedPizza ) ] ) ] .\n"
    )
    hierarchy = hierarchy_of(the_ontology(tmp_path, defined))

    assert names(hierarchy.parents_of(FOOD + "Special")) == [
        "NamedPizza",
        "Pizza",
        "Topping",
        "VegetarianDish",
    ]


def test_a_class_that_is_merely_the_same_as_another_or_one_of_several_has_no_parent_from_it(
    tmp_path: Path,
) -> None:
    others = PIZZAS + (
        # The same as one named class: each would be the other's parent.
        ":Pie a owl:Class ; owl:equivalentClass :Pizza .\n"
        # "A or B" is a kind of neither.
        ":Dish a owl:Class ; owl:equivalentClass [ a owl:Class ;\n"
        "    owl:unionOf ( :Pizza :VegetarianDish ) ] .\n"
    )
    hierarchy = hierarchy_of(the_ontology(tmp_path, others))

    assert hierarchy.parents_of(FOOD + "Pie") == ()
    assert hierarchy.parents_of(FOOD + "Dish") == ()
    assert "Pie" not in names(hierarchy.children_of(FOOD + "Pizza"))


def test_a_skos_concept_is_below_its_broader_concept(tmp_path: Path) -> None:
    concepts = HEAD + (
        ":food a skos:Concept .\n"
        ":pizza a skos:Concept ; skos:broader :food .\n"
        ":margherita a skos:Concept ; skos:broader :pizza .\n"
    )
    hierarchy = hierarchy_of(the_ontology(tmp_path, concepts))

    assert names(hierarchy.ancestors_of(FOOD + "margherita")) == ["pizza", "food"]


def test_a_parent_from_outside_the_ontology_is_named_and_nothing_is_known_above_it(
    tmp_path: Path,
) -> None:
    outside = HEAD + ":Cook a owl:Class ; rdfs:subClassOf <http://xmlns.com/foaf/0.1/Person> .\n"
    hierarchy = hierarchy_of(the_ontology(tmp_path, outside))

    assert hierarchy.ancestors_of(FOOD + "Cook") == ["http://xmlns.com/foaf/0.1/Person"]


# ----- what 'describe' says -----------------------------------------------------------


def test_describe_names_the_ancestors_above_the_direct_superclasses(tmp_path: Path) -> None:
    the_ontology(tmp_path, PIZZAS)

    lines = describe(tmp_path, "Margherita")

    assert "  subclass of: NamedPizza, VegetarianDish" in lines
    # Everything above, the nearest first: the direct ones, then what is above them.
    assert "  ancestors: NamedPizza, VegetarianDish, Food, Pizza" in lines


def test_describe_leaves_the_ancestors_out_where_the_direct_superclasses_are_all_there_is(
    tmp_path: Path,
) -> None:
    the_ontology(tmp_path, PIZZAS)

    lines = describe(tmp_path, "Pizza")

    assert "  subclass of: Food" in lines
    assert not [line for line in lines if line.startswith("  ancestors:")]


def test_describe_says_how_many_descendants_there_are_where_that_is_more_than_the_subclasses(
    tmp_path: Path,
) -> None:
    the_ontology(tmp_path, PIZZAS)

    of_food = describe(tmp_path, "Food")
    of_a_named_pizza = describe(tmp_path, "NamedPizza")

    assert "  subclasses: Pizza, VegetarianDish" in of_food
    assert "  descendants: 4 classes" in of_food
    # One subclass and nothing below it: the line would only repeat the one before.
    assert "  subclasses: Margherita" in of_a_named_pizza
    assert not [line for line in of_a_named_pizza if line.startswith("  descendants:")]


def test_describe_follows_a_definition_by_and(tmp_path: Path) -> None:
    defined = PIZZAS + (
        ":CheesyPizza a owl:Class ; owl:equivalentClass [ a owl:Class ;\n"
        "    owl:intersectionOf ( :Pizza [ a owl:Restriction ;\n"
        "        owl:onProperty :hasTopping ; owl:someValuesFrom :Topping ] ) ] .\n"
    )
    the_ontology(tmp_path, defined)

    of_the_defined_class = describe(tmp_path, "CheesyPizza")
    of_pizza = describe(tmp_path, "Pizza")

    assert "  subclass of: Pizza" in of_the_defined_class
    assert "  ancestors: Pizza, Food" in of_the_defined_class
    assert "  equivalent to: (Pizza and hasTopping some Topping)" in of_the_defined_class
    assert "  subclasses: CheesyPizza, NamedPizza" in of_pizza


# ----- the tree -----------------------------------------------------------------------


def test_the_tree_draws_a_class_defined_by_and_under_its_parent(tmp_path: Path) -> None:
    defined = PIZZAS + (
        ":CheesyPizza a owl:Class ; owl:equivalentClass [ a owl:Class ;\n"
        "    owl:intersectionOf ( :Pizza [ a owl:Restriction ;\n"
        "        owl:onProperty :hasTopping ; owl:someValuesFrom :Topping ] ) ] .\n"
    )
    ontology = the_ontology(tmp_path, defined)

    tree = class_tree(ontology)

    assert list(tree.lines) == [
        "Food",
        "  Pizza",
        "    CheesyPizza",
        "    NamedPizza",
        "      Margherita",
        "  VegetarianDish",
        "    Margherita",
    ]
    # It has a place in the tree now, so it does not stand alone; Topping does.
    assert names(classes_standing_alone(ontology)) == ["Topping"]


# ----- the debug log ------------------------------------------------------------------


def test_the_detailed_debug_log_says_how_large_the_hierarchy_is(tmp_path: Path) -> None:
    the_ontology(tmp_path, PIZZAS)

    def log_of(level: str) -> str:
        runner.invoke(app, [level, "describe", "food", "Margherita", "--project", str(tmp_path)])
        logs = sorted(
            (tmp_path / ".semantic-space" / "cache" / "logs").glob("*.log"),
            key=lambda file: file.stat().st_mtime_ns,
        )
        return logs[-1].read_text(encoding="utf-8")

    # A step that only reads, and is quick: a detail.
    assert "hierarchy: 6 classes, 5 links" in log_of("--debug-all")
    assert "hierarchy:" not in log_of("--debug")
