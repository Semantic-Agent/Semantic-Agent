"""Tests for the class hierarchy written as an indented tree.

The tree is what an agent is shown of an ontology before it starts, and
what the ``class_tree`` tool returns. See ``ontology/tree.py``.
"""

from pathlib import Path

import pytest

from semantic_agent.ontology import load_ontology
from semantic_agent.ontology.records import Ontology
from semantic_agent.ontology.tree import class_tree, classes_standing_alone
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

NS = "http://example.org/crm#"  # every name in the test ontology starts with this

# A small hierarchy shaped like CIDOC-CRM: one class at the top, and one
# class (Production) that has two parents.
CRM_TTL = """\
@prefix : <http://example.org/crm#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Entity a owl:Class .
:Event a owl:Class ; rdfs:subClassOf :Entity .
:Activity a owl:Class ; rdfs:subClassOf :Event .
:Beginning a owl:Class ; rdfs:subClassOf :Event .
:Modification a owl:Class ; rdfs:subClassOf :Activity .
:Production a owl:Class ; rdfs:subClassOf :Modification , :Beginning .
:Casting a owl:Class ; rdfs:subClassOf :Production .
:Place a owl:Class ; rdfs:subClassOf :Entity .
:Lonely a owl:Class .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    (tmp_path / "crm.ttl").write_text(CRM_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.crm]\nsource = "crm.ttl"\n')
    return Workspace.load(tmp_path)


@pytest.fixture
def ontology(workspace: Workspace) -> Ontology:
    return load_ontology(workspace.ontology_source("crm"))


def test_the_whole_tree_is_written_when_it_fits(ontology: Ontology) -> None:
    tree = class_tree(ontology)

    assert list(tree.lines) == [
        "Entity",
        "  Event",
        "    Activity",
        "      Modification",
        "        Production",
        "          Casting",
        "    Beginning",
        # A class with two parents appears under both; what is below it is
        # written out only the first time.
        "      Production  (shown above)",
        "  Place",
    ]
    assert tree.complete
    assert (tree.shown, tree.total, tree.levels, tree.all_levels) == (8, 8, 6, 6)
    # A class with no parent and no children is not part of the hierarchy.
    assert "Lonely" not in tree.lines


def test_a_tree_that_does_not_fit_is_cut_at_a_level(ontology: Ontology) -> None:
    tree = class_tree(ontology, max_lines=5)

    # Three levels fit in five lines; four levels would need six.
    assert list(tree.lines) == [
        "Entity",
        "  Event",
        "    Activity  (3 below it, not shown)",
        "    Beginning  (2 below it, not shown)",
        "  Place",
    ]
    assert not tree.complete
    assert (tree.shown, tree.total, tree.levels, tree.all_levels) == (5, 8, 3, 6)


def test_the_depth_can_be_limited(ontology: Ontology) -> None:
    tree = class_tree(ontology, max_levels=2)

    assert list(tree.lines) == ["Entity", "  Event  (5 below it, not shown)", "  Place"]


def test_a_part_of_the_tree_can_be_asked_for(ontology: Ontology) -> None:
    tree = class_tree(ontology, roots=[NS + "Activity"])

    assert list(tree.lines) == ["Activity", "  Modification", "    Production", "      Casting"]


def test_a_first_level_that_is_too_long_is_cut_and_says_so(tmp_path: Path) -> None:
    lines = [
        "@prefix : <http://example.org/crm#> .",
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
    ]
    for number in range(10):
        lines.append(f":Top{number} a owl:Class . :Child{number} rdfs:subClassOf :Top{number} .")
        lines.append(f":Child{number} a owl:Class .")
    (tmp_path / "wide.ttl").write_text("\n".join(lines), encoding="utf-8")

    tree = class_tree(load_ontology(tmp_path / "wide.ttl"), max_lines=4)

    assert len(tree.lines) == 5
    assert tree.lines[-1] == "... and 6 more at this level"
    assert not tree.complete


def test_a_loop_in_the_hierarchy_does_not_hang(tmp_path: Path) -> None:
    (tmp_path / "loop.ttl").write_text(
        "@prefix : <http://example.org/crm#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Top a owl:Class .\n"
        ":A a owl:Class ; rdfs:subClassOf :Top , :B .\n"
        ":B a owl:Class ; rdfs:subClassOf :A .\n",
        encoding="utf-8",
    )

    tree = class_tree(load_ontology(tmp_path / "loop.ttl"))

    assert list(tree.lines) == ["Top", "  A", "    B", "      A  (shown above)"]


# Three branches of eight classes. The top classes of two branches have a
# parent that is not a class of this file: owl:Thing and foaf:Person.
ZOO_TTL = """\
@prefix : <http://example.org/zoo#> .
@prefix foaf: <http://xmlns.com/foaf/0.1/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Animal a owl:Class ; rdfs:subClassOf owl:Thing .
:Dog a owl:Class ; rdfs:subClassOf :Animal .
:Cat a owl:Class ; rdfs:subClassOf :Animal .
:Author a owl:Class ; rdfs:subClassOf foaf:Person .
:Poet a owl:Class ; rdfs:subClassOf :Author .
:Plant a owl:Class .
:Tree a owl:Class ; rdfs:subClassOf :Plant .
:Oak a owl:Class ; rdfs:subClassOf :Tree .
"""


def test_a_branch_under_a_parent_from_outside_the_file_is_shown(tmp_path: Path) -> None:
    (tmp_path / "zoo.ttl").write_text(ZOO_TTL, encoding="utf-8")

    tree = class_tree(load_ontology(tmp_path / "zoo.ttl"))

    assert list(tree.lines) == [
        "Animal",
        "  Cat",
        "  Dog",
        "Author",
        "  Poet",
        "Plant",
        "  Tree",
        "    Oak",
    ]
    assert tree.complete
    assert (tree.shown, tree.total) == (8, 8)


def test_a_class_whose_only_parent_is_outside_the_file_is_shown(tmp_path: Path) -> None:
    # Nothing is below Stone, but it has a parent, so it is part of the hierarchy.
    (tmp_path / "zoo.ttl").write_text(
        ZOO_TTL + ":Stone a owl:Class ; rdfs:subClassOf owl:Thing .\n", encoding="utf-8"
    )

    tree = class_tree(load_ontology(tmp_path / "zoo.ttl"))

    assert tree.lines[-1] == "Stone"
    assert tree.complete
    assert (tree.shown, tree.total) == (9, 9)


def test_a_tree_with_classes_that_no_root_leads_to_is_not_complete(tmp_path: Path) -> None:
    # A and B are each other's parent, so neither is a root: the tree cannot
    # show them, and must not say that it shows everything.
    (tmp_path / "loop.ttl").write_text(
        "@prefix : <http://example.org/crm#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Top a owl:Class .\n"
        ":Under a owl:Class ; rdfs:subClassOf :Top .\n"
        ":A a owl:Class ; rdfs:subClassOf :B .\n"
        ":B a owl:Class ; rdfs:subClassOf :A .\n",
        encoding="utf-8",
    )

    tree = class_tree(load_ontology(tmp_path / "loop.ttl"))

    assert list(tree.lines) == ["Top", "  Under"]
    assert not tree.complete
    assert (tree.shown, tree.total) == (2, 4)


def test_the_classes_that_stand_alone_are_found(ontology: Ontology) -> None:
    # Lonely has no parent and nothing below it. Place has a parent, and
    # Entity has children: neither stands alone.
    assert classes_standing_alone(ontology) == [NS + "Lonely"]


# ----- the tool ---------------------------------------------------------------------


def test_the_class_tree_tool(workspace: Workspace) -> None:
    registry = default_registry()
    context = ToolContext(workspace=workspace)

    whole = registry.run(context, "class_tree", {"ontology": "crm"})
    part = registry.run(context, "class_tree", {"ontology": "crm", "root": "activity"})
    cut = registry.run(context, "class_tree", {"ontology": "crm", "levels": 2})

    assert whole.ok
    assert whole.text.splitlines()[0] == "Entity"
    # Nine lines of tree, an empty line, and the classes that stand alone.
    assert len(whole.text.splitlines()) == 11
    assert part.text.splitlines() == [
        "Activity",
        "  Modification",
        "    Production",
        "      Casting",
    ]
    # A tree that is cut says how to see more.
    assert "Shown: the first 2 of 6 levels, 3 of 8 classes." in cut.text
    assert "name a class as 'root'" in cut.text


def test_the_class_tree_tool_explains_problems(workspace: Workspace) -> None:
    result = default_registry().run(
        ToolContext(workspace=workspace), "class_tree", {"ontology": "crm", "root": "Poem"}
    )

    assert not result.ok
    assert "nothing is called 'Poem'" in result.text


def test_the_class_tree_tool_shows_a_hierarchy_under_owl_thing(tmp_path: Path) -> None:
    (tmp_path / "small.ttl").write_text(
        "@prefix : <http://example.org/small#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Parent a owl:Class ; rdfs:subClassOf owl:Thing .\n"
        ":Child a owl:Class ; rdfs:subClassOf :Parent .\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.small]\nsource = "small.ttl"\n')
    context = ToolContext(workspace=Workspace.load(tmp_path))

    result = default_registry().run(context, "class_tree", {"ontology": "small"})

    assert result.ok
    assert result.text.splitlines() == ["Parent", "  Child"]


def test_the_class_tree_tool_lists_the_classes_that_stand_alone(workspace: Workspace) -> None:
    registry = default_registry()
    context = ToolContext(workspace=workspace)

    whole = registry.run(context, "class_tree", {"ontology": "crm"})
    cut = registry.run(context, "class_tree", {"ontology": "crm", "levels": 2})
    part = registry.run(context, "class_tree", {"ontology": "crm", "root": "activity"})

    # Lonely is not drawn as a top class of the tree. It comes in a list of
    # its own, below the tree.
    lines = whole.text.splitlines()
    assert "Lonely" not in lines[:9]
    assert lines[9:] == ["", "Classes with no parent and nothing below them (1): Lonely"]
    # A tree that is cut says so first, and ends with the same list.
    assert cut.text.splitlines()[-1] == lines[-1]
    assert "Shown: the first 2 of 6 levels" in cut.text
    # A part of the hierarchy is only that part.
    assert "Lonely" not in part.text


def flat_workspace(folder: Path, names: list[str], extra: str = "") -> Workspace:
    """Make a workspace whose ontology 'flat' has one class for each name, none with a parent."""

    lines = [
        "@prefix : <http://example.org/flat#> .",
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
    ]
    lines.extend(f":{name} a owl:Class ." for name in names)
    (folder / "flat.ttl").write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
    write_manifest(folder, '[ontologies.flat]\nsource = "flat.ttl"\n')
    return Workspace.load(folder)


def test_the_class_tree_tool_with_only_classes_that_stand_alone(tmp_path: Path) -> None:
    # A flat vocabulary: no class has a parent, so there is no tree to draw.
    context = ToolContext(workspace=flat_workspace(tmp_path, ["Cheese", "Apple", "Bread"]))

    result = default_registry().run(context, "class_tree", {"ontology": "flat"})

    assert result.ok
    assert result.text == "Classes with no parent and nothing below them (3): Apple, Bread, Cheese"


def test_the_class_tree_tool_cuts_a_long_list_of_classes_that_stand_alone(tmp_path: Path) -> None:
    # Five classes stand alone beside a hierarchy of two; the limit is two.
    workspace = flat_workspace(
        tmp_path,
        ["Stone1", "Stone2", "Stone3", "Stone4", "Stone5", "Animal"],
        extra=":Dog a owl:Class ; rdfs:subClassOf :Animal .\n",
    )

    result = default_registry().run(
        ToolContext(workspace=workspace), "class_tree", {"ontology": "flat", "limit": 2}
    )

    assert result.text.splitlines() == [
        "Animal",
        "  Dog",
        "",
        "Classes with no parent and nothing below them (5): Stone1, Stone2, "
        "and 3 more; search_entities finds any of them",
    ]
