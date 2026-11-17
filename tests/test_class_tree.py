"""Tests for the class hierarchy written as an indented tree.

The tree is what an agent is shown of an ontology before it starts, and
what the ``class_tree`` tool returns. See ``ontology/tree.py``.
"""

from pathlib import Path

import pytest

from semantic_agent.ontology import load_ontology
from semantic_agent.ontology.records import Ontology
from semantic_agent.ontology.tree import class_tree
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import MANIFEST_NAME, Workspace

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
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.crm]\nsource = "crm.ttl"\n', encoding="utf-8"
    )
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


# ----- the tool ---------------------------------------------------------------------


def test_the_class_tree_tool(workspace: Workspace) -> None:
    registry = default_registry()
    context = ToolContext(workspace=workspace)

    whole = registry.run(context, "class_tree", {"ontology": "crm"})
    part = registry.run(context, "class_tree", {"ontology": "crm", "root": "activity"})
    cut = registry.run(context, "class_tree", {"ontology": "crm", "levels": 2})

    assert whole.ok
    assert whole.text.splitlines()[0] == "Entity"
    assert len(whole.text.splitlines()) == 9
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
