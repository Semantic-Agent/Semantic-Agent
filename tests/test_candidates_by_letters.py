"""Tests for candidates by letters: another way to look for pairs, beside words.

``alignments/by_letters.py`` finds, for each class and property of one
ontology, the things of another whose names are written alike; alternative
labels and synonyms count too. A person asks for them with ``alignment
candidates A B --method letters``, an agent with the argument ``method`` of
its tool. These tests go through the other names that are read, what is
found, when a pair is easy, the command, and an agent that chooses.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, run_agent
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import candidates_between, part_below
from semantic_agent.alignments.by_letters import candidates_by_letters
from semantic_agent.cli import app
from semantic_agent.cli_chat import run_command_in_chat
from semantic_agent.ontology import Label, Ontology
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

P = "http://example.org/periods#"
A = "http://example.org/ages#"

# What the first has, and what answers to it in the second:
#
#     p2 Copper Age     Chalcolithic, which has "Copper Age" as a synonym
#     p4 Submycenean    Submycenaean: no word in common, but most letters
#     p5 Bronze Age     Bronze_Age: the same letters, and no rival
#     p6 Iron Age       two classes have this label: rivals
#     skos:Note         is in both
PERIODS = """\
@prefix : <http://example.org/periods#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:p1 a skos:Concept ; skos:prefLabel "Prehistory"@en .
:p2 a skos:Concept ; skos:prefLabel "Copper Age"@en, "Kupferzeit"@de ; skos:broader :p1 ;
    skos:altLabel "Aeneolithic"@en, "Copper Age"@en ; skos:hiddenLabel "Coper Age" .
:p4 a skos:Concept ; skos:prefLabel "Submycenean"@en ; skos:broader :p1 .
:p5 a skos:Concept ; skos:prefLabel "Bronze Age"@en ; skos:broader :p1 .
:p6 a skos:Concept ; skos:prefLabel "Iron Age"@en ; skos:broader :p1 .
skos:Note a owl:Class .
"""
AGES = """\
@prefix : <http://example.org/ages#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix obo: <http://www.geneontology.org/formats/oboInOwl#> .

:Period a owl:Class .
:Chalcolithic a owl:Class ; rdfs:label "Chalcolithic"@en ; rdfs:subClassOf :Period ;
    obo:hasRelatedSynonym :synonym1 ; obo:hasExactSynonym "Eneolithic" ;
    obo:hasBroadSynonym "Stone Age" .
:synonym1 rdfs:label "Copper Age" .
:Submycenaean a owl:Class ; rdfs:label "Submycenaean"@en ; rdfs:subClassOf :Period .
:b a owl:Class ; rdfs:label "Bronze_Age" ; rdfs:subClassOf :Period .
:i1 a owl:Class ; rdfs:label "Iron Age" .
:i2 a owl:Class ; rdfs:label "Iron Age" .
:hasBegin a owl:DatatypeProperty ; rdfs:domain :Period .
skos:Note a owl:Class .
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the two vocabularies, ``periods`` and ``ages``."""

    (tmp_path / "periods.ttl").write_text(PERIODS, encoding="utf-8")
    (tmp_path / "ages.ttl").write_text(AGES, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.periods]\nsource = "periods.ttl"\n\n[ontologies.ages]\nsource = "ages.ttl"\n',
    )
    return tmp_path


@pytest.fixture
def both(project: Path) -> tuple[Ontology, Ontology]:
    workspace = Workspace.load(project)
    return workspace.load_snapshot("periods").ontology, workspace.load_snapshot("ages").ontology


def run(project: Path, *words: str) -> str:
    """Run ``alignment candidates periods ages ...`` and return what it prints."""

    command = ["alignment", "candidates", "periods", "ages", *words, "--project", str(project)]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    return result.output


# ----- other names ---------------------------------------------------------------------


def test_alternative_and_hidden_labels_are_read_into_a_field_of_their_own(
    both: tuple[Ontology, Ontology],
) -> None:
    copper = both[0].classes[P + "p2"]

    # "Copper Age" is a label too, so it is no other name.
    assert copper.other_names == (Label("Coper Age"), Label("Aeneolithic", "en"))
    assert {label.text for label in copper.labels} == {"Copper Age", "Kupferzeit"}


def test_synonyms_are_read_as_a_text_and_as_a_thing_with_a_label_but_not_a_broad_one(
    both: tuple[Ontology, Ontology],
) -> None:
    chalcolithic = both[1].classes[A + "Chalcolithic"]

    assert [name.text for name in chalcolithic.other_names] == ["Copper Age", "Eneolithic"]


# ----- what is found -------------------------------------------------------------------


def test_names_without_a_word_in_common_are_found_where_words_find_nothing(
    both: tuple[Ontology, Ontology],
) -> None:
    by_words = candidates_between(*both, "periods", "ages").of(P + "p4")
    by_letters = candidates_by_letters(*both, "periods", "ages").of(P + "p4")

    assert by_words is not None
    assert by_words.candidates == ()
    assert by_letters is not None
    assert by_letters.candidates[0].iri == A + "Submycenaean"


def test_a_synonym_finds_its_thing_and_is_named_but_makes_no_easy_pair(
    both: tuple[Ontology, Ontology],
) -> None:
    copper = candidates_by_letters(*both, "periods", "ages").of(P + "p2")

    assert copper is not None
    best = copper.candidates[0]
    assert (best.iri, best.score, best.other_name) == (A + "Chalcolithic", 1.0, "Copper Age")
    # A synonym can be a little wider than the thing: that is for a model to say.
    assert copper.easy is None


def test_the_same_letters_in_a_label_of_each_and_no_rival_is_an_easy_pair(
    both: tuple[Ontology, Ontology],
) -> None:
    found = candidates_by_letters(*both, "periods", "ages")

    easy = {thing.iri: thing.easy for thing in found.things if thing.easy}
    # Iron Age has two partners of the same letters, so it has a rival.
    assert easy == {P + "p5": A + "b"}


def test_a_thing_of_both_ontologies_is_no_pair_and_a_property_gets_no_class(
    both: tuple[Ontology, Ontology],
) -> None:
    there = candidates_by_letters(*both, "periods", "ages").of(
        "http://www.w3.org/2004/02/skos/core#Note"
    )
    first, second = both
    begins = candidates_by_letters(second, first, "ages", "periods").of(A + "hasBegin")

    assert there is not None
    assert there.in_both
    assert begins is not None
    assert begins.candidates == ()


def test_only_a_part_of_either_ontology_is_looked_at_when_one_is_named(
    both: tuple[Ontology, Ontology],
) -> None:
    first, second = both
    found = candidates_by_letters(
        first,
        second,
        "periods",
        "ages",
        source_part=part_below(first, P + "p2"),
        target_part=part_below(second, A + "Submycenaean"),
    )

    (copper,) = found.things
    assert copper.iri == P + "p2"
    assert {candidate.iri for candidate in copper.candidates} <= {A + "Submycenaean"}


# ----- the command ---------------------------------------------------------------------


def test_the_command_lists_candidates_by_letters_and_says_by_which_other_name(
    project: Path,
) -> None:
    lines = run(project, "--method", "letters", "--limit", "1").splitlines()

    assert lines[0] == (
        "periods -> ages, by letters: 6 classes and properties; 4 with candidates, 1 of them "
        "easy; 1 without; 1 in both ontologies"
    )
    assert 'class p2 "Copper Age": 1.00 Chalcolithic (other name "Copper Age")' in lines
    assert 'class p5 "Bronze Age": 1.00 b "Bronze_Age" (easy)' in lines
    assert "class Note: the same thing in both ontologies" in lines


def test_one_thing_is_listed_with_a_candidate_on_each_line(project: Path) -> None:
    first, *others = run(project, "p2", "--method", "letters").splitlines()

    assert first == f'1.00  class  Chalcolithic  <{A}Chalcolithic> (other name "Copper Age")'
    assert len(others) >= 1


def test_without_the_option_the_command_compares_words_as_before(project: Path) -> None:
    assert run(project) == run(project, "--method", "words")
    assert "by letters" not in run(project)
    # Five by words, and ten by letters, unless a number is given.
    assert run(project) == run(project, "--limit", "5")
    assert run(project, "--method", "letters") == run(
        project, "--method", "letters", "--limit", "10"
    )


def test_another_method_is_refused_with_the_two_there_are(project: Path) -> None:
    result = runner.invoke(
        app,
        ["alignment", "candidates", "periods", "ages", "--method", "x", "--project", str(project)],
    )

    assert result.exit_code == 1
    assert "--method is words or letters, not 'x'" in result.output


def test_it_can_be_typed_after_a_slash_in_a_chat(project: Path) -> None:
    shown: list[str] = []

    words = ["alignment", "candidates", "periods", "ages", "--method", "letters"]
    run_command_in_chat(words, project, "ann", shown.append)

    assert "\n".join(shown) + "\n" == run(project, "--method", "letters")


# ----- an agent chooses ------------------------------------------------------------------


def test_an_agent_is_shown_the_two_ways_and_told_when_each_helps() -> None:
    tool = default_registry().find("find_candidates")
    assert tool is not None

    assert tool.schema()["properties"]["method"]["enum"] == ["words", "letters"]
    assert "Take letters where words find few or no candidates" in tool.description
    # Who has the tool can choose: the assistant and the matcher.
    for name in ("assistant", "matcher"):
        assert "find_candidates" in AGENTS[name].tools


def test_the_matcher_finds_by_letters_what_it_did_not_find_by_words(project: Path) -> None:
    # One thing, asked about both ways, as the description suggests.
    asked = {"source": "periods", "target": "ages", "entity": "p4"}
    model = ScriptedProvider(
        [
            calls(("find_candidates", asked)),
            calls(("find_candidates", {**asked, "method": "letters"})),
            calls(("give_up", {"reason": "Only a look."})),
        ]
    )

    run_agent(
        AGENTS["matcher"],
        "Match periods with ages.",
        model,
        default_registry(),
        Workspace.load(project),
    )

    (by_words,), (by_letters,) = (sent.answers for sent in model.sent[1:3])
    assert by_words.text == "'p4' has no candidate in 'ages'."
    assert by_letters.text.startswith("0.64  class  Submycenaean")


def test_a_method_that_is_not_there_is_refused_with_the_two_there_are(project: Path) -> None:
    result = default_registry().run(
        ToolContext(workspace=Workspace.load(project)),
        "find_candidates",
        {"source": "periods", "target": "ages", "method": "meaning"},
    )

    assert not result.ok
    assert "'words' or 'letters'" in result.text


def test_the_debug_log_says_how_many_were_found_and_how_long_it_took(project: Path) -> None:
    command = ["--debug-all", "alignment", "candidates", "periods", "ages", "--method", "letters"]
    result = runner.invoke(app, [*command, "--project", str(project)])
    assert result.exit_code == 0

    (log_file,) = (Workspace.load(project).cache_dir / "logs").glob("*.log")
    (line,) = [
        line
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if "candidates by letters for" in line
    ]
    assert "'periods' in 'ages': 6 things, 4 with candidates, 1 easy, 1 in both" in line
    # A count and a time; no name of a thing.
    assert "Copper" not in line
