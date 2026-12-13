"""Tests for how a thing is named in a list (``ontology/names.py``).

A thing is named by the last part of its IRI. A thesaurus often names its
concepts by ids, and a list of ids says nothing. So the label stands beside
the name where the two share no word: ``_8bca4bf1 "Bronze age"``. These
tests go through the rule, and through the lists that follow it: the tree,
the card, the candidates of matching and the pairs of an alignment.
"""

from pathlib import Path

from typer.testing import CliRunner

from semantic_agent.agents.context import briefing
from semantic_agent.cli import app
from semantic_agent.ontology import Label
from semantic_agent.ontology.names import name_in, name_with_label
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

PERIODS = "http://example.org/periods/"
AGES = "http://example.org/ages/Concept/"

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""

# A small thesaurus whose concepts are named by ids and labelled in German,
# one of them also in English:
#
#     _a1 "Chronologie"
#       _b2 "Bronze age"   (German: Bronzezeit)
#       _c3 "Eisenzeit"
PERIODS_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/periods/> .

:_a1 a skos:Concept ; skos:prefLabel "Chronologie"@de .
:_b2 a skos:Concept ; skos:broader :_a1 ;
    skos:prefLabel "Bronzezeit"@de , "Bronze age"@en .
:_c3 a skos:Concept ; skos:broader :_a1 ; skos:prefLabel "Eisenzeit"@de .
"""
)

# A second one, named by numbers and labelled in English.
AGES_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/ages/Concept/> .

:7001 a skos:Concept ; skos:prefLabel "Periods"@en .
:7002 a skos:Concept ; skos:broader :7001 ; skos:prefLabel "Bronze age"@en .
:7003 a skos:Concept ; skos:broader :7001 ; skos:prefLabel "Late Bronze age"@en .
"""
)


def a_project(folder: Path) -> Path:
    """Make a project with the two thesauri, ``periods`` and ``ages``."""

    (folder / "periods.ttl").write_text(PERIODS_TTL, encoding="utf-8")
    (folder / "ages.ttl").write_text(AGES_TTL, encoding="utf-8")
    write_manifest(
        folder,
        '[ontologies.periods]\nsource = "periods.ttl"\n\n[ontologies.ages]\nsource = "ages.ttl"\n',
    )
    return folder


def run(project: Path, *words: str) -> str:
    """Run ``semantic-agent WORDS`` in the project, and return what it prints."""

    result = runner.invoke(app, [*words, "--project", str(project)])
    assert result.exit_code == 0, result.output
    return result.output


# ----- the rule --------------------------------------------------------------------------


def test_the_label_stands_beside_a_name_that_shares_no_word_with_it() -> None:
    bronze_age = (Label("Bronzezeit", "de"), Label("Bronze age", "en"))

    # An id says nothing of the label: the label is added. Of several
    # labels it is the English one.
    assert name_with_label(PERIODS + "_b2", bronze_age) == '_b2 "Bronze age"'
    assert name_with_label(AGES + "7002", (Label("Bronze age", "en"),)) == '7002 "Bronze age"'
    # A name that is a word of its own, and a label that is another.
    assert name_with_label("http://example.org/cmt#Chair", (Label("Chairman", "en"),)) == (
        'Chair "Chairman"'
    )


def test_a_name_that_shares_a_word_with_its_label_stands_alone() -> None:
    # The same words, written in another way.
    assert name_with_label(
        "http://www.cidoc-crm.org/cidoc-crm/E22_Human-Made_Object",
        (Label("E22 Human-Made Object", "en"),),
    ) == ("E22_Human-Made_Object")
    # One word in common is enough: the name can be read.
    assert name_with_label(
        "http://example.org/food#Margherita", (Label("Margherita pizza", "en"),)
    ) == ("Margherita")
    # No label at all.
    assert name_with_label("http://example.org/food#Food", ()) == "Food"


def test_a_thing_the_ontology_does_not_have_is_named_by_its_name_alone(tmp_path: Path) -> None:
    ontology = Workspace.load(a_project(tmp_path)).load_snapshot("periods").ontology

    assert name_in(ontology, PERIODS + "_b2") == '_b2 "Bronze age"'
    # A class of another vocabulary, and any thing when no ontology is at hand.
    assert name_in(ontology, "http://www.w3.org/2002/07/owl#Thing") == "Thing"
    assert name_in(None, PERIODS + "_b2") == "_b2"


# ----- the lists that follow it ----------------------------------------------------------


def test_the_tree_of_a_thesaurus_can_be_read(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    assert run(project, "tree", "periods").splitlines()[:3] == [
        '_a1 "Chronologie"',
        '  _b2 "Bronze age"',
        '  _c3 "Eisenzeit"',
    ]


def test_the_lists_of_a_card_name_things_with_their_labels(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    assert run(project, "describe", "periods", "_b2", "--size", "line") == (
        'class _b2 "Bronze age": subclass of _a1 "Chronologie"\n'
    )
    assert run(project, "describe", "periods", "_b2", "--size", "paragraph").splitlines() == [
        f"class _b2  <{PERIODS}_b2>",
        "  label: Bronze age",
        '  subclass of: _a1 "Chronologie"',
        '  siblings: _c3 "Eisenzeit"',
    ]
    assert '  subclasses: _b2 "Bronze age", _c3 "Eisenzeit"' in run(
        project, "describe", "periods", "_a1"
    )


def test_what_an_agent_is_told_of_a_thesaurus_can_be_read(tmp_path: Path) -> None:
    # A concept that stands alone, and a property between two concepts.
    with_more = PERIODS_TTL + (
        ':_d4 a skos:Concept ; skos:prefLabel "Holozän"@de .\n'
        ':_p1 a owl:ObjectProperty ; <http://www.w3.org/2000/01/rdf-schema#label> "follows"@en ;\n'
        "    <http://www.w3.org/2000/01/rdf-schema#domain> :_b2 ;\n"
        "    <http://www.w3.org/2000/01/rdf-schema#range> :_c3 .\n"
    )
    project = a_project(tmp_path)
    (project / "periods.ttl").write_text(with_more, encoding="utf-8")

    told = briefing(Workspace.load(project))

    # The tree, the classes that stand alone and the properties all carry labels.
    assert '      _b2 "Bronze age"' in told
    assert '  classes with no parent and nothing below them: _d4 "Holozän"' in told
    assert '  properties: _p1 "follows" (domain _b2 "Bronze age", range _c3 "Eisenzeit")' in told


def test_the_candidates_of_a_thesaurus_can_be_read(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    listing = run(project, "alignment", "candidates", "periods", "ages").splitlines()

    assert 'class _b2 "Bronze age": 1.00 7002 "Bronze age" (easy), 0.56 7003 "Late Bronze age"' in (
        listing
    )
    # German against English: the words find nothing.
    assert 'class _c3 "Eisenzeit": no candidate' in listing
    # A part is named by its root, with its label.
    in_a_part = run(project, "alignment", "candidates", "periods", "ages", "--source-root", "_a1")
    assert in_a_part.startswith('periods (_a1 "Chronologie" and its descendants) -> ages: ')


def test_the_pairs_of_an_alignment_can_be_read(tmp_path: Path) -> None:
    project = a_project(tmp_path)
    kept = run(project, "alignment", "match", "periods", "ages", "--method", "words")
    alignment_id = kept.split()[2].rstrip(":")

    shown = run(project, "alignment", "show", alignment_id)

    assert '  1  _b2 "Bronze age" = 7002 "Bronze age"  0.90  proposed  by equal names' in shown
