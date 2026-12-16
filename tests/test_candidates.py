"""Tests for candidates by words, and for matching by words alone.

``alignments/candidates.py`` finds, for each class and property of one
ontology, the things of another that share words with it; an easy pair has
equal names and no rival. ``alignment candidates`` shows them, and
``alignment match --method words`` keeps the easy pairs as an alignment.
These tests go through the lists, what is compared with what, when a pair
is easy, what is kept, the two commands at the terminal and in a chat, the
tools, and the debug log.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider
from semantic_agent.alignments import AlignmentStore, candidates_between
from semantic_agent.cli import app
from semantic_agent.cli_chat import run_command_in_chat
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

CMT = "http://example.org/cmt#"
CONFERENCE = "http://example.org/conference#"

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

# Two small ontologies about conferences. What the first has, and what
# answers to it in the second:
#
#     Person, Paper       the same name
#     Author              the same name; the second also has Regular_author
#     ProgramCommittee    Program_committee: the same words, written otherwise
#     Chair, Chairman     both have the words of the second's Chairman (Chair by its label)
#     Document            the label of Contribution, and of Written_document
#     ConferenceMember    shares a word with three classes
#     Reviewer, Bid       nothing
#     hasName             has_name, which is an object property there
CMT_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/cmt#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Reviewer a owl:Class ; rdfs:subClassOf :Person .
:Paper a owl:Class .
:Document a owl:Class .
:ConferenceMember a owl:Class ; rdfs:subClassOf :Person .
:Bid a owl:Class .
:Chair a owl:Class ; rdfs:label "Chairman"@en .
:Chairman a owl:Class .
:ProgramCommittee a owl:Class .
:writePaper a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Paper .
:hasName a owl:DatatypeProperty .
:email a owl:DatatypeProperty .
:ann a owl:NamedIndividual , :Author .
"""
)

CONFERENCE_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/conference#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:label "Regular author"@en .
:Regular_author a owl:Class .
:Review a owl:Class .
:Paper a owl:Class .
:Contribution a owl:Class ; rdfs:label "Document"@en .
:Written_document a owl:Class ; rdfs:label "document"@en .
:Conference_participant a owl:Class .
:Committee_member a owl:Class .
:Chairman a owl:Class .
:Program_committee a owl:Class .
:Conference a owl:Class .
:Paper_award a owl:Class .
:has_name a owl:ObjectProperty .
:has_email a owl:DatatypeProperty .
:writes_paper a owl:ObjectProperty .
:name a owl:NamedIndividual .
"""
)

# What `alignment candidates cmt conference` prints.
THE_LISTING = """\
cmt -> conference: 13 classes and properties; 11 have candidates, 5 of them easy; 2 have none
class Author: 1.00 Author (easy), 0.50 Regular_author
class Bid: no candidate
class Chair "Chairman": 1.00 Chairman
class Chairman: 1.00 Chairman
class ConferenceMember: 0.43 Conference, 0.39 Committee_member, 0.28 Conference_participant
class Document: 1.00 Contribution "Document", 1.00 Written_document
class Paper: 1.00 Paper (easy), 0.39 Paper_award
class Person: 1.00 Person (easy)
class ProgramCommittee: 1.00 Program_committee (easy), 0.28 Committee_member
class Reviewer: no candidate
data property email: 0.56 has_email
data property hasName: 1.00 has_name (easy), 0.30 has_email
object property writePaper: 0.69 writes_paper
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the two ontologies, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.cmt]\nsource = "cmt.ttl"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n',
    )
    return tmp_path


def run(project: Path, *words: str) -> tuple[int, str]:
    """Run ``semantic-agent WORDS`` in the project; return the exit status and what it prints."""

    result = runner.invoke(app, [*words, "--project", str(project)])
    return result.exit_code, result.output


def candidates(project: Path, *words: str) -> str:
    """Run ``semantic-agent alignment candidates cmt conference WORDS``; return what it prints."""

    code, output = run(project, "alignment", "candidates", "cmt", "conference", *words)
    assert code == 0, output
    return output


def easy_pairs(project: Path) -> dict[str, str]:
    """The easy pairs of cmt and conference, by the short names of their two things."""

    workspace = Workspace.load(project)
    found = candidates_between(
        workspace.load_snapshot("cmt").ontology,
        workspace.load_snapshot("conference").ontology,
        "cmt",
        "conference",
    )
    return {
        thing.iri.removeprefix(CMT): thing.easy.removeprefix(CONFERENCE)
        for thing in found.things
        if thing.easy
    }


def log_of(project: Path, *words: str) -> str:
    """Run a command in debug mode, and return the log it wrote."""

    runner.invoke(app, [*words, "--project", str(project)])
    logs = sorted(
        (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
        key=lambda file: file.stat().st_mtime_ns,
    )
    return logs[-1].read_text(encoding="utf-8")


# ----- the candidates of every thing -----------------------------------------------------


def test_every_class_and_property_is_listed_with_its_candidates(project: Path) -> None:
    assert candidates(project) == THE_LISTING


def test_a_thing_gets_candidates_of_its_own_sort_only(project: Path) -> None:
    lines = candidates(project).splitlines()

    # The class Paper does not get the property writes_paper, though they share a word ...
    assert "class Paper: 1.00 Paper (easy), 0.39 Paper_award" in lines
    # ... and the property writePaper does not get the classes Paper and Paper_award.
    assert "object property writePaper: 0.69 writes_paper" in lines
    # A property gets properties of any kind: has_name is an object property there.
    assert "data property hasName: 1.00 has_name (easy), 0.30 has_email" in lines
    # Individuals are not listed, and are nobody's candidates: `ann` here, `name` there.
    assert not [line for line in lines if line.startswith("individual")]


def test_at_most_as_many_candidates_as_the_limit(project: Path) -> None:
    lines = candidates(project, "--limit", "1").splitlines()

    assert "class ConferenceMember: 0.43 Conference" in lines
    assert "class Paper: 1.00 Paper (easy)" in lines
    # A rival is a rival also where it is not shown: Document has two
    # partners with the same words, so the one that is left is not easy.
    assert 'class Document: 1.00 Contribution "Document"' in lines


def test_the_limit_must_be_one_the_tool_takes(project: Path) -> None:
    for limit in ("0", "51"):
        code, output = run(
            project, "alignment", "candidates", "cmt", "conference", "--limit", limit
        )
        assert (code, output) == (1, "Error: --limit must be between 1 and 50\n")


# ----- when a pair is easy ---------------------------------------------------------------


def test_an_easy_pair_has_the_same_words_and_no_rival_on_either_side(project: Path) -> None:
    assert easy_pairs(project) == {
        "Author": "Author",
        "Paper": "Paper",
        "Person": "Person",
        # The same words, written in another way.
        "ProgramCommittee": "Program_committee",
        "hasName": "has_name",
    }


def test_a_rival_on_its_own_side_makes_a_pair_not_easy(project: Path) -> None:
    # Document has the words of two classes of the second ontology.
    assert 'class Document: 1.00 Contribution "Document", 1.00 Written_document' in candidates(
        project
    )
    assert "Document" not in easy_pairs(project)


def test_a_rival_on_the_other_side_makes_a_pair_not_easy(project: Path) -> None:
    # Chair (by its label) and Chairman both have the words of the one
    # Chairman of the second ontology: neither pair is easy.
    lines = candidates(project).splitlines()

    assert 'class Chair "Chairman": 1.00 Chairman' in lines
    assert "class Chairman: 1.00 Chairman" in lines
    assert "Chair" not in easy_pairs(project)
    assert "Chairman" not in easy_pairs(project)


# ----- the candidates of one thing -------------------------------------------------------


def test_the_candidates_of_one_thing_are_lines_as_a_search_writes_them(project: Path) -> None:
    assert candidates(project, "Author").splitlines() == [
        f"1.00  class  Author  <{CONFERENCE}Author>  labels: Regular author  (easy)",
        f"0.50  class  Regular_author  <{CONFERENCE}Regular_author>",
    ]
    assert candidates(project, "ConferenceMember", "--limit", "2").splitlines() == [
        f"0.43  class  Conference  <{CONFERENCE}Conference>",
        f"0.39  class  Committee_member  <{CONFERENCE}Committee_member>",
    ]


def test_a_thing_with_no_candidate_says_so(project: Path) -> None:
    assert candidates(project, "Bid") == "'Bid' has no candidate in 'conference'.\n"


def test_the_beginning_of_a_word_counts_from_the_first_ontology_only(project: Path) -> None:
    # "review" is the beginning of "reviewer": Review of the second
    # ontology finds Reviewer of the first, at half ...
    code, from_the_second = run(project, "alignment", "candidates", "conference", "cmt", "Review")
    assert (code, from_the_second) == (0, f"0.50  class  Reviewer  <{CMT}Reviewer>\n")
    # ... and Reviewer does not find Review: "reviewer" begins no word there.
    assert candidates(project, "Reviewer") == "'Reviewer' has no candidate in 'conference'.\n"


def test_candidates_are_not_found_for_an_individual_or_a_name_nothing_has(project: Path) -> None:
    an_individual = run(project, "alignment", "candidates", "cmt", "conference", "ann")
    no_such_thing = run(project, "alignment", "candidates", "cmt", "conference", "Poster")

    assert an_individual == (
        1,
        "Error: 'ann' is an individual; candidates are found for classes and properties\n",
    )
    assert no_such_thing[0] == 1
    assert "nothing is called 'Poster' in ontology 'cmt'" in no_such_thing[1]


def test_candidates_need_two_ontologies_of_the_project(project: Path) -> None:
    twice = run(project, "alignment", "candidates", "cmt", "cmt")
    unknown = run(project, "alignment", "candidates", "cmt", "edas")

    assert twice == (
        1,
        "Error: candidates are found between two ontologies; 'cmt' was named twice\n",
    )
    assert unknown[0] == 1
    assert "no ontology named 'edas'" in unknown[1]


# ----- a thing that is in both ontologies ------------------------------------------------

# Both files declare a class of a vocabulary they both use, with the same
# IRI, as a thesaurus written in SKOS declares skos:Concept for itself. The
# first also has a class of its own that is labelled with the same word.
SHARED = "http://example.org/shared#Concept"
WITH_A_SHARED_CLASS = "<http://example.org/shared#Concept> a owl:Class .\n"


def a_project_with_a_shared_class(folder: Path) -> Path:
    """Make a project of the two ontologies, each with the shared class, and return its folder."""

    (folder / "cmt.ttl").write_text(
        CMT_TTL + WITH_A_SHARED_CLASS + ':Idea a owl:Class ; rdfs:label "Concept"@en .\n',
        encoding="utf-8",
    )
    (folder / "conference.ttl").write_text(CONFERENCE_TTL + WITH_A_SHARED_CLASS, encoding="utf-8")
    write_manifest(
        folder,
        '[ontologies.cmt]\nsource = "cmt.ttl"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n',
    )
    return folder


def test_a_thing_that_is_in_both_ontologies_is_no_pair(tmp_path: Path) -> None:
    project = a_project_with_a_shared_class(tmp_path)

    lines = candidates(project).splitlines()

    # It is counted apart, and has a line that says what it is.
    assert lines[0] == (
        "cmt -> conference: 15 classes and properties; 12 have candidates, 6 of them easy; "
        "2 have none; 1 is in both ontologies"
    )
    assert "class Concept: the same thing in both ontologies" in lines
    # Asked about alone, it says the same. (It is named by its IRI here:
    # "Concept" is also the label of another class of the first ontology.)
    assert candidates(project, SHARED) == (
        f"'{SHARED}' is the same thing in both ontologies, with the same IRI: it is no "
        "pair, and has no candidates.\n"
    )


def test_a_thing_that_is_in_both_can_still_be_the_partner_of_another(tmp_path: Path) -> None:
    project = a_project_with_a_shared_class(tmp_path)

    # Idea is labelled "Concept": the shared class is its candidate, and
    # has no rival, since the shared class itself is no pair.
    assert 'class Idea "Concept": 1.00 Concept (easy)' in candidates(project).splitlines()


def test_matching_does_not_keep_a_thing_paired_with_itself(tmp_path: Path) -> None:
    project = a_project_with_a_shared_class(tmp_path)

    run(project, "alignment", "match", "cmt", "conference", "--method", "words")

    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    pairs = [(pair.source, pair.target) for pair in alignment.pairs]
    assert (SHARED, SHARED) not in pairs
    assert (CMT + "Idea", SHARED) in pairs
    assert len(pairs) == 6


def test_the_debug_log_counts_the_things_that_are_in_both(tmp_path: Path) -> None:
    project = a_project_with_a_shared_class(tmp_path)

    log = log_of(project, "--debug-all", "alignment", "candidates", "cmt", "conference")

    assert (
        "candidates for 'cmt' in 'conference': 15 things, 12 with candidates, 6 easy, "
        "1 in both ontologies ("
    ) in log


# ----- a part of an ontology -------------------------------------------------------------


def a_block_about(project: Path, ontology: str, thing: str) -> str:
    """Take the block of everything ``ontology`` says about ``thing``, and return its id."""

    code, output = run(project, "block", "get", ontology, "--about", thing)
    assert code == 0, output
    # The first line names the block: "Block b-8c8c3f041f@c42cb272  (new)".
    return output.split()[1].partition("@")[0]


def test_a_class_names_the_part_below_it(project: Path) -> None:
    # Person, its three subclasses, and the property that has one of them as its domain.
    assert candidates(project, "--source-root", "Person").splitlines() == [
        "cmt (Person and its descendants) -> conference: 5 classes and properties; "
        "4 have candidates, 2 of them easy; 1 has none",
        "class Author: 1.00 Author (easy), 0.50 Regular_author",
        "class ConferenceMember: 0.43 Conference, 0.39 Committee_member, "
        "0.28 Conference_participant",
        "class Person: 1.00 Person (easy)",
        "class Reviewer: no candidate",
        "object property writePaper: 0.69 writes_paper",
    ]


def test_a_part_of_the_second_ontology_is_where_candidates_are_looked_for(project: Path) -> None:
    # Person of the second ontology has no subclass: only Person itself is looked at.
    lines = candidates(project, "--source-root", "Person", "--target-root", "Person").splitlines()

    assert lines[0] == (
        "cmt (Person and its descendants) -> conference (Person and its descendants): "
        "5 classes and properties; 1 has candidates, 1 of them easy; 4 have none"
    )
    assert "class Person: 1.00 Person (easy)" in lines
    assert "class Author: no candidate" in lines
    # One thing can be looked for in a part too.
    assert candidates(project, "Author", "--target-root", "Regular_author") == (
        f"0.50  class  Regular_author  <{CONFERENCE}Regular_author>\n"
    )
    assert candidates(project, "Bid", "--target-root", "Person") == (
        "'Bid' has no candidate in 'conference' (Person and its descendants).\n"
    )


def test_a_block_names_a_part_too(project: Path) -> None:
    block = a_block_about(project, "cmt", "Document")

    assert candidates(project, "--source-block", block).splitlines() == [
        f"cmt (block {block}) -> conference: 1 class or property; "
        "1 has candidates, 0 of them easy; 0 have none",
        'class Document: 1.00 Contribution "Document", 1.00 Written_document',
    ]
    # A block may be named with its version, as `block list` writes it.
    _code, listed = run(project, "block", "list")
    with_its_version = listed.split()[0]
    assert "@" in with_its_version
    assert candidates(project, "--source-block", with_its_version).splitlines()[1] == (
        'class Document: 1.00 Contribution "Document", 1.00 Written_document'
    )


def test_rivals_are_counted_within_the_parts_named(project: Path) -> None:
    block = a_block_about(project, "cmt", "Document")

    # In the whole of the second ontology Document has two partners with
    # its words, so neither is easy. Looked for under one of them only,
    # the other is no rival.
    in_a_part = candidates(project, "--source-block", block, "--target-root", "Written_document")

    assert in_a_part.splitlines()[1] == "class Document: 1.00 Written_document (easy)"
    # The same on the other side: Chair and Chairman both have the words
    # of Chairman there; with Chair alone asked about, it has no rival.
    assert 'class Chair "Chairman": 1.00 Chairman' in candidates(project).splitlines()
    chair = a_block_about(project, "cmt", "Chair")
    assert candidates(project, "--source-block", chair).splitlines()[1] == (
        'class Chair "Chairman": 1.00 Chairman (easy)'
    )


def test_matching_a_part_keeps_an_alignment_that_says_which_part(project: Path) -> None:
    block = a_block_about(project, "cmt", "Document")

    code, output = run(
        project,
        *("alignment", "match", "cmt", "conference", "--method", "words"),
        *("--source-block", block, "--target-root", "Written_document", "--by", "ann"),
    )

    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    assert code == 0
    assert output == (
        f"Kept alignment {alignment.id}: cmt (block {block}) -> "
        "conference (Written_document and its descendants), 1 pair, proposed. "
        f"See it with 'semantic-agent alignment show {alignment.id}'\n"
    )
    # The record holds the part of each side.
    assert (alignment.source_root, alignment.source_block) == ("", block)
    assert (alignment.target_root, alignment.target_block) == (CONFERENCE + "Written_document", "")
    assert [(pair.source, pair.target) for pair in alignment.pairs] == [
        (CMT + "Document", CONFERENCE + "Written_document")
    ]
    # `alignment list` marks it, and `alignment show` says which part.
    _code, listed = run(project, "alignment", "list")
    _code, shown = run(project, "alignment", "show", alignment.id)
    assert f"{alignment.id}  cmt (a part) -> conference (a part)  1 pair: 1 proposed" in listed
    assert f"  of cmt only: block {block}\n" in shown
    assert "  of conference only: Written_document and its descendants\n" in shown


def test_an_alignment_of_two_whole_ontologies_names_no_part(project: Path) -> None:
    run(project, "alignment", "match", "cmt", "conference", "--method", "words")
    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()

    _code, listed = run(project, "alignment", "list")
    _code, shown = run(project, "alignment", "show", alignment.id)

    assert (alignment.part_of("source"), alignment.part_of("target")) == ("", "")
    assert "(a part)" not in listed
    assert " only: " not in shown


def test_an_sssom_table_says_which_part_an_alignment_is_for(project: Path, tmp_path: Path) -> None:
    run(
        project,
        *("alignment", "match", "cmt", "conference", "--method", "words"),
        *("--source-root", "Person"),
    )
    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    table = tmp_path / "part.sssom.tsv"
    licence = "https://creativecommons.org/licenses/by/4.0/"

    code, output = run(
        project, "alignment", "export", alignment.id, "--to", str(table), "--license", licence
    )

    assert code == 0, output
    (described,) = [
        line
        for line in table.read_text(encoding="utf-8").splitlines()
        if line.startswith("#mapping_set_description:")
    ]
    assert "; of cmt only Person and its descendants" in described


def test_a_part_that_is_not_named_well_is_refused(project: Path) -> None:
    block = a_block_about(project, "cmt", "Document")
    command = ("alignment", "candidates", "cmt", "conference")

    both = run(project, *command, "--source-root", "Person", "--source-block", block)
    a_thing_and_a_part = run(project, *command, "Author", "--source-root", "Person")
    no_class = run(project, *command, "--source-root", "writePaper")
    of_the_other = run(project, *command, "--target-block", block)
    no_such_block = run(project, *command, "--source-block", "b-0000000000")

    assert both == (
        1,
        "Error: name a part of the first ontology by a root or by a block, not by both\n",
    )
    assert a_thing_and_a_part == (
        1,
        "Error: name one thing, or a part of the first ontology, not both\n",
    )
    assert no_class == (
        1,
        "Error: 'writePaper' is not a class of 'cmt'; a root is a class, and the part is "
        "that class and its descendants\n",
    )
    assert of_the_other == (1, f"Error: block {block} is a block of 'cmt', not of 'conference'\n")
    assert no_such_block == (
        1,
        "Error: there is no block 'b-0000000000'; see them with 'semantic-agent block list'\n",
    )


def test_a_block_about_no_class_and_no_property_names_no_part(project: Path) -> None:
    # The block about an individual: it is about nothing that has candidates.
    block = a_block_about(project, "cmt", "ann")

    code, output = run(
        project, "alignment", "candidates", "cmt", "conference", "--source-block", block
    )

    assert (code, output) == (
        1,
        f"Error: block {block} is about no class and no property of 'cmt'\n",
    )


def test_matching_a_part_with_no_easy_pair_names_the_part(project: Path) -> None:
    code, output = run(
        project,
        *("alignment", "match", "cmt", "conference", "--method", "words"),
        *("--source-root", "Bid"),
    )

    assert (code, output) == (
        0,
        "No class or property of 'cmt' (Bid and its descendants) has the same words as one "
        "of 'conference' with no rival: no alignment was kept.\n",
    )


def test_a_model_names_a_part_with_the_same_words(project: Path) -> None:
    context = ToolContext(workspace=Workspace.load(project), caller="assistant")

    result = default_registry().run(
        context,
        "find_candidates",
        {"source": "cmt", "target": "conference", "source_root": "Person", "limit": 1},
    )

    assert result.ok
    assert result.text.splitlines()[0].startswith(
        "cmt (Person and its descendants) -> conference: 5 "
    )
    assert "class Author: 1.00 Author (easy)" in result.text


def test_the_debug_log_names_the_part(project: Path) -> None:
    log = log_of(
        project,
        *("--debug-all", "alignment", "candidates", "cmt", "conference"),
        *("--source-root", "Person", "--target-root", "Person"),
    )

    assert (
        "candidates for 'cmt' (Person and its descendants) in "
        "'conference' (Person and its descendants): 5 things, 1 with candidates, 1 easy ("
    ) in log


# ----- matching by words alone -----------------------------------------------------------


def test_matching_by_words_keeps_the_easy_pairs_and_nothing_else(project: Path) -> None:
    code, output = run(
        project, "alignment", "match", "cmt", "conference", "--method", "words", "--by", "ann"
    )

    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    assert code == 0
    assert output == (
        f"Kept alignment {alignment.id}: cmt -> conference, 5 pairs, each proposed. "
        f"See it with 'semantic-agent alignment show {alignment.id}'\n"
    )
    # How it was made, and under whose name.
    assert (alignment.method, alignment.created_by) == ("by words", "ann")
    assert [(pair.source, pair.target) for pair in alignment.pairs] == [
        (CMT + "Author", CONFERENCE + "Author"),
        (CMT + "Paper", CONFERENCE + "Paper"),
        (CMT + "Person", CONFERENCE + "Person"),
        (CMT + "ProgramCommittee", CONFERENCE + "Program_committee"),
        (CMT + "hasName", CONFERENCE + "has_name"),
    ]
    # What each pair says of itself: the same, found by equal names, and
    # nearly as sure as a pair a person wrote. Nobody has decided on it.
    for pair in alignment.pairs:
        assert (pair.relation, pair.found_by, pair.confidence) == ("same", "by equal names", 0.9)
        assert (pair.status, pair.decided_by) == ("proposed", "")
    assert alignment.pairs[3].reason == "the same words: committee, program"


def test_a_matched_alignment_is_shown_and_listed_as_any_other(project: Path) -> None:
    run(project, "alignment", "match", "cmt", "conference", "--method", "words", "--by", "ann")
    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()

    _code, listed = run(project, "alignment", "list")
    _code, shown = run(project, "alignment", "show", alignment.id)

    assert listed.startswith(f"{alignment.id}  cmt -> conference  5 pairs: 5 proposed  by words  ")
    assert "  made by words by ann, " in shown
    assert "  1  Author           = Author             0.90  proposed  by equal names" in shown


def test_an_sssom_table_names_how_such_a_pair_was_found(project: Path, tmp_path: Path) -> None:
    run(project, "alignment", "match", "cmt", "conference", "--method", "words")
    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    table = tmp_path / "pairs.sssom.tsv"
    licence = "https://creativecommons.org/licenses/by/4.0/"

    code, output = run(
        project, "alignment", "export", alignment.id, "--to", str(table), "--license", licence
    )

    assert code == 0, output
    rows = [line for line in table.read_text(encoding="utf-8").splitlines() if "cmt:Paper" in line]
    (row,) = rows
    assert "skos:exactMatch" in row
    assert "semapv:LexicalMatching" in row
    assert "\t0.9\t" in row + "\t"


def test_matching_keeps_nothing_where_no_pair_is_easy(tmp_path: Path) -> None:
    # Two ontologies with no name in common.
    (tmp_path / "one.ttl").write_text(
        HEAD + "@prefix : <http://example.org/one#> .\n:Poem a owl:Class .\n", encoding="utf-8"
    )
    (tmp_path / "two.ttl").write_text(
        HEAD + "@prefix : <http://example.org/two#> .\n:Song a owl:Class .\n", encoding="utf-8"
    )
    write_manifest(
        tmp_path, '[ontologies.one]\nsource = "one.ttl"\n\n[ontologies.two]\nsource = "two.ttl"\n'
    )

    code, output = run(tmp_path, "alignment", "match", "one", "two", "--method", "words")

    assert code == 0
    assert output == (
        "No class or property of 'one' has the same words as one of 'two' with no rival: "
        "no alignment was kept.\n"
    )
    assert AlignmentStore(Workspace.load(tmp_path).alignments_dir).all() == []


def test_matching_wants_to_be_told_how(project: Path) -> None:
    without = run(project, "alignment", "match", "cmt", "conference")
    not_a_way = run(project, "alignment", "match", "cmt", "conference", "--method", "magic")

    assert without == (
        1,
        "Error: say how to match: --method words, --method judgments or --method grouped\n",
    )
    assert not_a_way == (1, "Error: --method must be words, judgments or grouped\n")
    # Nothing was kept either time.
    assert AlignmentStore(Workspace.load(project).alignments_dir).all() == []


# ----- the two tools ---------------------------------------------------------------------


def test_the_two_tools_have_their_commands_and_their_levels() -> None:
    by_name = {tool.name: tool for tool in default_registry().all()}
    find, match = by_name["find_candidates"], by_name["match_ontologies"]

    assert (find.group, find.effect, find.command) == ("alignments", "read", "alignment candidates")
    assert (match.group, match.effect, match.command) == (
        "alignments",
        "propose",
        "alignment match",
    )
    # Both are free in every mode: the one only reads, the other keeps
    # pairs that are all proposed, as save_alignment does.
    for tool in (find, match):
        assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has both; the matcher has the first.
    assert {"find_candidates", "match_ontologies"} <= set(AGENTS["assistant"].tools)
    assert "find_candidates" in AGENTS["matcher"].tools


def test_a_command_prints_what_its_tool_gives(project: Path) -> None:
    context = ToolContext(workspace=Workspace.load(project), read_by_a_person=True)
    registry = default_registry()

    every_thing = registry.run(
        context, "find_candidates", {"source": "cmt", "target": "conference"}
    )
    one_thing = registry.run(
        context, "find_candidates", {"source": "cmt", "target": "conference", "entity": "Author"}
    )

    assert every_thing.text + "\n" == candidates(project)
    assert one_thing.text + "\n" == candidates(project, "Author")


def test_a_model_is_told_the_tool_to_see_the_alignment_with(project: Path) -> None:
    context = ToolContext(workspace=Workspace.load(project), caller="assistant")
    registry = default_registry()

    kept = registry.run(
        context, "match_ontologies", {"source": "cmt", "target": "conference", "method": "words"}
    )
    refused = registry.run(
        context, "match_ontologies", {"source": "cmt", "target": "conference", "method": "magic"}
    )

    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    assert kept.text == (
        f"Kept alignment {alignment.id}: cmt -> conference, 5 pairs, each proposed. "
        f"See it with show_alignment and the id {alignment.id}"
    )
    # It is made under the name of whoever called the tool.
    assert alignment.created_by == "assistant"
    assert not refused.ok
    assert "method" in refused.text


# ----- in a chat -------------------------------------------------------------------------


def test_both_commands_can_be_typed_after_a_slash_in_a_chat(project: Path) -> None:
    shown: list[str] = []
    chat = ChatSession(
        Workspace.load(project),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=shown.append, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([]),
        run_command=run_command_in_chat,  # as the terminal's chat has it
    )

    chat.handle("/alignment candidates cmt conference")
    listing = "\n".join(shown)
    shown.clear()
    chat.handle("/alignment match cmt conference --method words")

    # The chat shows what each command prints at the terminal.
    assert listing + "\n" == THE_LISTING
    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    assert f"Kept alignment {alignment.id}: cmt -> conference, 5 pairs" in "\n".join(shown)


# ----- the debug log ---------------------------------------------------------------------


def test_the_detailed_debug_log_says_how_many_candidates_were_found(project: Path) -> None:
    command = ("alignment", "candidates", "cmt", "conference")
    line = "candidates for 'cmt' in 'conference': 13 things, 11 with candidates, 5 easy ("

    # A step that only reads, and is quick: a detail.
    assert line in log_of(project, "--debug-all", *command)
    assert "candidates for" not in log_of(project, "--debug", *command)


def test_the_debug_log_says_what_matching_by_words_kept(project: Path) -> None:
    log = log_of(project, "--debug", "alignment", "match", "cmt", "conference", "--method", "words")

    (alignment,) = AlignmentStore(Workspace.load(project).alignments_dir).all()
    # It changes something, so it is said at the less detailed level too.
    assert f"matched 'cmt' with 'conference' by words: 5 pair(s), kept as {alignment.id}" in log
