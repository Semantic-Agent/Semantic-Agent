"""Tests for the subclass statements an ontology may lack.

``subsumption candidates NAME`` lists the pairs of classes in which the first
may be a subclass of the second, by their words. ``subsumption propose NAME``
puts each to a model and makes a proposal for every subclass statement the
model is sure of. A scripted model stands in for a real one.
"""

from pathlib import Path
from typing import Any

import pytest
from rdflib import RDFS, SKOS, Graph, URIRef
from typer.testing import CliRunner

from conftest import progress_in, without_progress
from semantic_agent.agents import AGENTS
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.cli import app
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.ontology.hierarchy import Hierarchy
from semantic_agent.ontology.missing_subsumptions import (
    Statement,
    as_triple,
    statements_from,
)
from semantic_agent.ontology.subsumption import Subsumed
from semantic_agent.proposals import Proposal, ProposalError, ProposalStore, propose_add
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/periods#"

# One small ontology. Five pairs are candidates by their words, in this order:
#
#     Chalcolithic_period   Chalcolithic
#     Early_Bronze_age      Bronze_age
#     Early_Bronze_age_I    Bronze_age
#     Early_Bronze_age_I    Early_Bronze_age
#     Stone_age_site        Stone_age
#
# Three pairs have such words and are no candidates, since the ontology
# settles them: Late_Iron_age is a subclass of Iron_age, Chalcolithic_period
# of Period, and Iron_age_hoard is declared disjoint with Iron_age.
PERIODS_TTL = """\
@prefix : <http://example.org/periods#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Period a owl:Class .
:Bronze_age a owl:Class ; rdfs:subClassOf :Period .
:Early_Bronze_age a owl:Class ; rdfs:subClassOf :Period .
:Early_Bronze_age_I a owl:Class ; rdfs:subClassOf :Period .
:Iron_age a owl:Class ; rdfs:subClassOf :Period .
:Late_Iron_age a owl:Class ; rdfs:subClassOf :Iron_age .
:Iron_age_hoard a owl:Class ; owl:disjointWith :Iron_age .
:Stone_age a owl:Class ; rdfs:subClassOf :Period .
:Stone_age_site a owl:Class .
:Chalcolithic a owl:Class ; rdfs:subClassOf :Period .
:Chalcolithic_period a owl:Class ; rdfs:subClassOf :Period .
:follows a owl:ObjectProperty .
"""

# A thesaurus in SKOS, whose hierarchy is written with skos:broader. One pair
# is a candidate: "Early Bronze age" and "Bronze age", by their labels.
THESAURUS_TTL = """\
@prefix : <http://example.org/thesaurus/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

:scheme a skos:ConceptScheme .
:_01 a skos:Concept ; skos:prefLabel "Periods"@en .
:_02 a skos:Concept ; skos:prefLabel "Bronze age"@en ; skos:broader :_01 .
:_03 a skos:Concept ; skos:prefLabel "Early Bronze age"@en ; skos:broader :_01 .
"""

MANIFEST = """\
[ontologies.periods]
source = "periods.ttl"

[ontologies.thesaurus]
source = "thesaurus.ttl"
"""

FIRST_LINE = "Judging with model 'claude' (claude-opus-5-5, at Anthropic): "
LAST_LINE = (
    "Nothing has been changed yet. See them with 'semantic-agent proposal list'; accept or "
    "reject each with 'semantic-agent proposal accept ID' or 'semantic-agent proposal reject ID'."
)


def answer(relation: str, reason: str = "By what the two are.", *, sure: bool = True) -> object:
    """One reply of the scripted model: a call of the tool ``answer``."""

    return calls(
        (
            ANSWER,
            {
                "relation": relation,
                "sure": sure,
                "confidence": 0.9 if sure else 0.4,
                "reason": reason,
            },
        )
    )


# What the model answers about the five candidates in most tests, in their
# order: one equivalent, three subclass, one neither. Of the three
# statements one follows from the other two.
THE_FIVE = [
    answer("equivalent", "The Chalcolithic is a period by itself."),
    answer("subclass", "An early Bronze age is a Bronze age."),
    answer("subclass", "Early Bronze age I is within the Bronze age."),
    answer("subclass", "Early Bronze age I is the first part of the early Bronze age."),
    answer("neither", "A site is no age."),
]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the two ontologies, ``periods`` and ``thesaurus``."""

    (tmp_path / "periods.ttl").write_text(PERIODS_TTL, encoding="utf-8")
    (tmp_path / "thesaurus.ttl").write_text(THESAURUS_TTL, encoding="utf-8")
    write_manifest(tmp_path, MANIFEST)
    return tmp_path


def the_model_is(monkeypatch: pytest.MonkeyPatch, replies: list[object]) -> ScriptedProvider:
    """Let the tool reach a scripted model in place of a real one, and return it."""

    model = ScriptedProvider(list(replies))  # type: ignore[arg-type]

    def make(config: object, *, report: object) -> ScriptedProvider:
        return model

    monkeypatch.setattr("semantic_agent.agents.providers.provider_for", make)
    return model


def run(project: Path, *words: str) -> tuple[int, list[str]]:
    """Run ``semantic-agent WORDS`` in the project; return the status and the lines.

    The lines of progress are left out (``run_with_progress`` gives them).
    """

    status, lines = run_with_progress(project, *words)
    return status, without_progress(lines)


def run_with_progress(project: Path, *words: str) -> tuple[int, list[str]]:
    """Do what ``run`` does, and return every line that was printed."""

    result = runner.invoke(app, [*words, "--project", str(project)])
    return result.exit_code, result.output.splitlines()


def the_proposals(project: Path) -> list[Proposal]:
    """The proposals the project keeps, the oldest first."""

    return ProposalStore(Workspace.load(project).proposals_dir).all()


def the_judgments(project: Path) -> list[str]:
    """The ids of the judgments the project keeps, the oldest first."""

    return [one.id for one in JudgmentStore(Workspace.load(project).judgments_dir).all()]


# ----- the candidates --------------------------------------------------------------------


def test_the_candidates_are_the_pairs_whose_words_say_so_and_the_ontology_does_not_settle(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])

    status, lines = run(project, "subsumption", "candidates", "periods")

    # One line for each first class. Late_Iron_age, Chalcolithic_period below
    # Period, and Iron_age_hoard have such words too, and the ontology
    # settles them: a subclass twice, and declared disjoint.
    assert status == 0
    assert lines == [
        "periods: 5 pairs in which the first class may be a subclass of the second, by their words",
        "class Chalcolithic_period: Chalcolithic",
        "class Early_Bronze_age: Bronze_age",
        "class Early_Bronze_age_I: Bronze_age, Early_Bronze_age",
        "class Stone_age_site: Stone_age",
    ]
    # No model is asked, and nothing is kept.
    assert model.sent == []
    assert the_judgments(project) == []


def test_the_candidates_of_a_thesaurus_are_found_by_its_labels(project: Path) -> None:
    status, lines = run(project, "subsumption", "candidates", "thesaurus")

    assert status == 0
    assert lines == [
        "thesaurus: 1 pair in which the first class may be a subclass of the second, "
        "by their words",
        'class _03 "Early Bronze age": _02 "Bronze age"',
    ]


def test_a_pair_belongs_to_a_part_where_both_its_classes_do(project: Path) -> None:
    # Below Early_Bronze_age there is nothing yet, so the part is that one class.
    _, of_one_class = run(
        project, "subsumption", "candidates", "periods", "--root", "Early_Bronze_age"
    )
    # A block of two lines of the file, which is about Bronze_age and
    # Early_Bronze_age: one of the five pairs lies within it.
    status, taken = run(project, "block", "get", "periods", "--lines", "6-7")
    assert status == 0, taken
    # The first line names the block: "Block b-8c8c3f041f@c42cb272  (new)".
    block = taken[0].split()[1].partition("@")[0]
    _, of_a_block = run(project, "subsumption", "candidates", "periods", "--block", block)

    # A root without subclasses is a part of one class: a second line says so.
    assert of_one_class == [
        "periods (Early_Bronze_age and its descendants): no pair of classes in which the "
        "first may be a subclass of the second, by their words",
        "Early_Bronze_age has no subclasses: the part is that one class. Name a class that "
        "has subclasses, or a block.",
    ]
    assert of_a_block == [
        f"periods (block {block}): 1 pair in which the first class may be a subclass of "
        "the second, by their words",
        "class Early_Bronze_age: Bronze_age",
    ]


def test_a_part_is_named_by_a_root_or_by_a_block_and_the_root_is_a_class(project: Path) -> None:
    both = run(project, "subsumption", "candidates", "periods", "--root", "Period", "--block", "b")
    no_class = run(project, "subsumption", "candidates", "periods", "--root", "follows")

    assert both == (
        1,
        ["Error: name a part of the ontology by a root or by a block, not by both"],
    )
    assert no_class[0] == 1
    assert "'follows' is not a class of 'periods'" in no_class[1][0]


def test_a_pair_is_listed_once_also_if_each_has_a_name_that_holds_the_others(
    tmp_path: Path,
) -> None:
    # "Bronze age" is all of "Late Bronze age", and "Bronze" is all of
    # "Bronze period": each class has a label whose words the other holds.
    (tmp_path / "labels.ttl").write_text(
        """\
@prefix : <http://example.org/labels#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:A a owl:Class ; rdfs:label "Late Bronze age" , "Bronze" .
:B a owl:Class ; rdfs:label "Bronze age" , "Bronze period" .
""",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.labels]\nsource = "labels.ttl"\n')

    _, lines = run(tmp_path, "subsumption", "candidates", "labels")

    assert lines[0].startswith("labels: 1 pair in which")
    assert len(lines) == 2


# ----- judging the candidates and proposing ----------------------------------------------


def test_each_statement_the_model_is_sure_of_becomes_a_proposal_of_its_own(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THE_FIVE)

    status, lines = run_with_progress(project, "subsumption", "propose", "periods")

    judgments = the_judgments(project)
    first, second = the_proposals(project)
    assert status == 0
    assert len(model.sent) == 5
    # After the five answers, each proposal is shown as it is made, with its
    # place among those to make ...
    assert lines[6:8] == [
        f"  1 of 2  {first.id}  class Early_Bronze_age: subclass of Bronze_age  ({judgments[1]})",
        f"  2 of 2  {second.id}  class Early_Bronze_age_I: subclass of Early_Bronze_age  "
        f"({judgments[3]})",
    ]
    # ... and the result counts them, and does not list them a second time.
    assert lines[8:] == [
        "periods: 5 pairs judged, 0 answers were kept already; 3 subclass statements, 1 of "
        "them left out as following from others; 1 equivalent and 0 not sure, not proposed; "
        "1 neither",
        "2 proposals were made, each of one statement.",
        "Not proposed:",
        "  class Chalcolithic_period: equivalent to Chalcolithic  sure  "
        f'"The Chalcolithic is a period by itself."  ({judgments[0]})',
        LAST_LINE,
    ]
    # Each proposal adds its one statement, and waits.
    assert [(one.kind, one.status, one.ontology) for one in (first, second)] == [
        ("add", "proposed", "periods")
    ] * 2
    assert ":Early_Bronze_age rdfs:subClassOf :Bronze_age ." in first.additions
    assert ":Early_Bronze_age_I rdfs:subClassOf :Early_Bronze_age ." in second.additions
    assert ":Bronze_age ." not in second.additions


def test_each_answer_is_shown_as_it_comes_with_its_place(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Five answers for the pairs of periods, and one for the pair of the thesaurus.
    replies = [*THE_FIVE[:4], answer("subclass", "It may be.", sure=False), answer("subclass")]
    the_model_is(monkeypatch, replies)

    _status, lines = run_with_progress(project, "subsumption", "propose", "periods")
    _status, again = run_with_progress(project, "subsumption", "propose", "periods")
    _status, one_pair = run_with_progress(project, "subsumption", "propose", "thesaurus")

    # A line for each pair when its answer is back, in full, between the
    # line that says where the data goes and the result.
    judgments = the_judgments(project)
    assert lines[:6] == [
        FIRST_LINE + "at most 50 new judgments.",
        "  1 of 5  class Chalcolithic_period: equivalent to Chalcolithic  sure  "
        f'"The Chalcolithic is a period by itself."  ({judgments[0]})',
        "  2 of 5  class Early_Bronze_age: subclass of Bronze_age  sure  "
        f'"An early Bronze age is a Bronze age."  ({judgments[1]})',
        "  3 of 5  class Early_Bronze_age_I: subclass of Bronze_age  sure  "
        f'"Early Bronze age I is within the Bronze age."  ({judgments[2]})',
        "  4 of 5  class Early_Bronze_age_I: subclass of Early_Bronze_age  sure  "
        f'"Early Bronze age I is the first part of the early Bronze age."  ({judgments[3]})',
        f'  5 of 5  class Stone_age_site: subclass of Stone_age  not sure  "It may be."'
        f"  ({judgments[4]})",
    ]
    assert progress_in(lines)[:5] == lines[1:6]
    # An answer that was kept, for which nothing is sent, says so.
    assert progress_in(again)[0] == lines[1] + "  (kept already)"
    # With one pair to judge there is nothing to wait through.
    assert progress_in(one_pair) == []
    assert one_pair[2] == "1 proposal was made, of one statement:"


def test_the_ontology_is_read_once_for_all_the_proposals_of_a_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)
    read = Workspace.load_graph
    times: list[str] = []

    def counted(workspace: Workspace, name: str) -> Any:
        times.append(name)
        return read(workspace, name)

    monkeypatch.setattr(Workspace, "load_graph", counted)

    status, _lines = run(project, "subsumption", "propose", "periods")

    # Two proposals were made, each tried on a copy of the ontology: its
    # statements were read from the files once, and not again for each.
    assert status == 0
    assert len(the_proposals(project)) == 2
    assert times == ["periods"]


def test_the_note_of_a_proposal_names_the_command_and_the_judgment_it_rests_on(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)
    run(project, "subsumption", "propose", "periods")
    first, _second = the_proposals(project)
    judgments = the_judgments(project)

    assert first.note == (
        f"Made by 'subsumption propose periods'. Judged by the model 'claude' ({judgments[1]}): "
        '"An early Bronze age is a Bronze age." The pair was found by its words.'
    )
    # At the terminal a proposal is made by "command line", as one of 'propose add' is.
    assert first.created_by == "command line"


def test_the_note_names_the_part_the_command_was_run_for(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Below Period: every pair but that of Stone_age_site, which is no period.
    the_model_is(monkeypatch, THE_FIVE[:4])

    status, lines = run(project, "subsumption", "propose", "periods", "--root", "Period")

    first, _second = the_proposals(project)
    assert status == 0
    assert lines[1].startswith("periods (Period and its descendants): 4 pairs judged, ")
    assert first.note.startswith("Made by 'subsumption propose periods --root Period'. Judged")


def test_an_answer_of_superclass_is_a_statement_in_the_other_direction(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [answer("neither")] * 4 + [answer("superclass", "Every Stone age is such a site.")]
    the_model_is(monkeypatch, replies)

    _, lines = run(project, "subsumption", "propose", "periods")

    (proposal,) = the_proposals(project)
    judgment = the_judgments(project)[4]
    assert lines[2:4] == [
        "1 proposal was made, of one statement:",
        f"  {proposal.id}  class Stone_age: subclass of Stone_age_site  ({judgment})",
    ]
    assert ":Stone_age rdfs:subClassOf :Stone_age_site ." in proposal.additions


def test_what_the_model_is_not_sure_of_is_named_and_not_proposed(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [answer("neither")] * 4 + [answer("subclass", "It may be.", sure=False)]
    the_model_is(monkeypatch, replies)

    status, lines = run(project, "subsumption", "propose", "periods")

    assert status == 0
    assert lines[1].endswith(
        "0 subclass statements, 0 of them left out as following from others; 0 equivalent "
        "and 1 not sure, not proposed; 4 neither"
    )
    assert lines[2:] == [
        "No proposal was made.",
        "Not proposed:",
        f'  class Stone_age_site: subclass of Stone_age  not sure  "It may be."  '
        f"({the_judgments(project)[4]})",
    ]
    assert the_proposals(project) == []


def test_between_two_concepts_of_a_thesaurus_the_statement_is_skos_broader(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [answer("subclass", "An early Bronze age is a Bronze age.")])

    status, lines = run(project, "subsumption", "propose", "thesaurus")

    (proposal,) = the_proposals(project)
    assert status == 0
    assert lines[3].startswith(
        f'  {proposal.id}  class _03 "Early Bronze age": subclass of _02 "Bronze age"  (j-'
    )
    assert ":_03 skos:broader :_02 ." in proposal.additions
    assert "subClassOf" not in proposal.additions
    # Accepted, the tool reads it as a subclass statement: the pair is settled.
    assert run(project, "proposal", "accept", proposal.id)[0] == 0
    assert run(project, "subsumption", "candidates", "thesaurus")[1] == [
        "thesaurus: no pair of classes in which the first may be a subclass of the second, "
        "by their words"
    ]


def test_skos_broader_is_written_only_where_both_are_concepts_and_no_classes() -> None:
    thing = "http://example.org/things#"
    graph = Graph().parse(
        data=f"""\
@prefix : <{thing}> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

:concept a skos:Concept .
:other_concept a skos:Concept .
:class a owl:Class .
:both a skos:Concept , owl:Class .
""",
        format="turtle",
    )

    def written(below: str, above: str) -> URIRef:
        answer = Subsumed(first=thing + below, second=thing + above, relation="subclass")
        statement = Statement(subclass=thing + below, superclass=thing + above, answer=answer)
        return as_triple(graph, statement)[1]

    assert written("concept", "other_concept") == SKOS.broader
    assert written("concept", "class") == RDFS.subClassOf
    assert written("class", "concept") == RDFS.subClassOf
    assert written("concept", "both") == RDFS.subClassOf


# ----- a statement that follows from the others ------------------------------------------


def a_sure(first: str, second: str, relation: str = "subclass") -> Subsumed:
    return Subsumed(first=first, second=second, relation=relation)  # type: ignore[arg-type]


def test_a_statement_follows_also_through_what_the_ontology_states() -> None:
    # The ontology says B is a subclass of C. Judged: A below B, and A below C.
    hierarchy = Hierarchy(parents={"B": ("C",)}, children={"C": ("B",)})

    found = statements_from([a_sure("A", "C"), a_sure("A", "B")], hierarchy)

    assert [(one.subclass, one.superclass) for one in found.statements] == [("A", "B")]
    assert [(one.subclass, one.superclass) for one in found.following] == [("A", "C")]


def test_of_a_ring_of_statements_not_every_one_is_left_out() -> None:
    # A model that contradicts itself: A below B and B below A, and both below C.
    hierarchy = Hierarchy(parents={}, children={})
    answers = [a_sure("A", "B"), a_sure("B", "A"), a_sure("A", "C"), a_sure("B", "C")]

    found = statements_from(answers, hierarchy)

    # A below C follows through B; then B below C carries it, and stays.
    kept = [(one.subclass, one.superclass) for one in found.statements]
    assert kept == [("A", "B"), ("B", "A"), ("B", "C")]
    assert [(one.subclass, one.superclass) for one in found.following] == [("A", "C")]


def test_two_answers_that_give_the_same_statement_give_it_once() -> None:
    hierarchy = Hierarchy(parents={}, children={})

    found = statements_from([a_sure("A", "B"), a_sure("B", "A", "superclass")], hierarchy)

    assert [(one.subclass, one.superclass) for one in found.statements] == [("A", "B")]


# ----- the limit, and asking again -------------------------------------------------------


def test_a_call_that_reaches_the_limit_proposes_nothing_and_the_next_goes_on(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THE_FIVE)

    first = run(project, "subsumption", "propose", "periods", "--max-judgments", "2")
    proposals_after_the_first = the_proposals(project)
    second = run(project, "subsumption", "propose", "periods", "--max-judgments", "3")

    assert first == (
        0,
        [
            FIRST_LINE + "at most 2 new judgments.",
            "periods: 2 pairs judged, 0 answers were kept already; 3 are left: the limit of "
            "2 new judgments in one call was reached.",
            "Nothing is proposed yet. Run it again to go on: what is judged is kept.",
        ],
    )
    assert proposals_after_the_first == []
    # The second call asks about the three that were left, and proposes.
    assert len(model.sent) == 5
    assert second[1][1].startswith("periods: 5 pairs judged, 2 answers were kept already; 3 sub")
    assert len(the_proposals(project)) == 2


def test_the_limit_of_the_settings_holds_where_none_is_named(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)
    write_manifest(project, MANIFEST + "\n[agents]\nmax_judgments = 1\n")

    _, lines = run(project, "subsumption", "propose", "periods")

    assert lines[0] == FIRST_LINE + "at most 1 new judgments."
    assert "1 pair judged, 0 answers were kept already; 4 are left" in lines[1]


def test_asked_anew_every_pair_has_to_fit_into_the_one_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THE_FIVE + THE_FIVE)
    run(project, "subsumption", "propose", "periods")

    refused = run(project, "subsumption", "propose", "periods", "--anew", "--max-judgments", "4")
    sent_before = len(model.sent)
    anew = run(project, "subsumption", "propose", "periods", "--anew")

    assert refused == (
        1,
        [
            "Error: asked anew, every pair is asked again in one call: 5 pairs are "
            "candidates, and one call makes at most 4 new judgments. Name a part of the "
            "ontology with --root or --block, or raise the limit with --max-judgments 5"
        ],
    )
    assert sent_before == 5  # the refusal sent nothing
    assert anew[0] == 0
    assert len(model.sent) == 10


def test_with_no_candidate_no_model_is_looked_for(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])

    result = run(project, "subsumption", "propose", "periods", "--root", "Iron_age")
    of_one_class = run(project, "subsumption", "propose", "periods", "--root", "Stone_age")

    assert result == (
        0,
        [
            "periods (Iron_age and its descendants): no pair of classes in which the first "
            "may be a subclass of the second, by their words. Nothing was judged, and "
            "nothing was proposed."
        ],
    )
    # A root without subclasses is a part of one class: a second line says so.
    assert of_one_class == (
        0,
        [
            "periods (Stone_age and its descendants): no pair of classes in which the first "
            "may be a subclass of the second, by their words. Nothing was judged, and "
            "nothing was proposed.",
            "Stone_age has no subclasses: the part is that one class. Name a class that has "
            "subclasses, or a block.",
        ],
    )
    assert model.sent == []


# ----- a second run ----------------------------------------------------------------------


def test_a_statement_that_waits_or_was_rejected_is_not_proposed_again(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THE_FIVE)
    run(project, "subsumption", "propose", "periods")
    waiting, rejected = the_proposals(project)
    assert run(project, "proposal", "reject", rejected.id)[0] == 0

    status, lines = run(project, "subsumption", "propose", "periods")

    assert status == 0
    # Every answer is kept: nothing is sent, and no proposal is made.
    assert len(model.sent) == 5
    assert len(the_proposals(project)) == 2
    assert lines[1].startswith("periods: 5 pairs judged, 5 answers were kept already; ")
    assert lines[2:6] == [
        "No proposal was made.",
        "Not proposed:",
        f"  class Early_Bronze_age: subclass of Bronze_age  waits already, as the proposal "
        f"{waiting.id}",
        "  class Early_Bronze_age_I: subclass of Early_Bronze_age  rejected before, as the "
        f"proposal {rejected.id}",
    ]


def test_a_statement_that_was_accepted_is_no_candidate_any_more(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)
    run(project, "subsumption", "propose", "periods")
    first, _second = the_proposals(project)
    assert run(project, "proposal", "accept", first.id)[0] == 0

    _, lines = run(project, "subsumption", "candidates", "periods")

    # Early_Bronze_age is below Bronze_age now. And Early_Bronze_age_I,
    # which is not yet below either, is still held against both.
    assert "class Early_Bronze_age: Bronze_age" not in lines
    assert "class Early_Bronze_age_I: Bronze_age, Early_Bronze_age" in lines


def test_a_statement_that_cannot_be_proposed_does_not_hold_up_the_others(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)

    def fails_for_one(workspace: Workspace, name: str, turtle: str, **more: Any) -> Proposal:
        if "Early_Bronze_age_I" in turtle:
            msg = "the statements cannot be stored"
            raise ProposalError(msg)
        return propose_add(workspace, name, turtle, **more)

    monkeypatch.setattr("semantic_agent.tools.subsumption_tools.propose_add", fails_for_one)

    status, lines = run(project, "subsumption", "propose", "periods")

    (made,) = the_proposals(project)
    assert made.additions.count("subClassOf") == 1
    assert status == 0
    assert lines[2:5] == [
        "1 proposal was made, of one statement.",
        "Not proposed:",
        "  class Early_Bronze_age_I: subclass of Early_Bronze_age  could not be proposed: "
        "the statements cannot be stored",
    ]


# ----- the tools -------------------------------------------------------------------------


def call_as_the_assistant(project: Path, tool: str, **arguments: object) -> ToolResult:
    """Call a tool as a model does, in a run of the assistant."""

    context = ToolContext(workspace=Workspace.load(project), caller="assistant")
    return default_registry().run(context, tool, {"ontology": "periods", **arguments})


def test_an_agent_proposes_under_its_own_name_and_is_told_what_is_a_persons(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)

    result = call_as_the_assistant(project, "propose_subsumptions")

    first, second = the_proposals(project)
    (judgment, *_others) = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert result.ok
    # A model is shown nothing while the tool works: its result lists every proposal.
    lines = result.text.splitlines()
    assert lines[1] == "2 proposals were made, each of one statement:"
    assert [line.split()[0] for line in lines[2:4]] == [first.id, second.id]
    assert lines[-1] == "Nothing has been changed. A person has to accept each proposal first."
    assert first.created_by == "assistant"
    assert judgment.asked_by == "assistant"


def test_an_agent_is_told_to_call_again_where_the_limit_was_reached(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)
    write_manifest(project, MANIFEST + "\n[agents]\nmax_judgments = 2\n")

    result = call_as_the_assistant(project, "propose_subsumptions")

    assert result.ok
    assert result.text.splitlines()[-1] == (
        "Nothing is proposed yet. Call it again to go on: what is judged is kept."
    )


def test_an_agent_cannot_choose_the_model_the_effort_the_limit_or_to_ask_anew(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])
    tool = default_registry().find("propose_subsumptions")
    assert tool is not None

    # A model is shown three arguments, and a person seven.
    assert list(tool.schema()["properties"]) == ["ontology", "root", "block"]
    assert tool.only_for_a_person() == ("model", "effort", "max_judgments", "anew")
    for name, value in (
        ("model", "claude"),
        ("effort", "max"),
        ("max_judgments", 500),
        ("anew", True),
    ):
        result = call_as_the_assistant(project, "propose_subsumptions", **{name: value})
        assert not result.ok
        assert f"'{name}' of 'propose_subsumptions' is an argument for a person only" in result.text
    assert model.sent == []


def test_the_two_tools_have_their_commands_and_their_places() -> None:
    registry = default_registry()
    find = registry.find("find_subsumption_candidates")
    propose = registry.find("propose_subsumptions")
    judge = registry.find("judge_subsumption")

    assert find is not None
    assert propose is not None
    assert judge is not None
    assert (find.group, find.effect, find.command) == ("ontology", "read", "subsumption candidates")
    assert (propose.group, propose.effect, propose.command) == (
        "ontology",
        "propose",
        "subsumption propose",
    )
    assert judge.command == "subsumption judge"
    # Both are free in every mode: one only reads, and each proposal of
    # the other waits for a person's yes.
    for tool in (find, propose):
        assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has both. Another chat program is offered the one that
    # asks no model, and not the one that asks one.
    assert {"find_subsumption_candidates", "propose_subsumptions"} <= set(AGENTS["assistant"].tools)
    assert "find_subsumption_candidates" not in NOT_OFFERED
    assert "propose_subsumptions" in NOT_OFFERED
    # The matcher is as it was.
    assert "propose_subsumptions" not in AGENTS["matcher"].tools


def test_an_agent_lists_the_candidates_of_a_part(project: Path) -> None:
    result = call_as_the_assistant(project, "find_subsumption_candidates", root="Period")

    assert result.ok
    assert result.text.splitlines()[0] == (
        "periods (Period and its descendants): 4 pairs in which the first class may be a "
        "subclass of the second, by their words"
    )


# ----- in a chat, and the debug log ------------------------------------------------------


def test_the_commands_can_be_typed_after_a_slash_in_a_chat(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    the_model_is(monkeypatch, THE_FIVE)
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

    chat.handle("/subsumption candidates periods")
    chat.handle("/subsumption propose periods")

    text = "\n".join(shown)
    assert "class Early_Bronze_age_I: Bronze_age, Early_Bronze_age" in text
    assert "  2 of 2  " in text
    assert "2 proposals were made, each of one statement." in text
    assert len(the_proposals(project)) == 2


def log_of(project: Path, *words: str) -> str:
    """Run ``subsumption WORDS`` with ``--debug``, and return the log it wrote."""

    runner.invoke(app, ["--debug", "subsumption", *words, "--project", str(project)])
    logs = sorted(
        (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
        key=lambda file: file.stat().st_mtime_ns,
    )
    return logs[-1].read_text(encoding="utf-8")


def test_the_debug_log_says_what_a_run_came_to_and_what_held_it_back(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THE_FIVE)
    at_the_limit = log_of(project, "propose", "periods", "--max-judgments", "2")
    finished = log_of(project, "propose", "periods")
    first, second = the_proposals(project)
    again = log_of(project, "propose", "periods")
    none = log_of(project, "propose", "periods", "--root", "Iron_age")

    # A run that stopped at the limit says so, with the rule.
    assert (
        "subsumption proposals for 'periods': nothing was proposed: 3 of 5 candidate pair(s) "
        "are not judged yet, since the limit of 2 new judgments in one call was reached"
    ) in at_the_limit
    # A finished run: one line with its counts and the ids of its proposals.
    sums = [line for line in finished.splitlines() if "subsumption proposals for" in line]
    assert len(sums) == 1
    assert sums[0].endswith(
        "subsumption proposals for 'periods', asked by User with the model 'claude': "
        "5 candidate pair(s), 3 new judgment(s), 2 kept already; 2 proposal(s) made "
        f"({first.id}, {second.id}); not proposed: 1 following from others, 0 waiting in a "
        "proposal already, 0 rejected before, 0 that could not be made, 1 equivalent, "
        "0 not sure; 1 neither"
    )
    # What the model said is not in the log.
    assert "An early Bronze age is a Bronze age." not in finished
    # A statement that is held back is named with the rule that holds it.
    assert (
        f"not proposed again: the proposal {first.id}, which still waits, holds the "
        "statement already"
    ) in again
    assert "subsumption proposals for 'periods': no candidate pair; nothing was proposed" in none


def test_the_detailed_log_says_how_many_candidates_were_found(project: Path) -> None:
    runner.invoke(
        app, ["--debug-all", "subsumption", "candidates", "periods", "--project", str(project)]
    )
    (log,) = (project / ".semantic-space" / "cache" / "logs").glob("*.log")

    assert (
        "subsumption candidates in 'periods': 5 pair(s) by their words, among all its classes"
    ) in log.read_text(encoding="utf-8")
