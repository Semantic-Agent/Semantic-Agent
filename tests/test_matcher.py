"""Tests for the ``matcher``: the agent that matches two ontologies.

It reads the two ontologies, asks for candidates by words, judges the pairs
itself, and keeps what it finds as one alignment. These tests go through
what it is and what it is told, a run with a scripted model, and what the
program checks before it accepts a result.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, Limits, missing_tools, run_agent
from semantic_agent.agents.context import instructions_for
from semantic_agent.agents.provider import Reply
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import AlignmentStore, NewPair, keep_alignment
from semantic_agent.cli import app
from semantic_agent.tools import default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

FINISH = "finish"
GIVE_UP = "give_up"

CMT = "http://example.org/cmt#"
CONFERENCE = "http://example.org/conference#"

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

# Two small ontologies. `Paper` is in both by name; `Reviewer` and `Referee`
# mean the same and share no word, which only a judgment finds.
CMT_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/cmt#> .

:Person a owl:Class .
:Reviewer a owl:Class ; rdfs:subClassOf :Person .
:Paper a owl:Class .
"""
)
CONFERENCE_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/conference#> .

:Person a owl:Class .
:Referee a owl:Class ; rdfs:subClassOf :Person .
:Paper a owl:Class .
"""
)

# The pairs a model keeps in these tests: one the words find, one they do not.
TWO_PAIRS = [
    {"source": "Paper", "target": "Paper", "reason": "The same name and the same place."},
    {"source": "Reviewer", "target": "Referee", "reason": "Both review papers for a conference."},
]
GOAL = "Match cmt with conference."


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project with the two ontologies, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.cmt]\nsource = "cmt.ttl"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n',
    )
    return Workspace.load(tmp_path)


def the_alignments(workspace: Workspace) -> list[str]:
    """The ids of the alignments the project holds."""

    return [alignment.id for alignment in AlignmentStore(workspace.alignments_dir).all()]


# ----- what the matcher is ---------------------------------------------------------------


def test_the_matcher_is_ready_and_every_tool_it_names_is_built() -> None:
    matcher = AGENTS["matcher"]

    assert missing_tools(matcher, default_registry()) == []
    assert matcher.tools == (
        # Looking, candidates, keeping, and a note.
        *("list_ontologies", "class_tree", "search_entities", "describe_entity"),
        *("get_block_about", "show_block", "query_memory"),
        "find_candidates",
        *("save_alignment", "show_alignment"),
        "write_block",
    )
    # It does not match by the rule alone, and it decides nothing.
    assert "match_ontologies" not in matcher.tools
    assert not {"accept_proposal", "verify_block"} & set(matcher.tools)


def test_agent_list_says_that_the_matcher_is_ready() -> None:
    result = runner.invoke(app, ["agent", "list"])

    line = next(line for line in result.output.splitlines() if line.startswith("matcher"))
    assert line.split()[1] == "ready"


def test_the_matcher_is_told_not_to_rely_on_the_candidates() -> None:
    told = instructions_for("matcher")

    assert "It is a help, not the answer." in told
    assert "different languages for the same thing" in told
    assert "So judge by meaning." in told
    # How to work on a large ontology: a part at a time.
    assert "(source_root, target_root)" in told
    # What it hands in.
    assert "`alignment` is the id of the alignment you kept" in told


# ----- a run -----------------------------------------------------------------------------


def test_the_matcher_keeps_its_pairs_and_names_its_alignment(workspace: Workspace) -> None:
    def finish_with_the_real_id() -> Reply:
        # Worked out when its turn comes, after the alignment has been kept.
        (kept,) = the_alignments(workspace)
        return calls((FINISH, {"summary": "Matched two classes.", "alignment": kept}))

    model = ScriptedProvider(
        [
            calls(("find_candidates", {"source": "cmt", "target": "conference"})),
            calls(
                ("describe_entity", {"ontology": "cmt", "entity": "Reviewer", "size": "line"}),
                (
                    "describe_entity",
                    {"ontology": "conference", "entity": "Referee", "size": "line"},
                ),
            ),
            calls(
                ("save_alignment", {"source": "cmt", "target": "conference", "pairs": TWO_PAIRS})
            ),
            finish_with_the_real_id,
        ]
    )

    run = run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace)

    assert run.outcome == "finished"
    # The candidates by words: Paper is easy, Reviewer has none.
    listing = model.sent[1].answers[0].text
    assert "class Paper: 1.00 Paper (easy)" in listing
    assert "class Reviewer: no candidate" in listing
    # The alignment holds the pair the words found and the one they did not.
    (alignment,) = AlignmentStore(workspace.alignments_dir).all()
    assert alignment.created_by == run.caller
    assert [(pair.source, pair.target) for pair in alignment.pairs] == [
        (CMT + "Paper", CONFERENCE + "Paper"),
        (CMT + "Reviewer", CONFERENCE + "Referee"),
    ]
    # An agent proposes; a person decides.
    assert {pair.status for pair in alignment.pairs} == {"proposed"}
    assert {pair.found_by for pair in alignment.pairs} == {"by an agent"}
    assert alignment.pairs[1].reason == "Both review papers for a conference."


def test_an_alignment_that_is_not_there_is_not_accepted(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls((FINISH, {"summary": "Matched.", "alignment": "a-0000000000"}))]
    )

    run = run_agent(
        AGENTS["matcher"], GOAL, model, default_registry(), workspace, limits=Limits(max_steps=1)
    )

    answer = run.steps[0].calls[0].answer
    assert "there is no alignment 'a-0000000000'; keep your pairs with save_alignment" in answer
    assert run.outcome == "step limit"


def test_the_matcher_cannot_claim_an_alignment_it_did_not_make(workspace: Workspace) -> None:
    # An alignment made by someone else, before the run.
    earlier = keep_alignment(
        workspace,
        "cmt",
        "conference",
        [NewPair(source=CMT + "Paper", target=CONFERENCE + "Paper")],
        method="by hand",
        created_by="ann",
    )
    model = ScriptedProvider([calls((FINISH, {"summary": "Matched.", "alignment": earlier.id}))])

    run = run_agent(
        AGENTS["matcher"], GOAL, model, default_registry(), workspace, limits=Limits(max_steps=1)
    )

    assert f"alignment {earlier.id} was not made in this run" in run.steps[0].calls[0].answer
    assert run.outcome == "step limit"


def test_a_result_without_a_summary_is_sent_back(workspace: Workspace) -> None:
    model = ScriptedProvider([calls((FINISH, {"summary": "  ", "alignment": "a-0000000000"}))])

    run = run_agent(
        AGENTS["matcher"], GOAL, model, default_registry(), workspace, limits=Limits(max_steps=1)
    )

    assert "the summary is empty" in run.steps[0].calls[0].answer


def test_the_matcher_gives_up_where_it_finds_no_pair(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls((GIVE_UP, {"reason": "The two ontologies have nothing in common."}))]
    )

    run = run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace)

    assert run.outcome == "gave up"
    assert run.problem == "The two ontologies have nothing in common."
    assert the_alignments(workspace) == []


def test_the_matcher_has_no_tool_that_matches_by_the_rule_alone(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(
                ("match_ontologies", {"source": "cmt", "target": "conference", "method": "words"})
            ),
            calls((GIVE_UP, {"reason": "No such tool."})),
        ]
    )

    run = run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace)

    # The tool exists, but not for this agent: nothing was kept.
    assert not run.steps[0].calls[0].ok
    assert "match_ontologies" in run.steps[0].calls[0].answer
    assert the_alignments(workspace) == []
