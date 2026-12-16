"""Tests for the ``matcher``: the agent that matches two ontologies.

It reads the two ontologies, asks for candidates by words, judges the pairs
itself, and keeps what it finds as one alignment. These tests go through
what it is and what it is told, a run with a scripted model, and what the
program checks before it accepts a result. The last part is the second
opinion: the matcher may ask a judge about a pair it cannot decide, a
limited number of times, and the program says afterwards how much it did.
"""

import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, Limits, missing_tools, run_agent
from semantic_agent.agents.catalog import switches_in_words, tools_given_to
from semantic_agent.agents.context import instructions_for
from semantic_agent.agents.describe import outcome_as_lines
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.provider import Reply
from semantic_agent.agents.record import Run, RunStore, run_as_text
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import AlignmentStore, NewPair, alignment_as_text, keep_alignment
from semantic_agent.cli import app
from semantic_agent.switches import switches_of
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
        # Looking, candidates, a second opinion, keeping, and a note.
        *("list_ontologies", "class_tree", "search_entities", "describe_entity"),
        *("get_block_about", "show_block", "query_memory"),
        "find_candidates",
        "judge_pairs",
        *("save_alignment", "show_alignment"),
        "write_block",
    )
    # It has no tool that judges every thing of an ontology for it.
    assert "judge_candidates" not in matcher.tools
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
    assert "Neither way finds a partner with a quite different name" in told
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


# ----- a second opinion ------------------------------------------------------------------

# The eleven tools the matcher had when the first benchmark ran, on 13
# December 2026, as a file of switches: everything built later is off.
AS_THE_SNAPSHOT = (
    'others = "off"\n\n[tools]\n'
    + "".join(
        f'{name} = "on"\n'
        for name in (
            *("list_ontologies", "class_tree", "search_entities", "describe_entity"),
            *("get_block_about", "show_block", "query_memory", "find_candidates"),
            *("save_alignment", "show_alignment", "write_block"),
        )
    )
    + '\n[agents]\nmatcher = "on"\n'
)

# What the matcher asks about the pair that the words do not find.
ASK = (
    "judge_pairs",
    {
        "source": "cmt",
        "target": "conference",
        "questions": [
            {
                "entity": "Reviewer",
                "candidates": ["Referee"],
                "doubt": "No word in common, but the same superclass.",
            }
        ],
    },
)
KEEP = ("save_alignment", {"source": "cmt", "target": "conference", "pairs": TWO_PAIRS})


def the_judge_answers(monkeypatch: pytest.MonkeyPatch, *candidates: int) -> ScriptedProvider:
    """Let the judge be a scripted model that answers with these candidates, 0 for none."""

    judge = ScriptedProvider(
        [
            calls(
                (
                    ANSWER,
                    {"candidate": number, "sure": True, "confidence": 0.9, "reason": "Read both."},
                )
            )
            for number in candidates
        ]
    )
    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for", lambda _config, *, report: judge
    )
    return judge


def a_run_that_asks_and_keeps(workspace: Workspace) -> tuple[Run, ScriptedProvider]:
    """Run the matcher: it asks about Reviewer and Referee, keeps two pairs, and finishes."""

    def finish_with_the_real_id() -> Reply:
        kept = the_alignments(workspace)[-1]
        return calls((FINISH, {"summary": "Matched two classes.", "alignment": kept}))

    model = ScriptedProvider([calls(ASK), calls(KEEP), finish_with_the_real_id])
    return run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace), model


def test_the_second_opinion_is_told_by_its_tool_and_not_in_the_instructions() -> None:
    # So a run that has the tool switched off is not told of it.
    assert "judge_pairs" not in instructions_for("matcher")


def test_the_matcher_is_told_of_the_two_ways_to_find_candidates() -> None:
    told = instructions_for("matcher")

    assert 'method "words" finds names that share whole words' in told
    assert 'method "letters" finds names that are\n  written alike' in told


def test_the_matcher_is_told_to_start_with_letters_and_to_name_the_method() -> None:
    # The tool's default stays "words" for every other caller, so the
    # matcher must name the method in its call to start with letters.
    told = instructions_for("matcher")

    assert 'Start with letters: name\n  method "letters" in your call.' in told
    assert "Use words as a second look where letters give no candidate" in told
    assert "A thing with no candidate by letters may have one by words." in told


def test_with_the_switches_of_the_snapshot_the_matcher_is_as_the_benchmark_had_it(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.switches_file.write_text(AS_THE_SNAPSHOT, encoding="utf-8")
    judge = the_judge_answers(monkeypatch, 1)

    given = tools_given_to(AGENTS["matcher"], default_registry(), switches_of(workspace))
    run, _model = a_run_that_asks_and_keeps(workspace)

    # Eleven tools: the second opinion is not among them ...
    assert len(given.all()) == 11
    assert "judge_pairs" not in run.tools
    # ... so the call is answered as a tool that does not exist, nothing
    # is asked, and the program adds no line about it.
    assert not run.steps[0].calls[0].ok
    assert judge.sent == []
    assert run.notes == []


def test_the_matcher_asks_about_a_pair_and_the_pair_names_its_judgment(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    the_judge_answers(monkeypatch, 1)

    run, model = a_run_that_asks_and_keeps(workspace)

    (judgment,) = JudgmentStore(workspace.judgments_dir).all()
    # The matcher is given the answer, and how many questions it has left.
    assert model.sent[1].answers[0].text.splitlines() == [
        "cmt -> conference: 1 question answered; 0 answers were kept already",
        f'class Reviewer: = Referee  sure  "Read both."  ({judgment.id})',
        "19 of 20 questions are left in this run.",
    ]
    assert judgment.asked_by == run.caller
    assert judgment.about == [CMT + "Reviewer", CONFERENCE + "Referee"]
    # It keeps its pairs itself, with the arguments it always had. The
    # program writes into the pair which judgment it rests on.
    (alignment,) = AlignmentStore(workspace.alignments_dir).all()
    paper, reviewer = alignment.pairs
    assert (paper.based_on, reviewer.based_on) == ("", judgment.id)
    # The answer was advice: the pair is the agent's, with its confidence.
    assert (reviewer.found_by, reviewer.confidence) == ("by an agent", 0.5)
    # What the program counted is kept in the run's record, and shown
    # after the result and when the run is read again.
    line = (
        "Second opinions: 1 of 20 questions asked; 2 pairs kept, 1 rest on a judgment, "
        "0 of them against it."
    )
    assert run.notes == [line]
    assert line in outcome_as_lines(run, "...")
    assert line in run_as_text(run).splitlines()
    # The debug log has the count of the run, and what was linked.
    logged = [record.getMessage() for record in caplog.records]
    assert f"run {run.id}: {line}" in logged
    assert f"1 of the 2 pair(s) {run.caller} keeps rest on a judgment it was given" in logged


def test_a_pair_kept_against_its_judgment_is_shown_so(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The judge answers none; the matcher keeps the pair all the same.
    the_judge_answers(monkeypatch, 0)

    run, _model = a_run_that_asks_and_keeps(workspace)

    (judgment,) = JudgmentStore(workspace.judgments_dir).all()
    (alignment,) = AlignmentStore(workspace.alignments_dir).all()
    assert run.outcome == "finished"
    assert run.notes == [
        "Second opinions: 1 of 20 questions asked; 2 pairs kept, 1 rest on a judgment, "
        "1 of them against it."
    ]
    shown = alignment_as_text(workspace, alignment).splitlines()
    assert shown[-1].endswith(f"by an agent  (against {judgment.id}, which said: none)")
    assert "against" not in shown[-2]


def test_an_answer_from_the_store_costs_no_question_and_is_counted_apart(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_judge_answers(monkeypatch, 1)
    first, _model = a_run_that_asks_and_keeps(workspace)
    judge = the_judge_answers(monkeypatch)  # the second run must not reach it

    second, model = a_run_that_asks_and_keeps(workspace)

    (judgment,) = JudgmentStore(workspace.judgments_dir).all()
    assert judge.sent == []
    assert model.sent[1].answers[0].text.splitlines()[-1] == (
        "20 of 20 questions are left in this run."
    )
    # The record says who else was given the answer ...
    assert (judgment.asked_by, judgment.also_given_to) == (first.caller, [second.caller])
    # ... so the second run's pair names it too.
    assert AlignmentStore(workspace.alignments_dir).all()[-1].pairs[1].based_on == judgment.id
    assert second.notes == [
        "Second opinions: 0 of 20 questions asked, and 1 more answered from what was kept; "
        "2 pairs kept, 1 rest on a judgment, 0 of them against it."
    ]


def test_a_run_that_keeps_nothing_still_says_what_it_asked(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_judge_answers(monkeypatch, 0)
    model = ScriptedProvider([calls(ASK), calls((GIVE_UP, {"reason": "No pair found."}))])

    run = run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace)

    assert run.outcome == "gave up"
    assert run.notes == ["Second opinions: 1 of 20 questions asked; no pair was kept."]


# ----- which switches a run had ----------------------------------------------------------


def test_a_run_with_a_profile_says_so_at_its_start_and_in_its_record(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.profiles_dir.mkdir(parents=True)
    (workspace.profiles_dir / "2026-12-13.toml").write_text(AS_THE_SNAPSHOT, encoding="utf-8")
    model = ScriptedProvider([calls((GIVE_UP, {"reason": "Only a look."}))])
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", lambda _config, *, report: model)
    words = ["agent", "run", "matcher", GOAL, "--project", str(workspace.root)]

    with_it = runner.invoke(app, [*words, "--profile", "2026-12-13"]).output.splitlines()
    model.replies = [calls((GIVE_UP, {"reason": "Only a look."}))]
    without_it = runner.invoke(app, words).output.splitlines()

    # The second line says which profile is in use and what it leaves off ...
    said = (
        "profile '2026-12-13' (named by --profile); 11 of the matcher's 12 tools are on; "
        "off: judge_pairs."
    )
    assert with_it[0].startswith("Running matcher with model ")
    assert with_it[1] == f"Switches: {said}"
    # ... and a run without a profile has no such line: nothing is switched.
    # (That profile leaves the large matcher off too: there is nobody to hand over to.)
    assert "It may hand the job over" not in "\n".join(with_it)
    assert without_it[1].startswith("It may hand the job over to the large-matcher")
    assert without_it[2] == ""
    assert not any(line.startswith("Switches:") for line in without_it)
    # The record keeps it, so that the run can be told apart later.
    first, second = sorted(RunStore(workspace.runs_dir).all(), key=lambda run: run.started_at)
    assert (first.switches, second.switches) == (said, "")
    shown = runner.invoke(
        app, ["run", "show", first.id, "--project", str(workspace.root)]
    ).output.splitlines()
    assert f"  switches: {said}" in shown


def test_the_sentence_about_the_switches_names_where_they_come_from(
    workspace: Workspace,
) -> None:
    matcher, registry = AGENTS["matcher"], default_registry()

    # Nothing is switched: nothing is said.
    assert switches_in_words(matcher, registry, switches_of(workspace)) == ""

    # The project's own file turns two tools off.
    workspace.switches_file.write_text(
        '[tools]\njudge_pairs = "off"\nwrite_block = "off"\n', encoding="utf-8"
    )
    assert switches_in_words(matcher, registry, switches_of(workspace)) == (
        "the project's switches.toml; 10 of the matcher's 12 tools are on; "
        "off: judge_pairs, write_block."
    )

    # A profile that the manifest names, and that leaves every tool on:
    # it is still said that a profile is in use.
    workspace.profiles_dir.mkdir(parents=True)
    (workspace.profiles_dir / "all.toml").write_text('others = "on"\n', encoding="utf-8")
    write_manifest(
        workspace.root,
        '[ontologies.cmt]\nsource = "cmt.ttl"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n\n'
        '[switches]\nprofile = "all"\n',
    )
    named_in_the_manifest = Workspace.load(workspace.root)
    assert switches_in_words(matcher, registry, switches_of(named_in_the_manifest)) == (
        "profile 'all' (named by the project's manifest); all 12 tools of the matcher are on."
    )


# ----- what a run's notes count, and what they must not cost -----------------------------


def test_a_record_that_cannot_be_read_does_not_cost_a_run_its_own_record(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    the_judge_answers(monkeypatch, 1)
    # A judgment file that some other program spoiled. The run never asks about it.
    workspace.judgments_dir.mkdir(parents=True, exist_ok=True)
    (workspace.judgments_dir / "j-00000000ff.json").write_text("{ not a judgment", encoding="utf-8")

    def finish_with_the_real_id() -> Reply:
        return calls((FINISH, {"summary": "Matched.", "alignment": the_alignments(workspace)[-1]}))

    model = ScriptedProvider([calls(KEEP), finish_with_the_real_id])
    run = run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace)

    # The pairs are kept all the same, without what they rest on ...
    (alignment,) = AlignmentStore(workspace.alignments_dir).all()
    assert len(alignment.pairs) == 2
    assert {pair.based_on for pair in alignment.pairs} == {""}
    # ... and the run finished and is saved so. It has no notes.
    assert run.outcome == "finished"
    assert RunStore(workspace.runs_dir).get(run.id).outcome == "finished"
    assert run.notes == []
    # The debug log says why, for both.
    logged = [record.getMessage() for record in caplog.records]
    assert any(line.startswith(f"the pairs of {run.caller} do not name their") for line in logged)
    assert any(
        line.startswith(f"run {run.id} has no notes: they could not be counted") for line in logged
    )


def test_the_note_counts_the_alignment_the_run_handed_in(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_judge_answers(monkeypatch)
    one_pair = ("save_alignment", {"source": "cmt", "target": "conference", "pairs": TWO_PAIRS[:1]})

    def finish_with_the_second() -> Reply:
        return calls((FINISH, {"summary": "Matched.", "alignment": the_alignments(workspace)[-1]}))

    # A first try with one pair, then the corrected alignment with two.
    model = ScriptedProvider([calls(one_pair), calls(KEEP), finish_with_the_second])
    run = run_agent(AGENTS["matcher"], GOAL, model, default_registry(), workspace)

    assert len(the_alignments(workspace)) == 2
    assert run.notes == [
        "Second opinions: 0 of 20 questions asked; 2 pairs kept, 0 rest on a judgment, "
        "0 of them against it."
    ]
