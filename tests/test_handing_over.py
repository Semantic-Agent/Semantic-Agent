"""Tests for handing over: the small matcher passes a job on that is too large for it.

The ``matcher`` can end its run with the tool ``hand_over``. The program then
runs the ``large-matcher`` on the same task, and its result is the result of
the job. These tests go through a whole job at the terminal and in a chat,
what is said before it, what the second run is given, until when the first
can hand over, and everything that forbids it. Scripted models stand in: one
for each run, and ``Knowing`` for the judgments.
"""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from knowing import Knowing, the_model_is
from semantic_agent.agents import AGENTS, FINISH, Run, RunStore
from semantic_agent.agents.catalog import tools_given_to
from semantic_agent.agents.context import instructions_for
from semantic_agent.agents.handing_over import who_takes_over
from semantic_agent.agents.loop import HAND_OVER
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import AlignmentStore
from semantic_agent.cli import app
from semantic_agent.switches import switches_of
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
BODY = HEAD + "@prefix : <http://example.org/body#> .\n:Hand a owl:Class .\n:Elbows a owl:Class .\n"
ANATOMY = (
    HEAD
    + "@prefix : <http://example.org/anatomy#> .\n:Hand a owl:Class .\n:Elbow a owl:Class .\n"
    + ":Liver a owl:Class .\n"
)
GOAL = "Match body with anatomy."
NOTE = "Both are far too large to read. Elbows looks like Elbow."

PASS_IT_ON = calls((HAND_OVER, {"note": NOTE}))


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    (tmp_path / "body.ttl").write_text(BODY, encoding="utf-8")
    (tmp_path / "anatomy.ttl").write_text(ANATOMY, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.body]\nsource = "body.ttl"\n\n[ontologies.anatomy]\nsource = "anatomy.ttl"\n',
    )
    return Workspace.load(tmp_path)


@pytest.fixture(autouse=True)
def judging(monkeypatch: pytest.MonkeyPatch) -> Knowing:
    knowing = Knowing(replies=[], known={"Elbows": ("Elbow", "same", True)})
    the_model_is(monkeypatch, knowing)
    return knowing


def the_large_one(project: Workspace) -> ScriptedProvider:
    """A stand-in for the large matcher that does the whole job."""

    def id_() -> str:
        return AlignmentStore(project.alignments_dir).all()[-1].id

    both = {"source": "body", "target": "anatomy", "method": "grouped"}
    return ScriptedProvider(
        [
            calls(("match_ontologies", both)),
            lambda: calls(("find_missing", {"alignment": id_()})),
            lambda: calls((FINISH, {"summary": "Matched both.", "alignment": id_()})),
        ]
    )


def agents_are(monkeypatch: pytest.MonkeyPatch, *models: ScriptedProvider) -> None:
    """Let each run at the terminal reach the next of these stand-ins."""

    left = list(models)
    monkeypatch.setattr(
        "semantic_agent.cli_agent.provider_for", lambda _config, *, report: left.pop(0)
    )


def typed(project: Workspace, *words: str, agent: str = "matcher") -> tuple[int, str]:
    result = runner.invoke(
        app, ["agent", "run", agent, GOAL, *words, "--project", str(project.root)]
    )
    return result.exit_code, result.output


def runs(project: Workspace) -> list[Run]:
    """The records of the runs, the first one first."""

    return sorted(RunStore(project.runs_dir).all(), key=lambda run: run.started_at)


def offered(model: ScriptedProvider) -> bool:
    return HAND_OVER in {tool.name for tool in model.tools}


# ----- a whole job -----------------------------------------------------------------------


def test_the_large_matcher_does_the_job_and_its_result_is_the_result(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    small, large = ScriptedProvider([PASS_IT_ON]), the_large_one(project)
    agents_are(monkeypatch, small, large)

    status, output = typed(project)

    assert status == 0
    first, second = runs(project)
    assert (first.agent, first.outcome, first.handed_over_to) == (
        "matcher",
        "handed over",
        "large-matcher",
    )
    assert (second.agent, second.outcome, second.handed_over_by) == (
        "large-matcher",
        "finished",
        first.id,
    )
    assert f"The matcher hands the job over to the large-matcher: {NOTE}" in output
    assert output.index("hands the job over") < output.index("Finished.")
    (alignment,) = AlignmentStore(project.alignments_dir).all()
    assert f"alignment: {alignment.id}" in output
    assert f"It took the job over from run {first.id}." in output


def test_the_second_run_is_given_the_same_task_and_the_note(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    small, large = ScriptedProvider([PASS_IT_ON]), the_large_one(project)
    agents_are(monkeypatch, small, large)

    typed(project)

    told = large.sent[0].text
    assert f"Your task:\n{GOAL}\n\nThe matcher looked at this first" in told
    assert told.endswith(f"What it noted:\n{NOTE}")
    assert runs(project)[1].goal == GOAL
    # It is the large matcher as it always is, and cannot hand over in its turn.
    assert large.instructions == instructions_for("large-matcher", notes=True)
    assert not offered(large)


def test_the_limits_of_the_first_run_are_not_those_of_the_second(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One step is enough to hand over. The large matcher needs three.
    agents_are(monkeypatch, ScriptedProvider([PASS_IT_ON]), the_large_one(project))

    status, output = typed(project, "--max-steps", "1")

    assert status == 0
    assert "Running large-matcher with the same model: at most 300 steps and 6 hours." in output
    assert len(runs(project)[1].steps) == 3


def test_how_the_second_run_ends_is_how_the_job_ends(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    gives_up = ScriptedProvider([calls(("give_up", {"reason": "Nothing fits."}))])
    agents_are(monkeypatch, ScriptedProvider([PASS_IT_ON]), gives_up)

    status, output = typed(project)

    assert status == 1
    assert "Ended: gave up. Nothing fits." in output


def test_run_show_names_the_other_run(project: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    agents_are(monkeypatch, ScriptedProvider([PASS_IT_ON]), the_large_one(project))
    typed(project)
    first, second = runs(project)

    def shown(run: Run) -> str:
        return runner.invoke(app, ["run", "show", run.id, "--project", str(project.root)]).output

    assert f"Outcome: handed over to the large-matcher\n  {NOTE}" in shown(first)
    assert f"  taken over from: run {first.id}\n" in shown(second)


# ----- in a chat ---------------------------------------------------------------------------


def test_the_assistant_gets_the_result_of_the_last_run(
    project: Workspace, monkeypatch: pytest.MonkeyPatch, judging: Knowing
) -> None:
    asked: list[str] = []
    lines: list[str] = []

    def yes(question: Any) -> str:
        asked.append(question.line)
        return "yes"

    # The same function gives the models of the two runs, and then that of the judgments.
    models = [ScriptedProvider([PASS_IT_ON]), the_large_one(project), judging]
    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for",
        lambda _config, *, report: models.pop(0) if len(models) > 1 else models[0],
    )
    context = ToolContext(
        workspace=project, caller="chat", mode="manual", ask=yes, show=lines.append
    )
    result = default_registry().run(context, "run_agent", {"agent": "matcher", "goal": GOAL})

    # One question for the whole job, and it says what can come of it.
    (question,) = asked
    assert (
        "It may hand the job over to the large-matcher: at most 300 steps and 6 hours" in question
    )
    assert "Finished." in result.text
    assert "It took the job over from run r-" in result.text
    assert any(line.startswith("The matcher hands the job over") for line in lines)
    assert [run.outcome for run in runs(project)] == ["handed over", "finished"]


def test_the_assistant_can_forbid_it_too(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def no(question: Any) -> str:
        asked.append(question.line)
        return "no"

    context = ToolContext(workspace=project, caller="chat", mode="manual", ask=no)
    arguments = {"agent": "matcher", "goal": GOAL, "no_hand_over": True}
    default_registry().run(context, "run_agent", arguments)

    assert "hand the job over" not in asked[0]


# ----- until when ----------------------------------------------------------------------------


def test_once_it_has_kept_an_alignment_it_cannot_hand_over(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    hand = {"source": "Hand", "target": "Hand"}

    def finish() -> Any:
        (kept,) = AlignmentStore(project.alignments_dir).all()
        return calls((FINISH, {"summary": "Only the hands.", "alignment": kept.id}))

    small = ScriptedProvider(
        [
            calls(("save_alignment", {"source": "body", "target": "anatomy", "pairs": [hand]})),
            PASS_IT_ON,
            finish,
        ]
    )
    agents_are(monkeypatch, small)

    status, _ = typed(project)

    (refused,) = small.sent[2].answers
    assert "You cannot hand over: you have kept alignment a-" in refused.text
    assert status == 0
    (only,) = runs(project)
    assert only.outcome == "finished"


def test_an_alignment_of_somebody_else_does_not_stand_in_the_way(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(
        app, ["alignment", "save", "body", "anatomy", "Hand=Hand", "--project", str(project.root)]
    )
    (project.alignments_dir / "a-0123456789.json").write_text("spoiled", encoding="utf-8")
    agents_are(
        monkeypatch,
        ScriptedProvider([PASS_IT_ON]),
        ScriptedProvider([calls(("give_up", {"reason": "Enough."}))]),
    )

    typed(project)

    assert [run.outcome for run in runs(project)] == ["handed over", "gave up"]


@pytest.mark.parametrize(
    ("arguments", "why"),
    [({"note": "  "}, "the note is empty"), ({}, "note: Field required")],
)
def test_it_must_say_why(
    project: Workspace, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, str], why: str
) -> None:
    small = ScriptedProvider(
        [calls((HAND_OVER, arguments)), calls(("give_up", {"reason": "Enough."}))]
    )
    agents_are(monkeypatch, small)

    typed(project)

    (refused,) = small.sent[1].answers
    assert why in refused.text
    assert len(runs(project)) == 1


# ----- what forbids it --------------------------------------------------------------------------


def test_the_user_is_told_before_and_can_forbid_it(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    gives_up = calls(("give_up", {"reason": "Enough."}))
    allowed, forbidden = ScriptedProvider([gives_up]), ScriptedProvider([gives_up])
    agents_are(monkeypatch, allowed, forbidden)

    _, with_it = typed(project)
    _, without = typed(project, "--no-hand-over")

    assert (
        "It may hand the job over to the large-matcher: at most 300 steps and 6 hours more. "
        "Beside its own steps it asks the model for judgments, at most 50 new requests in each "
        "call of a matching tool. --no-hand-over forbids it." in with_it
    )
    assert "hand" not in without.split("gave up")[0].replace("--no-hand-over", "")
    assert offered(allowed)
    assert not offered(forbidden)


def test_without_it_the_matcher_is_told_exactly_what_it_was_told_before(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    gives_up = calls(("give_up", {"reason": "Enough."}))
    allowed, forbidden = ScriptedProvider([gives_up]), ScriptedProvider([gives_up])
    agents_are(monkeypatch, allowed, forbidden)

    typed(project)
    typed(project, "--no-hand-over")

    # Its instructions do not speak of it, with or without: the tool says it all.
    assert allowed.instructions == forbidden.instructions == instructions_for("matcher")
    assert "large" not in instructions_for("matcher").replace("If one is large", "")
    one_more = [tool for tool in allowed.tools if tool not in forbidden.tools]
    assert [tool.name for tool in one_more] == [HAND_OVER]
    its_own = tools_given_to(AGENTS["matcher"], default_registry(), switches_of(project))
    assert [tool.name for tool in forbidden.tools] == [
        *(tool.name for tool in its_own.all()),
        "finish",
        "give_up",
    ]


@pytest.mark.parametrize(
    "switches",
    [
        '[agents]\nlarge-matcher = "off"\n',
        # As the profiles of a benchmark do: what they do not name is off.
        'others = "off"\n\n[tools]\nclass_tree = "on"\n\n[agents]\nmatcher = "on"\n',
    ],
    ids=["the agent is off", "others are off"],
)
def test_where_the_large_matcher_is_switched_off_there_is_nobody_to_hand_over_to(
    project: Workspace, monkeypatch: pytest.MonkeyPatch, switches: str
) -> None:
    (project.space / "switches.toml").write_text(switches, encoding="utf-8")
    small = ScriptedProvider([calls(("give_up", {"reason": "Enough."}))])
    agents_are(monkeypatch, small)

    _, output = typed(project)

    assert not offered(small)
    assert "It may hand the job over" not in output


def test_only_the_matcher_hands_over(project: Workspace) -> None:
    registry, switches = default_registry(), switches_of(project)

    can = [a.name for a in AGENTS.values() if who_takes_over(a, registry, switches) is not None]
    status, output = typed(project, "--no-hand-over", agent="explorer")

    assert can == ["matcher"]
    assert status == 1
    assert "--no-hand-over is for the matcher only: 'explorer' hands no job over" in output


# ----- the debug log -----------------------------------------------------------------------------


def test_the_debug_log_says_that_the_job_went_over_and_not_what_was_noted(
    project: Workspace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    agents_are(monkeypatch, ScriptedProvider([PASS_IT_ON]), the_large_one(project))

    with caplog.at_level("DEBUG", logger="semantic_agent"):
        typed(project)

    log = "\n".join(record.getMessage() for record in caplog.records if record.levelno >= 10)
    first, _ = runs(project)
    assert (
        f"run {first.id} hands the job over to the large-matcher, with a note of {len(NOTE)} "
        "characters" in log
    )
    assert "far too large to read" not in log
