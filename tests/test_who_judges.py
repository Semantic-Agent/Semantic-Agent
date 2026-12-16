"""Tests for which model makes the judgments of a run or a chat.

An agent can put a question to a model: a second opinion on a pair, or the
judgments of a large matching. Which model is asked:

* the one the settings name for that (``judge_model``), if they name one;
* else the model of the run or the chat that asks, with the effort it has
  there. What ``--model`` names for a run gets its questions too.

A person who runs an agent on a server of their own must not find that its
questions went to another service. Where they do go to another model, because
the settings say so, a line names it before anything is sent.
"""

import logging
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.loop import GIVE_UP, HAND_OVER
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.cli import app
from semantic_agent.settings import ModelConfig
from semantic_agent.tools import Question, ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
MANIFEST = (
    '[ontologies.cmt]\nsource = "cmt.ttl"\n\n[ontologies.conference]\nsource = "conference.ttl"\n'
)

# Claude, with an effort of its own, and a server of the user's.
MODELS = """\
[models.claude]
provider = "anthropic"
model = "claude-opus-5-5"
effort = "medium"

[models.local]
provider = "openai-compatible"
base_url = "http://localhost:8000/v1"
model = "small-model"
"""

THE_LINE = "Second opinions: 'claude' (claude-opus-5-5, at Anthropic)."

# What the agent does: it asks for one second opinion, and ends.
ASKS = calls(
    (
        "judge_pairs",
        {
            "source": "cmt",
            "target": "conference",
            "questions": [
                {"entity": "Reviewer", "candidates": ["Referee"], "doubt": "No word in common."}
            ],
        },
    )
)
ENDS = calls((GIVE_UP, {"reason": "That was all."}))

# What the model that judges answers.
THE_SAME = calls(
    (
        ANSWER,
        {
            "candidate": 1,
            "relation": "same",
            "sure": True,
            "confidence": 0.9,
            "reason": "Both review papers.",
        },
    )
)


def a_project(folder: Path, agents: str = "") -> Path:
    """Make a project with two ontologies and two models; ``agents`` are more lines of [agents].

    The usual model is Claude, as the starter files have it.
    """

    for name, thing in (("cmt", "Reviewer"), ("conference", "Referee")):
        prefix = f"@prefix : <http://example.org/{name}#> .\n\n"
        (folder / f"{name}.ttl").write_text(f"{HEAD}{prefix}:{thing} a owl:Class .\n", "utf-8")
    write_manifest(folder, f'{MANIFEST}\n[agents]\nmodel = "claude"\n{agents}\n')
    (folder / ".semantic-space" / "models.toml").write_text(MODELS, encoding="utf-8")
    return folder


def the_models_say(monkeypatch: pytest.MonkeyPatch, *scripts: list[object]) -> list[ModelConfig]:
    """Put scripted models in place of the real ones; return what each was made with.

    The first that is made follows the first script, the second the second,
    and so on: the agent's own model is made before the one it asks.
    """

    waiting = list(scripts)
    made_with: list[ModelConfig] = []

    def make(config: ModelConfig, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return ScriptedProvider(list(waiting.pop(0)))  # type: ignore[arg-type]

    for where in ("agents.providers", "agents.chat", "cli_agent"):
        monkeypatch.setattr(f"semantic_agent.{where}.provider_for", make)
    return made_with


def run_matcher(project: Path, *words: str) -> list[str]:
    """Run the matcher on a goal, with these options; return the lines it printed."""

    goal = "Match cmt with conference."
    command = ["agent", "run", "matcher", goal, *words, "--project", str(project)]
    return runner.invoke(app, command).output.splitlines()


# ----- a run -----------------------------------------------------------------------------


def test_the_model_named_for_a_run_judges_too_and_thinks_as_hard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path)
    made_with = the_models_say(monkeypatch, [ASKS, ENDS], [THE_SAME])

    lines = run_matcher(project, "--model", "local", "--effort", "high")

    # The settings name Claude for agents. The run was given the server, and
    # its question went there as well, at the effort of the run.
    _agent, judge = made_with
    assert (judge.model, judge.base_url) == ("small-model", "http://localhost:8000/v1")
    assert judge.effort == "high"
    [judgment] = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert (judgment.model, judgment.effort) == ("local", "high")
    # One model does it all, so no second one is named.
    assert not any(line.startswith("Second opinions: '") for line in lines)


def test_a_run_without_a_model_of_its_own_is_judged_by_the_usual_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = the_models_say(monkeypatch, [ASKS, ENDS], [THE_SAME])

    run_matcher(a_project(tmp_path))

    assert [config.model for config in made_with] == ["claude-opus-5-5", "claude-opus-5-5"]
    assert made_with[1].effort == "medium"


def test_the_model_the_settings_name_for_judgments_wins_and_is_named_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path, 'judge_model = "claude"')
    made_with = the_models_say(monkeypatch, [ASKS, ENDS], [THE_SAME])

    lines = run_matcher(project, "--model", "local", "--effort", "high")

    # It judges at its own level: --effort was for the model of the run.
    _agent, judge = made_with
    assert (judge.model, judge.effort) == ("claude-opus-5-5", "medium")
    assert lines[0].startswith("Running matcher with model 'local' (small-model, at ")
    assert lines[1] == THE_LINE


def test_the_effort_the_settings_name_for_judgments_wins_in_any_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path, 'judge_effort = "low"')
    made_with = the_models_say(monkeypatch, [ASKS, ENDS], [THE_SAME])

    run_matcher(project, "--model", "local", "--effort", "high")

    agent, judge = made_with
    assert (agent.effort, judge.effort) == ("high", "low")
    assert judge.model == "small-model"


def test_another_model_under_the_same_name_is_named_as_well(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path, 'judge_model = "claude:claude-haiku-5-5"\njudge_effort = "high"')
    the_models_say(monkeypatch, [ENDS])

    lines = run_matcher(project)

    assert lines[1] == "Second opinions: 'claude' (claude-haiku-5-5, at Anthropic), effort high."


def test_an_agent_that_asks_nobody_has_no_such_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path, 'judge_model = "claude"')
    the_models_say(monkeypatch, [ENDS], [ENDS], [ENDS])

    # The explorer has no tool that asks for a judgment.
    command = ["agent", "run", "explorer", "Which classes?", "--model", "local"]
    explorer = runner.invoke(app, [*command, "--project", str(project)]).output

    assert "Second opinions: '" not in explorer
    # The matcher has one. Without it, the large matcher may still take the
    # job over and ask; only when that is forbidden too is nobody asked.
    switched_off = '[tools]\njudge_pairs = "off"\n'
    (project / ".semantic-space" / "switches.toml").write_text(switched_off, encoding="utf-8")
    assert THE_LINE in run_matcher(project, "--model", "local")
    assert THE_LINE not in run_matcher(project, "--model", "local", "--no-hand-over")


def test_a_run_that_takes_the_job_over_is_judged_by_the_same_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (What words the two share decides who is asked about: "Reviewer".)
    project = a_project(tmp_path)
    (project / "conference.ttl").write_text(
        f"{HEAD}@prefix : <http://example.org/conference#> .\n\n:Paper_reviewer a owl:Class .\n",
        encoding="utf-8",
    )
    judges = calls(("judge_candidates", {"source": "cmt", "target": "conference"}))
    hands_over = calls((HAND_OVER, {"note": "Too large for me."}))
    made_with = the_models_say(monkeypatch, [hands_over], [judges, ENDS], [THE_SAME])

    run_matcher(project, "--model", "local", "--effort", "high")

    assert [config.model for config in made_with] == ["small-model"] * 3
    assert made_with[2].effort == "high"


# ----- a chat, and -p --------------------------------------------------------------------


def test_in_a_chat_the_model_in_use_judges_also_after_it_was_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path)
    made_with = the_models_say(
        monkeypatch, [ASKS, says("Done.")], [THE_SAME], [ASKS, says("Done.")], [THE_SAME]
    )

    runner.invoke(
        app,
        ["chat", "--model", "local", "--project", str(project)],
        input="Are they the same?\n/model claude\nAnd now?\n/quit\n",
    )

    # The chat's model, its judge; the new model, and its judge.
    assert [config.model for config in made_with] == [
        "small-model",
        "small-model",
        "claude-opus-5-5",
        "claude-opus-5-5",
    ]


def test_a_chat_names_the_other_model_at_its_start_and_after_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path, 'judge_model = "claude"')
    the_models_say(monkeypatch, [], [], [])

    output = runner.invoke(
        app,
        ["chat", "--model", "local", "--project", str(project)],
        input="/model claude\n/model local\n/quit\n",
    ).output

    # At the start, and again when the chat goes back to the server. In
    # between Claude is the chat's own model, and there is nothing to say.
    assert output.count(THE_LINE) == 2
    started, _, after = output.partition("Now using 'claude'")
    assert THE_LINE in started
    assert THE_LINE in after.partition("Now using 'local'")[2]


def test_p_names_the_other_model_before_the_task_is_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = a_project(tmp_path, 'judge_model = "claude"')
    the_models_say(monkeypatch, [says("Two classes.")])

    result = runner.invoke(
        app, ["-p", "How many classes?", "--model", "local", "--project", str(project)]
    )

    assert result.exit_code == 0
    assert THE_LINE in result.stderr
    # The answer alone is on standard output, as before.
    assert result.stdout.strip() == "Two classes."


def test_the_question_to_run_a_specialist_names_the_other_model(tmp_path: Path) -> None:
    asked: list[str] = []

    def says_no(question: Question) -> str:
        asked.append(question.line)
        return "n"

    workspace = Workspace.load(a_project(tmp_path, 'judge_model = "claude"'))
    context = ToolContext(workspace=workspace, caller="assistant", mode="manual", ask=says_no)

    default_registry().run(
        context,
        "run_agent",
        {"agent": "matcher", "goal": "Match cmt with conference.", "model": "local"},
    )

    # What the person says yes to holds where the data goes.
    [line] = asked
    assert THE_LINE in line


def test_a_specialist_started_from_a_chat_is_judged_by_its_own_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = Workspace.load(a_project(tmp_path))
    shown: list[str] = []
    context = ToolContext(
        workspace=workspace,
        caller="assistant",
        mode="manual",
        ask=lambda _question: "y",
        show=shown.append,
        model=workspace.model("claude"),  # what the chat uses
    )
    job = {"agent": "matcher", "goal": "Match cmt with conference.", "model": "local"}
    made_with = the_models_say(monkeypatch, [ASKS, ENDS], [THE_SAME], [ENDS])

    default_registry().run(context, "run_agent", job)

    # The specialist was given the server, and so were its questions.
    assert [config.model for config in made_with] == ["small-model", "small-model"]
    assert THE_LINE not in shown

    # Where the settings name another model for that, its first lines say so.
    a_project(tmp_path, 'judge_model = "claude"')
    context = replace(context, workspace=Workspace.load(tmp_path))
    default_registry().run(context, "run_agent", job)
    assert THE_LINE in shown


# ----- the debug log ---------------------------------------------------------------------


def test_the_log_says_which_model_judges_and_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project = a_project(tmp_path)
    the_models_say(monkeypatch, [ASKS, ENDS], [THE_SAME], [ENDS])

    with caplog.at_level(1, logger="semantic_agent"):
        run_matcher(project, "--model", "local")
        assert (
            "judgments are made by the model 'local' (the model of the run that asks), "
            "with its own effort"
        ) in caplog.messages
        caplog.clear()
        a_project(tmp_path, 'judge_model = "claude"')
        run_matcher(project, "--model", "local")

    # That the data goes to a second model is in the less detailed log too.
    [line] = [one for one in caplog.records if one.message.startswith("judgments go to another")]
    assert line.levelno == logging.DEBUG
    assert line.message == (
        "judgments go to another model than the run's own: 'claude' (claude-opus-5-5, at Anthropic)"
    )
