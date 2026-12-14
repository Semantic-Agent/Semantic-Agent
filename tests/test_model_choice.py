"""Tests for naming a model as NAME:MODEL-ID.

Wherever a model is chosen, the name of a ``[models]`` table can be followed
by a colon and the ID of another model that is reached the same way:
``claude:claude-haiku-5-5``. A command, an argument of a tool, and the lines
``model`` and ``judge_model`` of ``[agents]`` all take it, because all of them
are resolved in one place (``Workspace.model``).
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.cli import app
from semantic_agent.errors import SemanticAgentError
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import ManifestError, Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
CMT_TTL = HEAD + "@prefix : <http://example.org/cmt#> .\n\n:Reviewer a owl:Class .\n"
CONFERENCE_TTL = HEAD + "@prefix : <http://example.org/conference#> .\n\n:Referee a owl:Class .\n"
ONTOLOGIES = (
    '[ontologies.cmt]\nsource = "cmt.ttl"\n\n[ontologies.conference]\nsource = "conference.ttl"\n'
)

# Two models: Claude with an effort of its own, and a server of the user's.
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


def a_project(folder: Path, agents: str = 'model = "claude"') -> Path:
    """Make a project with two ontologies, the two models, and these lines under [agents]."""

    (folder / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (folder / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(folder, ONTOLOGIES + f"\n[agents]\n{agents}\n")
    # The models file lies beside the manifest. (It is written without
    # loading the project: some tests make settings that cannot be loaded.)
    (folder / ".semantic-space" / "models.toml").write_text(MODELS, encoding="utf-8")
    return folder


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return a_project(tmp_path)


def the_model_is(monkeypatch: pytest.MonkeyPatch, replies: list[object]) -> list[object]:
    """Put a scripted model in place of a real one; return the settings it was made with."""

    made_with: list[object] = []

    def make(config: object, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return ScriptedProvider(list(replies))  # type: ignore[arg-type]

    for where in ("providers", "chat"):
        monkeypatch.setattr(f"semantic_agent.agents.{where}.provider_for", make)
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", make)
    return made_with


THE_SAME = calls(
    (ANSWER, {"candidate": 1, "sure": True, "confidence": 0.9, "reason": "Both review papers."})
)


# ----- the one place a name is resolved --------------------------------------------------


def test_a_name_with_an_id_is_the_table_asked_for_that_model(project: Path) -> None:
    workspace = Workspace.load(project)

    name, config = workspace.model("claude:claude-haiku-5-5")
    plain_name, plain = workspace.model("claude")

    # The name is the table's, and only the model differs from the table.
    assert (name, config.model) == ("claude", "claude-haiku-5-5")
    assert (config.provider, config.effort) == ("anthropic", "medium")
    assert (plain_name, plain.model) == ("claude", "claude-opus-5-5")


@pytest.mark.parametrize(
    ("named", "model_id"),
    [("local:Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-27B"), ("local:llama3:8b", "llama3:8b")],
)
def test_an_id_may_hold_a_slash_or_a_colon_itself(project: Path, named: str, model_id: str) -> None:
    # A table's name holds no colon: the first colon divides the two.
    name, config = Workspace.load(project).model(named)

    assert (name, config.model) == ("local", model_id)
    assert config.base_url == "http://localhost:8000/v1"


@pytest.mark.parametrize(
    ("named", "said"),
    [
        ("haiku:claude-haiku-5-5", "no model named 'haiku' (there is: "),
        ("claude:", "'claude:' does not say which model: after the colon comes the ID"),
        ("claude:two words", "does not say which model"),
    ],
    ids=["no such table", "nothing after the colon", "a space in the id"],
)
def test_what_names_no_model_is_refused(project: Path, named: str, said: str) -> None:
    with pytest.raises(ManifestError) as refused:
        Workspace.load(project).model(named)

    assert said in str(refused.value)


# ----- in the settings -------------------------------------------------------------------


def test_the_settings_can_name_the_usual_model_and_the_judge_with_an_id(tmp_path: Path) -> None:
    project = a_project(
        tmp_path,
        'model = "claude:claude-haiku-5-5"\njudge_model = "claude:claude-sonnet-5-5"',
    )
    workspace = Workspace.load(project)

    name, usual = workspace.model()
    _name, judge = workspace.model(workspace.settings.agents.judge_model)

    assert (name, usual.model, judge.model) == ("claude", "claude-haiku-5-5", "claude-sonnet-5-5")
    # 'config' lists the two lines as they are written.
    listed = runner.invoke(app, ["config", "--project", str(project)]).output
    assert "claude:claude-haiku-5-5" in listed
    assert "claude:claude-sonnet-5-5" in listed


def test_the_table_that_the_settings_name_must_be_declared(tmp_path: Path) -> None:
    a_project(tmp_path, 'model = "haiku:claude-haiku-5-5"')

    with pytest.raises(SemanticAgentError) as refused:
        Workspace.load(tmp_path)

    assert ("agents.model is 'haiku:claude-haiku-5-5', but no [models.haiku] is declared") in str(
        refused.value
    )


def test_a_line_of_the_settings_that_is_no_name_says_how_a_model_is_named(tmp_path: Path) -> None:
    a_project(tmp_path, 'judge_model = "Claude Haiku"')

    with pytest.raises(SemanticAgentError) as refused:
        Workspace.load(tmp_path)

    assert "or by that name, a colon and the ID of a model, without spaces" in str(refused.value)


# ----- on the commands -------------------------------------------------------------------


def test_a_judgment_can_be_asked_of_a_model_named_with_its_id(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = the_model_is(monkeypatch, [THE_SAME])

    result = runner.invoke(
        app,
        [
            "alignment",
            "judge",
            "cmt",
            "conference",
            "Reviewer",
            "--with",
            "Referee",
            "--model",
            "claude:claude-haiku-5-5",
            "--effort",
            "high",
            "--project",
            str(project),
        ],
    )

    # The first line says which model, by its table and its ID ...
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == (
        "Judging with model 'claude' (claude-haiku-5-5, at Anthropic), effort high: 1 question."
    )
    # ... the model is made with that ID, and the judgment's record keeps both.
    assert (made_with[0].model, made_with[0].effort) == ("claude-haiku-5-5", "high")  # type: ignore[attr-defined]
    (judgment,) = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert judgment.model == "claude"


def test_an_agent_can_be_run_on_a_model_named_with_its_id(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = the_model_is(monkeypatch, [calls(("give_up", {"reason": "Only a look."}))])

    result = runner.invoke(
        app,
        [
            "agent",
            "run",
            "matcher",
            "Match cmt with conference.",
            "--model",
            "local:Qwen/Qwen3.5-27B",
            "--project",
            str(project),
        ],
    )

    assert result.output.splitlines()[0] == (
        "Running matcher with model 'local' (Qwen/Qwen3.5-27B, at http://localhost:8000/v1)."
    )
    assert made_with[0].model == "Qwen/Qwen3.5-27B"  # type: ignore[attr-defined]


def test_a_chat_can_be_started_on_a_model_named_with_its_id(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = the_model_is(monkeypatch, [says("Hello.")])

    result = runner.invoke(
        app,
        ["chat", "--by", "ann", "--model", "claude:claude-haiku-5-5", "--project", str(project)],
        input="Hi\n/quit\n",
    )

    assert "Semantic Agent chat · model 'claude' (claude-haiku-5-5, at Anthropic)" in result.output
    assert made_with[0].model == "claude-haiku-5-5"  # type: ignore[attr-defined]


def test_the_assistant_can_name_a_model_with_its_id_for_judgments(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = the_model_is(monkeypatch, [])
    context = ToolContext(workspace=Workspace.load(project), caller="assistant")

    result = default_registry().run(
        context,
        "judge_candidates",
        {"source": "cmt", "target": "conference", "model": "claude:claude-haiku-5-5"},
    )

    # (Nothing has candidates here, so nothing is asked: the model is found all the same.)
    assert result.ok
    assert made_with[0].model == "claude-haiku-5-5"  # type: ignore[attr-defined]
    assert "judge_candidates" in AGENTS["assistant"].tools


# ----- the debug log ---------------------------------------------------------------------


def test_the_debug_log_says_that_a_table_is_used_with_another_model(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [THE_SAME])
    start = ["--debug", "alignment", "judge", "cmt", "conference", "Reviewer", "--with", "Referee"]

    runner.invoke(app, [*start, "--model", "claude:claude-haiku-5-5", "--project", str(project)])

    logs = sorted((project / ".semantic-space" / "cache" / "logs").glob("*.log"))
    lines = [
        line for line in logs[-1].read_text(encoding="utf-8").splitlines() if "asked for" in line
    ]
    assert len(lines) == 1
    assert lines[0].endswith(
        "the model 'claude' is asked for 'claude-haiku-5-5' in place of 'claude-opus-5-5', "
        "as 'claude:claude-haiku-5-5' names it"
    )


def test_a_chat_with_an_effort_needs_a_model_to_give_it_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two models, and the settings name neither. A chat alone starts
    # without a model; with --effort there is no model the level could be
    # checked against, so it says how one is named.
    project = a_project(tmp_path, agents="max_steps = 24")
    made_with = the_model_is(monkeypatch, [])

    result = runner.invoke(
        app, ["chat", "--by", "ann", "--effort", "high", "--project", str(project)], input="/quit\n"
    )

    assert result.exit_code == 1
    assert "there are several models; choose one with --model" in result.output
    assert made_with == []
