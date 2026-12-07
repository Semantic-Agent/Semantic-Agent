"""Tests for the ``semantic-agent agent ...`` and ``semantic-agent run ...`` commands.

The runs these tests read are made with the scripted model, so no real
model is needed. What the loop does is tested in ``test_agents.py``; these
tests are about what the commands print.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, FINISH, GIVE_UP, run_agent
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.cli import app
from semantic_agent.tools import Arguments, Tool, ToolContext, ToolRegistry, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


def run(workspace: Workspace, *arguments: str) -> tuple[int, str]:
    """Run ``semantic-agent <arguments>`` in the workspace; return exit code and output."""

    result = runner.invoke(app, [*arguments, "--project", str(workspace.root)])
    return result.exit_code, result.output


def test_agent_list_says_which_agents_can_run() -> None:
    result = runner.invoke(app, ["agent", "list"])

    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert [line.split()[0] for line in lines] == list(AGENTS)
    assert "ready" in next(line for line in lines if line.startswith("explorer"))
    assert "waits for" in next(line for line in lines if line.startswith("matcher"))


def test_agent_show_prints_what_the_model_is_told(workspace: Workspace) -> None:
    code, output = run(workspace, "agent", "show", "matcher", "--briefing")

    assert code == 0
    assert "  judge_pairs  (not built yet)" in output
    assert "  finish  (hands in the result)" in output
    assert "Instructions:" in output
    assert "Briefing on the workspace" in output
    assert "Ontology library" in output


def test_agent_show_for_the_assistant_shows_chat_instructions() -> None:
    result = runner.invoke(app, ["agent", "show", "assistant"])

    assert result.exit_code == 0
    assert "You are talking with a person in a terminal" in result.output
    # It hands in no result, so it has no finish tool.
    assert "finish  (hands in the result)" not in result.output


def test_agent_show_reports_an_unknown_agent() -> None:
    result = runner.invoke(app, ["agent", "show", "poet"])

    assert result.exit_code == 1
    assert "there is no agent called 'poet'" in result.output


def test_run_list_and_show(workspace: Workspace) -> None:
    assert run(workspace, "run", "list")[1] == "No runs.\n"
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "novel"})),
            calls((FINISH, {"answer": "Novel.", "terms": [NS + "Novel"]})),
        ]
    )
    made = run_agent(AGENTS["explorer"], "Which books?", model, default_registry(), workspace)

    code, listed = run(workspace, "run", "list")
    assert code == 0
    assert f"{made.id}" in listed
    assert "explorer   finished     2 steps  Which books?" in listed

    code, shown = run(workspace, "run", "show", made.id)
    assert code == 0
    assert f"Run {made.id}  (run)" in shown
    assert "  goal:    Which books?" in shown
    assert "Your task:\n        Which books?" in shown  # what the model was sent
    assert 'calls search_entities {"ontology": "library", "text": "novel"}' in shown
    assert f"-> ok: class  Novel  <{NS}Novel>" in shown
    assert "Outcome: finished" in shown
    assert '"answer": "Novel."' in shown


def test_run_show_prints_the_traceback_of_a_fault_of_the_program(workspace: Workspace) -> None:
    def has_a_bug(_context: ToolContext, _arguments: Arguments) -> str:
        raise ZeroDivisionError("a bug nobody foresaw")

    faulty = Tool(
        name="search_entities",
        group="test",
        effect="read",
        description="Stands in for a tool with a bug.",
        parameters=Arguments,
        handler=has_a_bug,
    )
    model = ScriptedProvider(
        [
            calls(("search_entities", {})),
            calls((FINISH, {"answer": "Novel.", "terms": [NS + "Novel"]})),
        ]
    )
    made = run_agent(AGENTS["explorer"], "Which books?", model, ToolRegistry([faulty]), workspace)

    code, shown = run(workspace, "run", "show", made.id)

    # The traceback is printed whole, also without --full: it is what a bug is found by.
    assert code == 0
    assert "-> failed: Not carried out: this tool failed through a fault of the program" in shown
    assert "       a fault of the program; its traceback:" in shown
    assert "ZeroDivisionError: a bug nobody foresaw" in shown
    assert "Outcome: finished" in shown


def test_run_show_shortens_long_texts_unless_asked(workspace: Workspace) -> None:
    long_answer = "x" * 1000
    model = ScriptedProvider([calls((FINISH, {"answer": long_answer, "terms": []}))])
    made = run_agent(AGENTS["explorer"], "Say x.", model, default_registry(), workspace)

    shortened = run(workspace, "run", "show", made.id)[1]
    full = run(workspace, "run", "show", made.id, "--full")[1]

    assert "more characters; --full shows all" in shortened
    assert "--full shows all" not in full.split("Outcome:")[0]


def test_run_show_reports_an_unknown_run(workspace: Workspace) -> None:
    code, output = run(workspace, "run", "show", "r-0000000000")

    assert code == 1
    assert "no run 'r-0000000000'" in output


def test_run_list_and_show_report_a_run_file_that_cannot_be_read(workspace: Workspace) -> None:
    workspace.runs_dir.mkdir(parents=True, exist_ok=True)
    (workspace.runs_dir / "r-0123456789.json").write_text("not a run", encoding="utf-8")

    listed = run(workspace, "run", "list")
    shown = run(workspace, "run", "show", "r-0123456789")

    # Both stop at the file, name it, and print nothing else.
    for code, output in (listed, shown):
        assert code == 1
        assert output.startswith("Error: ")
        assert "r-0123456789.json is not a valid run file:\n" in output


# ----- agent run --------------------------------------------------------------------


def test_agent_run_prints_each_step_and_the_result(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "novel"})),
            calls((FINISH, {"answer": "Novel is a kind of Book.", "terms": [NS + "Novel"]})),
        ]
    )
    # The command would reach Claude; here it gets the scripted model instead.
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", lambda _config, *, report: model)

    code, output = run(workspace, "agent", "run", "explorer", "Which kinds of Book are there?")

    assert code == 0
    lines = output.splitlines()
    # Before anything is sent, it says where the data goes.
    assert lines[0] == "Running explorer with model 'claude' (claude-opus-5-5, at Anthropic)."
    assert '  1  search_entities {"ontology": "library", "text": "novel"}  ok' in lines
    assert "Finished." in lines
    assert "answer: Novel is a kind of Book." in lines
    assert f"  - {NS}Novel" in lines
    # It says exactly how to read the run again, workspace included.
    assert lines[-1].startswith("To read it again: semantic-agent run show r-")
    assert lines[-1].endswith(f"--project {workspace.root}")


def test_agent_run_exits_with_1_when_the_agent_did_not_finish(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedProvider([calls((GIVE_UP, {"reason": "Nothing about prices."}))])
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", lambda _config, *, report: model)

    code, output = run(workspace, "agent", "run", "explorer", "What do pizzas cost?")

    assert code == 1
    assert "Ended: gave up. Nothing about prices." in output


def test_agent_run_uses_the_limits_given(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    search = calls(("search_entities", {"ontology": "library", "text": "book"}))
    model = ScriptedProvider([search] * 5)
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", lambda _config, *, report: model)

    code, output = run(workspace, "agent", "run", "explorer", "Loop.", "--max-steps", "2")

    assert code == 1
    assert "Ended: step limit. the run used all 2 steps" in output


def test_agent_run_refuses_what_cannot_run(workspace: Workspace) -> None:
    code, output = run(workspace, "agent", "run", "matcher", "Match them.")
    assert code == 1
    assert "cannot run yet; it waits for these tools" in output

    code, output = run(workspace, "agent", "run", "explorer", "Hi.", "--model", "local")
    assert code == 1
    assert "no model named 'local'" in output
