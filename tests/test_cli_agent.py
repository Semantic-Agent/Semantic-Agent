"""Tests for the ``semantic-agent agent ...`` and ``semantic-agent run ...`` commands.

The runs these tests read are made with the scripted model, so no real
model is needed. What the loop does is tested in ``test_agents.py``; these
tests are about what the commands print.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.agents import AGENTS, FINISH, GIVE_UP, RunStore, run_agent
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.cli import app
from semantic_agent.tools import (
    Arguments,
    Question,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    default_registry,
)
from semantic_agent.tools.levels import MODES, level_of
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
    assert "ready" in next(line for line in lines if line.startswith("matcher"))
    # The placer's tools are there, and the agent itself is not written yet.
    assert "not built yet" in next(line for line in lines if line.startswith("placer"))
    assert "waits for" in next(line for line in lines if line.startswith("builder"))


def test_agent_show_prints_what_the_model_is_told(workspace: Workspace) -> None:
    code, output = run(workspace, "agent", "show", "placer", "--briefing")

    assert code == 0
    # Its tools are all built, and the agent itself is not: a line says so.
    assert "(not built yet)" not in output
    assert "  find_candidate_superclasses" in output
    assert (
        "It is not built yet: its tools are there; what it hands in, and the check of "
        "that, are not written."
    ) in output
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
    assert f"-> ok: 1.00  class  Novel  <{NS}Novel>" in shown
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
    # An agent that waits for tools, and one whose tools are there and
    # which is not written itself.
    code, output = run(workspace, "agent", "run", "builder", "Build it.")
    assert code == 1
    assert "cannot run yet; it waits for these tools" in output
    code, output = run(workspace, "agent", "run", "placer", "Place it.")
    assert code == 1
    assert "agent 'placer' cannot run yet. It is not built yet" in output

    code, output = run(workspace, "agent", "run", "explorer", "Hi.", "--model", "local")
    assert code == 1
    assert "no model named 'local'" in output


# ----- the tools: list_agents, show_agent, run_agent ----------------------------------------
#
# The three tools say what the three commands say: the texts are written
# once (``agents/describe.py``). ``run_agent`` costs something, so for a
# model it is run only after the user's yes.

GOAL = "Which kinds of Book are there?"

# A specialist's run of two steps: it looks something up, then hands in its result.
A_RUN_THAT_FINISHES = [
    calls(("search_entities", {"ontology": "library", "text": "novel"})),
    calls((FINISH, {"answer": "Novel is a kind of Book.", "terms": [NS + "Novel"]})),
]


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []
        self.shown: list[str] = []  # the lines a tool showed while it worked

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def in_a_chat(workspace: Workspace, user: User) -> ToolContext:
    """The context of a tool that the assistant calls in a chat with this user."""

    return ToolContext(workspace=workspace, mode="manual", ask=user.ask, show=user.shown.append)


def the_specialists_model_is(monkeypatch: pytest.MonkeyPatch, model: object) -> None:
    """Let ``run_agent`` reach this model in place of a real one."""

    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for", lambda _config, *, report: model
    )


def test_list_agents_gives_what_agent_list_prints(workspace: Workspace) -> None:
    typed = runner.invoke(app, ["agent", "list"])

    for_a_model = default_registry().run(ToolContext(workspace=workspace), "list_agents", {})

    assert for_a_model == ToolResult(ok=True, text=typed.output.rstrip("\n"))


def test_show_agent_gives_what_agent_show_prints(workspace: Workspace) -> None:
    context = ToolContext(workspace=workspace)
    _code, plain = run(workspace, "agent", "show", "explorer")
    _code, with_briefing = run(workspace, "agent", "show", "explorer", "--briefing")

    without = default_registry().run(context, "show_agent", {"agent": "explorer"})
    with_it = default_registry().run(context, "show_agent", {"agent": "explorer", "briefing": True})
    unknown = default_registry().run(context, "show_agent", {"agent": "poet"})

    assert without == ToolResult(ok=True, text=plain.rstrip("\n"))
    assert "Briefing on the workspace" in with_it.text
    assert with_it.text.splitlines()[0] == with_briefing.splitlines()[0]
    assert not unknown.ok
    assert unknown.text.startswith("there is no agent called 'poet'; agents: ")


def test_the_two_tools_that_look_at_the_agents_are_free_and_the_assistants_alone() -> None:
    for name in ("list_agents", "show_agent"):
        tool = default_registry().find(name)
        assert tool is not None
        assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
        assert [agent.name for agent in AGENTS.values() if name in agent.tools] == ["assistant"]
    # The one that runs a specialist is the assistant's alone too.
    assert [agent.name for agent in AGENTS.values() if "run_agent" in agent.tools] == ["assistant"]


def test_the_assistant_runs_a_specialist_only_after_the_users_yes(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_specialists_model_is(monkeypatch, ScriptedProvider(list(A_RUN_THAT_FINISHES)))
    user = User("yes")

    result = default_registry().run(
        in_a_chat(workspace, user), "run_agent", {"agent": "explorer", "goal": GOAL}
    )

    # The user was shown the goal whole, and asked with the model and the
    # limits of the settings: they say yes to a cost.
    (question,) = user.asked
    assert question.shown == GOAL
    assert question.line == (
        "The assistant asks to run the agent 'explorer' with the model 'claude' "
        "(claude-opus-5-5, at Anthropic): up to 24 steps and 600 seconds."
    )
    # While the specialist worked, its steps were shown as `agent run` prints them.
    assert user.shown[:3] == [
        "Running explorer with model 'claude' (claude-opus-5-5, at Anthropic).",
        "",
        '  1  search_entities {"ontology": "library", "text": "novel"}  ok',
    ]
    assert user.shown[3].startswith('  2  finish {"answer": "Novel is a kind of Book."')
    assert user.shown[4:] == [""]
    # The assistant reads how the run ended, and how to read it again: with a tool.
    (kept,) = RunStore(workspace.runs_dir).all()
    assert result.ok
    assert result.text.splitlines() == [
        "Finished.",
        "answer: Novel is a kind of Book.",
        "terms:",
        f"  - {NS}Novel",
        "",
        f"Run {kept.id}: 2 steps; tokens: 0 in (0 of them cached), 0 out.",
        f"To read it again: show_run with run {kept.id}",
    ]
    assert kept.agent == "explorer"


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: the agent 'explorer' was not run."),
        ("", "The user did not decide: the agent 'explorer' was not run."),
        (
            "ask me again tomorrow",
            'The user did not say yes, and wrote: "ask me again tomorrow". '
            "The agent 'explorer' was not run.",
        ),
    ],
)
def test_without_a_yes_no_specialist_is_run_and_the_assistant_is_told(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, answer: str, told: str
) -> None:
    model = ScriptedProvider(list(A_RUN_THAT_FINISHES))
    the_specialists_model_is(monkeypatch, model)

    result = default_registry().run(
        in_a_chat(workspace, User(answer)), "run_agent", {"agent": "explorer", "goal": GOAL}
    )

    assert result == ToolResult(ok=False, text=told)
    # Nothing was sent to a model, and no run was kept.
    assert model.sent == []
    assert RunStore(workspace.runs_dir).all() == []


def test_the_assistant_may_name_the_model_and_the_limits_and_the_user_sees_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n'
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n',
    )
    workspace = Workspace.load(tmp_path)
    search = calls(("search_entities", {"ontology": "library", "text": "book"}))
    the_specialists_model_is(monkeypatch, ScriptedProvider([search] * 5))
    user = User("yes")
    context = in_a_chat(workspace, user)

    # Several models (the two of the manifest, and the two programs that are
    # always there), and none is the usual one: a model is told its argument.
    unnamed = default_registry().run(context, "run_agent", {"agent": "explorer", "goal": GOAL})
    assert unnamed == ToolResult(
        ok=False,
        text=(
            "there are several models; choose one with the argument model, "
            "or the user sets model in [agents]: claude, claude-code, codex, local"
        ),
    )
    assert user.asked == []

    result = default_registry().run(
        context,
        "run_agent",
        {"agent": "explorer", "goal": GOAL, "model": "local", "max_steps": 2, "max_seconds": 90},
    )

    (question,) = user.asked
    assert question.line == (
        "The assistant asks to run the agent 'explorer' with the model 'local' "
        "(qwen, at http://localhost:8000/v1): up to 2 steps and 90 seconds."
    )
    # The run was carried out, so the call is in order; the text says how it ended.
    assert result.ok
    assert result.text.startswith("Ended: step limit. the run used all 2 steps")


def test_a_specialist_that_gives_up_is_a_run_that_was_carried_out(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    gives_up = ScriptedProvider([calls((GIVE_UP, {"reason": "Nothing about prices."}))])
    the_specialists_model_is(monkeypatch, gives_up)

    result = default_registry().run(
        in_a_chat(workspace, User("yes")),
        "run_agent",
        {"agent": "explorer", "goal": "What do pizzas cost?"},
    )

    assert result.ok
    assert result.text.startswith("Ended: gave up. Nothing about prices.")


def test_what_cannot_be_run_is_refused_before_the_user_is_asked(workspace: Workspace) -> None:
    user = User()  # any question would find no answer, and fail the test
    context = in_a_chat(workspace, user)

    def refusal(**arguments: object) -> str:
        result = default_registry().run(context, "run_agent", {"goal": GOAL, **arguments})
        assert not result.ok
        return result.text

    # The agent of a chat: a model is told that it is that agent itself.
    assert refusal(agent="assistant") == (
        "'assistant' is the agent of a chat, which you are; name a specialist, see list_agents"
    )
    assert "cannot run yet; it waits for these tools" in refusal(agent="builder")
    assert "agent 'placer' cannot run yet. It is not built yet" in refusal(agent="placer")
    assert refusal(agent="poet").startswith("there is no agent called 'poet'")
    assert "no model named 'local'" in refusal(agent="explorer", model="local")
    assert user.asked == []


def test_where_nobody_can_be_asked_no_specialist_is_run_for_a_model(workspace: Workspace) -> None:
    context = ToolContext(workspace=workspace, mode="-p")

    result = default_registry().run(context, "run_agent", {"agent": "explorer", "goal": GOAL})

    assert result.text == (
        "run_agent is not run in -p mode: nobody is there to ask. "
        "A person can do it with 'semantic-agent agent run'"
    )


def test_tool_run_shows_the_specialists_steps_and_then_what_a_model_would_get(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_specialists_model_is(monkeypatch, ScriptedProvider(list(A_RUN_THAT_FINISHES)))

    code, output = run(workspace, "tool", "run", "run_agent", "agent=explorer", f"goal={GOAL}")

    # `tool run` runs a tool as a model would, without a mode: no question
    # is put.
    assert code == 0
    lines = output.splitlines()
    # First what the tool shows while it works, as `agent run` prints it:
    # which model, and each step. A run can take minutes.
    assert lines[0].startswith("Running explorer with model ")
    first_step = next(n for n, line in enumerate(lines) if line.startswith("  1  search_entities "))
    # Then the text a model reads, which holds no step.
    finished = lines.index("Finished.")
    assert first_step < finished
    assert "answer: Novel is a kind of Book." in lines[finished:]
    assert not any(line.startswith("  1  ") for line in lines[finished:])
    assert lines[-1].startswith("To read it again: show_run with run r-")


class StoppedByThePerson:
    """A model whose person presses Ctrl-C while it is asked."""

    model = "scripted"

    def start(self, *_arguments: object, **_named: object) -> "StoppedByThePerson":
        return self

    def send(self, *_arguments: object, **_named: object) -> None:
        raise KeyboardInterrupt


def test_in_a_chat_the_specialists_steps_are_shown_and_ctrl_c_stops_both(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[str] = []
    questions: list[str] = []

    def ask(question: str) -> str:
        questions.append(question)
        return "yes"

    def a_chat_whose_assistant_runs_the_explorer() -> ChatSession:
        assistant = ScriptedProvider(
            [calls(("run_agent", {"agent": "explorer", "goal": GOAL})), says("There is Novel.")]
        )
        return ChatSession(
            workspace,
            AGENTS["assistant"],
            default_registry(),
            ChatIO(show=shown.append, ask=ask),
            person="ann",
            make_provider=lambda _config: assistant,
        )

    # First the specialist finishes. Its steps appear in the chat as they
    # happen, after the question and before the line about the call.
    the_specialists_model_is(monkeypatch, ScriptedProvider(list(A_RUN_THAT_FINISHES)))
    a_chat_whose_assistant_runs_the_explorer().handle("Ask the explorer.")

    assert questions[0].startswith("The assistant asks to run the agent 'explorer' with the model")
    assert GOAL in shown  # the goal, whole, above the question
    step = '  1  search_entities {"ontology": "library", "text": "novel"}  ok'
    call_line = next(line for line in shown if "· run_agent" in line)
    assert shown.index(step) < shown.index(call_line)
    assert call_line.endswith("ok")
    assert shown[-1] == "There is Novel."

    # Then the person presses Ctrl-C while the specialist works: its run
    # is kept as stopped, and the assistant's turn is stopped too.
    shown.clear()
    the_specialists_model_is(monkeypatch, StoppedByThePerson())
    a_chat_whose_assistant_runs_the_explorer().handle("Ask the explorer.")

    assert shown[-1] == "(Stopped. Type your next message.)"
    outcomes = [kept.outcome for kept in RunStore(workspace.runs_dir).all() if kept.kind != "chat"]
    assert outcomes == ["finished", "stopped"]


# ----- the effort of a run ----------------------------------------------------------


def a_model_that_remembers_how_it_was_asked_for(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> list[object]:
    """Put a scripted model in the place of a real one, and keep the settings it was made with.

    ``where`` names the function that makes the model: the one the command
    uses, or the one the tool uses. Returns the list the settings go into.
    """

    made_with: list[object] = []

    def make(config: object, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return ScriptedProvider(list(A_RUN_THAT_FINISHES))

    monkeypatch.setattr(where, make)
    return made_with


def test_agent_run_takes_an_effort_for_this_run(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.cli_agent.provider_for"
    )

    code, output = run(workspace, "agent", "run", "explorer", GOAL, "--effort", "high")

    assert code == 0
    # It says the effort with the model, before anything is sent ...
    assert output.splitlines()[0] == (
        "Running explorer with model 'claude' (claude-opus-5-5, at Anthropic), effort high."
    )
    # ... and the model is asked with it, in place of the level of its table.
    (config,) = made_with
    assert config.effort == "high"  # type: ignore[attr-defined]
    assert workspace.model(None)[1].effort == "medium"


def test_agent_run_without_an_effort_uses_the_level_of_the_models_table(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.cli_agent.provider_for"
    )

    code, output = run(workspace, "agent", "run", "explorer", GOAL)

    assert code == 0
    assert output.splitlines()[0] == (
        "Running explorer with model 'claude' (claude-opus-5-5, at Anthropic)."
    )
    (config,) = made_with
    assert config.effort == "medium"  # type: ignore[attr-defined]


def test_agent_run_refuses_a_level_the_model_does_not_take(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.cli_agent.provider_for"
    )

    code, output = run(workspace, "agent", "run", "explorer", GOAL, "--effort", "utmost")

    assert code == 1
    assert output == (
        "Error: --effort is one of: low, medium, high, xhigh, max; "
        "'utmost' is not a level of 'claude'\n"
    )
    # Nothing was started.
    assert made_with == []


def test_the_assistant_can_name_an_effort_for_a_specialist(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.agents.providers.provider_for"
    )
    user = User("yes")

    result = default_registry().run(
        in_a_chat(workspace, user),
        "run_agent",
        {"agent": "explorer", "goal": GOAL, "effort": "high"},
    )

    assert result.ok
    # The user says yes to the model and the effort.
    (question,) = user.asked
    assert question.line == (
        "The assistant asks to run the agent 'explorer' with the model 'claude' "
        "(claude-opus-5-5, at Anthropic), effort high: up to 24 steps and 600 seconds."
    )
    assert user.shown[0] == (
        "Running explorer with model 'claude' (claude-opus-5-5, at Anthropic), effort high."
    )
    (config,) = made_with
    assert config.effort == "high"  # type: ignore[attr-defined]


def test_a_level_the_model_does_not_take_is_refused_before_the_user_is_asked(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with = a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.agents.providers.provider_for"
    )
    user = User("yes")

    result = default_registry().run(
        in_a_chat(workspace, user),
        "run_agent",
        {"agent": "explorer", "goal": GOAL, "effort": "utmost"},
    )

    # The model reads the refusal, in the words of its own argument.
    assert not result.ok
    assert result.text == (
        "effort is one of: low, medium, high, xhigh, max; 'utmost' is not a level of 'claude'"
    )
    assert user.asked == []
    assert made_with == []


def test_the_debug_log_says_which_effort_a_run_was_given(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.cli_agent.provider_for"
    )

    run(workspace, "--debug", "agent", "run", "explorer", GOAL, "--effort", "high")

    logs = sorted(
        (workspace.cache_dir / "logs").glob("*.log"), key=lambda file: file.stat().st_mtime_ns
    )
    log = logs[-1].read_text(encoding="utf-8")
    # A step that decides something: it is in the less detailed log.
    assert "the model 'claude' is used with effort high this time, in place of medium" in log


def test_in_a_chat_the_command_takes_the_model_and_the_effort_too(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    made_with = a_model_that_remembers_how_it_was_asked_for(
        monkeypatch, "semantic_agent.cli_agent.provider_for"
    )
    shown: list[str] = []
    chat = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=shown.append, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([]),
        run_command=run_command_in_chat,  # as the terminal's chat has it
    )

    # A terminal command typed after "/", with its options as at the terminal.
    chat.handle(f'/agent run explorer "{GOAL}" --model claude --effort max')

    assert shown[0] == (
        "Running explorer with model 'claude' (claude-opus-5-5, at Anthropic), effort max."
    )
    (config,) = made_with
    assert config.effort == "max"  # type: ignore[attr-defined]
