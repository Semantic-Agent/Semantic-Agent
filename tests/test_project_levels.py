"""Tests for the levels a project sets: the table ``[levels]`` of its settings.

A tool's level is built in, by what the tool touches (``tools/levels.py``;
``tests/test_tool_levels.py``). A project can make it stricter::

    [levels]
    write_block = "ask"      # the user is asked before a block is written
    sync_memory = "never"    # the assistant cannot bring the memory up to date

These tests go through what follows from such a table: the levels
themselves, what is refused in the settings file, what an assistant meets
when it calls such a tool, what the MCP server offers, what the commands
``tool list``, ``tool show`` and ``config`` print, and what the assistant
of a chat is told at the start.
"""

from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from mcp import Client
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.blocks import BlockStore
from semantic_agent.cli import app
from semantic_agent.mcp_server import build_server
from semantic_agent.system import system_config_path
from semantic_agent.tools import Question, Tool, ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, Mode, changed_by_project, level_of
from semantic_agent.workspace import ManifestError, Workspace, create_manifest, write_manifest

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
:Novel a owl:Class .
"""

# The manifest of the test project, without any level set.
LIBRARY = '[ontologies.library]\nsource = "library.ttl"\n'

# What the tests write most often: one tool that asks, one that is never run.
STRICTER = '\n[levels]\nwrite_block = "ask"\nsync_memory = "never"\n'


def a_project(folder: Path, levels: str = STRICTER) -> Workspace:
    """Make a project with the library ontology, and ``levels`` at the end of its manifest."""

    (folder / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(folder, LIBRARY + levels)
    return Workspace.load(folder)


def tool(name: str) -> Tool:
    """Return the tool of that name, which must exist."""

    found = default_registry().find(name)
    assert found is not None
    return found


def levels_of(name: str, set_by_project: dict[str, str]) -> list[str]:
    """The level of a tool in manual, auto and -p mode, in a project with that table."""

    return [level_of(tool(name), mode, set_by_project) for mode in MODES]


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


# ----- the levels -------------------------------------------------------------------


def test_a_free_tool_that_the_project_makes_ask_is_asked_for_and_not_run_in_p_mode() -> None:
    assert levels_of("write_block", {}) == ["free", "free", "free"]

    assert levels_of("write_block", {"write_block": "ask"}) == ["ask", "ask", "never"]


def test_a_tool_that_the_project_makes_never_is_never_run_in_any_mode() -> None:
    assert levels_of("write_block", {"write_block": "never"}) == ["never", "never", "never"]
    # A tool that asks by build can be taken from the assistant too.
    assert levels_of("verify_block", {"verify_block": "never"}) == ["never", "never", "never"]


def test_ask_on_a_tool_that_asks_already_changes_auto_mode_only() -> None:
    # Built: ask, judge, never. "ask" is stricter than "judge": the user
    # decides, not the assistant.
    assert levels_of("verify_block", {}) == ["ask", "judge", "never"]

    assert levels_of("verify_block", {"verify_block": "ask"}) == ["ask", "ask", "never"]


def test_a_tool_the_project_does_not_name_keeps_its_level() -> None:
    table = {"write_block": "never"}

    assert levels_of("revise_block", table) == ["free", "free", "free"]
    assert levels_of("accept_proposal", table) == ["ask", "judge", "never"]


def test_no_table_can_make_a_tool_looser_than_it_is_built() -> None:
    # Whatever the table says, and for every tool: the level with the table
    # is the built-in one or a stricter one.
    from_loose_to_strict = ["free", "judge", "ask", "never"]
    for each in default_registry().all():
        for wanted in ("ask", "never"):
            for mode in MODES:
                built_in = level_of(each, mode)
                with_table = level_of(each, mode, {each.name: wanted})
                assert from_loose_to_strict.index(with_table) >= from_loose_to_strict.index(
                    built_in
                ), f"{each.name} = {wanted} in {mode} mode"


def test_it_can_be_told_which_levels_a_project_changed() -> None:
    table = {"verify_block": "ask"}

    changed = [changed_by_project(tool("verify_block"), mode, table) for mode in MODES]

    assert changed == [False, True, False]
    assert not changed_by_project(tool("write_block"), "manual", table)
    assert not changed_by_project(tool("write_block"), "manual", None)


# ----- the settings file ------------------------------------------------------------


def test_the_table_is_read_from_the_projects_settings(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    assert workspace.config.levels == {"write_block": "ask", "sync_memory": "never"}


def test_the_starter_manifest_shows_the_table_as_an_example_that_can_be_switched_on(
    tmp_path: Path,
) -> None:
    manifest = create_manifest(tmp_path)
    text = manifest.read_text(encoding="utf-8")

    # As written, the example is a comment: a new project changes no level.
    assert '# [levels]\n# write_block = "ask" ' in text
    assert Workspace.load(tmp_path).config.levels == {}
    # With the "# " taken away from its three lines it is the table.
    for line in ("[levels]", 'write_block = "ask" ', 'sync_memory = "never" '):
        assert text.count("# " + line) == 1
        text = text.replace("# " + line, line)
    manifest.write_text(text, encoding="utf-8")
    assert Workspace.load(tmp_path).config.levels == {
        "write_block": "ask",
        "sync_memory": "never",
    }


def test_a_project_without_the_table_changes_nothing(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, levels="")

    assert workspace.config.levels == {}


def test_a_looser_level_is_refused_and_the_message_says_what_can_be_written(
    tmp_path: Path,
) -> None:
    with pytest.raises(ManifestError) as refused:
        a_project(tmp_path, levels='\n[levels]\nverify_block = "free"\nshow_block = "judge"\n')

    message = str(refused.value)
    assert 'levels.verify_block: a level can only be made stricter: write "ask" or "never"' in (
        message
    )
    assert 'levels.show_block: a level can only be made stricter: write "ask" or "never"' in (
        message
    )


def test_a_name_that_is_no_tool_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ManifestError) as refused:
        a_project(tmp_path, levels='\n[levels]\nwrite_blok = "ask"\n')

    assert (
        "levels.write_blok: there is no tool called 'write_blok'; see 'semantic-agent tool list'"
    ) in str(refused.value)


def test_no_command_runs_in_a_project_whose_table_is_wrong(tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, LIBRARY + '\n[levels]\nwrite_block = "free"\n')

    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "levels.write_block: a level can only be made stricter" in result.output


def test_the_system_settings_file_cannot_set_a_level(tmp_path: Path) -> None:
    # Only a project has the table: in the system settings it is an unknown one.
    system_config_path().parent.mkdir(parents=True, exist_ok=True)
    system_config_path().write_text('[levels]\nwrite_block = "ask"\n', encoding="utf-8")
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, LIBRARY)

    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "levels" in result.output


# ----- what an assistant meets --------------------------------------------------------


def in_a_chat(workspace: Workspace, user: User | None = None) -> ToolContext:
    """The context of a tool that the assistant of a chat calls, in manual mode."""

    return ToolContext(
        workspace=workspace,
        caller="assistant",
        mode="manual",
        ask=user.ask if user is not None else None,
    )


# What the assistant gives when it writes down something about books.
A_NOTE: dict[str, object] = {
    "ontology": "library",
    "about": ["Book", "Novel"],
    "text": "A Book has exactly one ISBN in this ontology.",
}


def test_the_user_is_shown_the_tool_and_what_the_assistant_gave_and_a_yes_runs_it(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    user = User("yes")

    result = default_registry().run(in_a_chat(workspace, user), "write_block", A_NOTE)

    assert result.ok
    (question,) = user.asked
    # The arguments stand in the order the tool declares them, each in full.
    assert question.shown == (
        "write_block\n"
        "  text: A Book has exactly one ISBN in this ontology.\n"
        "  ontology: library\n"
        "  about: Book, Novel"
    )
    assert question.line == "The assistant asks to run write_block."
    # The block was written.
    assert len(BlockStore(workspace.blocks_dir).all()) == 1


def test_an_argument_of_several_lines_has_its_other_lines_indented_under_it(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    user = User("no")
    statements = ':Book a owl:Class ;\n    rdfs:label "Book" .'

    default_registry().run(
        in_a_chat(workspace, user),
        "write_block",
        {"statements": statements, "ontology": "library"},
    )

    assert user.asked[0].shown == (
        "write_block\n"
        "  statements: :Book a owl:Class ;\n"
        '          rdfs:label "Book" .\n'
        "  ontology: library"
    )


def test_a_tool_called_without_arguments_is_shown_by_its_name_alone(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, levels='\n[levels]\nlist_blocks = "ask"\n')
    user = User("yes")

    result = default_registry().run(in_a_chat(workspace, user), "list_blocks", {})

    assert result.ok
    assert user.asked[0].shown == "list_blocks"


def test_after_a_no_the_tool_is_not_run_and_the_model_is_told(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    result = default_registry().run(in_a_chat(workspace, User("n")), "write_block", A_NOTE)

    assert result == ToolResult(ok=False, text="The user said no: write_block was not run.")
    assert BlockStore(workspace.blocks_dir).all() == []


def test_other_words_of_the_user_go_to_the_model_and_the_tools_name_keeps_its_small_letter(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)

    result = default_registry().run(
        in_a_chat(workspace, User("say it shorter")), "write_block", A_NOTE
    )

    assert result == ToolResult(
        ok=False,
        text='The user did not say yes, and wrote: "say it shorter". write_block was not run.',
    )


def test_enter_alone_decides_nothing(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    result = default_registry().run(in_a_chat(workspace, User("")), "write_block", A_NOTE)

    assert result == ToolResult(ok=False, text="The user did not decide: write_block was not run.")


def test_wrong_arguments_are_answered_before_the_user_is_asked(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    user = User()

    result = default_registry().run(in_a_chat(workspace, user), "write_block", {"text": 5})

    assert not result.ok
    assert result.text.startswith("the arguments of 'write_block' are not right:")
    assert user.asked == []


def test_a_tool_that_asks_by_build_keeps_its_own_question(tmp_path: Path) -> None:
    # verify_block is judged in auto mode as built, and asked for in this project.
    workspace = a_project(tmp_path, levels='\n[levels]\nverify_block = "ask"\n')
    default_registry().run_for_a_person(ToolContext(workspace=workspace), "write_block", A_NOTE)
    (block,) = BlockStore(workspace.blocks_dir).all()
    user = User("no")
    in_auto_mode = replace(in_a_chat(workspace, user), mode="auto")

    result = default_registry().run(in_auto_mode, "verify_block", {"block": block.id})

    # The question written for the tool, not the general one.
    (question,) = user.asked
    assert question.line.startswith(f"The assistant asks to verify {block.id}@")
    assert result.text.startswith(f"The user said no: {block.id}@")
    assert result.text.endswith("was not verified, and is still working material.")


def test_a_tool_that_the_project_makes_never_is_refused_in_a_chat(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    user = User()

    result = default_registry().run(in_a_chat(workspace, user), "sync_memory", {})

    assert result == ToolResult(
        ok=False,
        text=(
            "sync_memory is not run in this project: its settings say never. "
            "The user can do it with 'semantic-agent memory sync'"
        ),
    )
    assert user.asked == []


def test_the_refusal_names_no_command_where_the_tool_has_none(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, levels='\n[levels]\nshow_cost = "never"\n')

    result = default_registry().run(in_a_chat(workspace), "show_cost", {})

    assert result == ToolResult(
        ok=False, text="show_cost is not run in this project: its settings say never."
    )


def test_in_p_mode_a_tool_that_would_ask_is_not_run(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    context = ToolContext(workspace=workspace, caller="assistant", mode="-p")

    result = default_registry().run(context, "write_block", A_NOTE)

    # The sentence of the -p mode, as for a tool that asks by build.
    assert result == ToolResult(
        ok=False,
        text=(
            "write_block is not run in -p mode: nobody is there to ask. "
            "A person can do it with 'semantic-agent block write'"
        ),
    )
    assert BlockStore(workspace.blocks_dir).all() == []


def test_in_a_specialists_run_a_tool_that_would_ask_is_not_run(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    # What a specialist's run and the MCP server hand their tools.
    context = ToolContext(workspace=workspace, caller="explorer", mode="-p", treated_like_p=True)

    result = default_registry().run(context, "write_block", A_NOTE)

    assert result == ToolResult(
        ok=False,
        text=(
            "write_block is not run here: user is not in the loop to authorize. "
            "User can do it with 'semantic-agent block write'"
        ),
    )


def test_a_person_is_not_held_back_by_the_table(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, levels='\n[levels]\nwrite_block = "never"\n')
    user = User()
    context = replace(in_a_chat(workspace, user), caller="")

    result = default_registry().run_for_a_person(context, "write_block", A_NOTE)

    assert result.ok
    assert user.asked == []


def test_the_command_of_a_tool_that_is_never_run_still_works_for_a_person(tmp_path: Path) -> None:
    a_project(tmp_path, levels='\n[levels]\nlist_blocks = "never"\n')

    result = runner.invoke(app, ["block", "list", "--project", str(tmp_path)])

    assert result.exit_code == 0


def test_a_tool_run_by_hand_is_not_held_back_either(tmp_path: Path) -> None:
    # 'tool run' runs a tool as a model would get it, in no mode.
    a_project(tmp_path, levels='\n[levels]\nlist_blocks = "never"\n')

    result = runner.invoke(app, ["tool", "run", "list_blocks", "--project", str(tmp_path)])

    assert result.exit_code == 0


# ----- the MCP server ---------------------------------------------------------------


def test_a_chat_program_is_not_offered_what_the_project_made_stricter(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    async def scenario() -> tuple[list[str], bool, str]:
        async with Client(build_server(workspace)) as client:
            listed = await client.list_tools()
            called = await client.call_tool("write_block", A_NOTE)
            text = "\n".join(part.text for part in called.content)  # type: ignore[union-attr]
            return [each.name for each in listed.tools], called.is_error, text

    names, is_error, text = anyio.run(scenario)

    # Neither the tool that would ask nor the one that is never run.
    assert "write_block" not in names
    assert "sync_memory" not in names
    assert "revise_block" in names
    # A call to one is a call to a tool that is not there.
    assert is_error
    assert text.startswith("there is no tool called 'write_block'.")


# ----- what the commands print ------------------------------------------------------


def row_of(output: str, name: str) -> list[str]:
    """The words of the line of ``tool list`` that begins with the tool's name."""

    line = next(line for line in output.splitlines() if line.startswith(name + " "))
    return line.split()


def test_tool_list_shows_the_projects_levels_and_marks_what_it_changed(tmp_path: Path) -> None:
    a_project(tmp_path, levels=STRICTER + 'verify_block = "ask"\n')

    result = runner.invoke(app, ["tool", "list", "--project", str(tmp_path)])

    assert result.exit_code == 0
    # tool, group, effect, the two words of the command, then the three levels.
    assert row_of(result.output, "write_block")[5:8] == ["ask*", "ask*", "never*"]
    assert row_of(result.output, "sync_memory")[5:8] == ["never*", "never*", "never*"]
    assert row_of(result.output, "verify_block")[5:8] == ["ask", "ask*", "never"]
    assert row_of(result.output, "revise_block")[5:8] == ["free", "free", "free"]
    # Under the table, after an empty line: what the mark means.
    assert result.output.endswith("\n\n* made stricter by this project's settings\n")


def test_tool_list_takes_the_project_of_the_folder_it_is_run_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_project(tmp_path)
    (tmp_path / "notes").mkdir()
    monkeypatch.chdir(tmp_path / "notes")  # a folder inside the project

    result = runner.invoke(app, ["tool", "list"])

    assert row_of(result.output, "write_block")[5:8] == ["ask*", "ask*", "never*"]


def test_tool_list_in_a_project_that_changes_nothing_has_no_mark(tmp_path: Path) -> None:
    a_project(tmp_path, levels="")

    result = runner.invoke(app, ["tool", "list", "--project", str(tmp_path)])

    assert row_of(result.output, "write_block")[5:8] == ["free", "free", "free"]
    assert "*" not in result.output


def test_tool_list_outside_any_project_shows_what_is_built_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # an empty folder: no project here or above

    result = runner.invoke(app, ["tool", "list"])

    assert result.exit_code == 0
    assert row_of(result.output, "write_block")[5:8] == ["free", "free", "free"]
    assert "made stricter" not in result.output


def test_tool_show_says_what_the_project_changed_and_what_is_built_in(tmp_path: Path) -> None:
    a_project(tmp_path)

    result = runner.invoke(app, ["tool", "show", "write_block", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert (
        "Levels: manual ask, auto ask, -p never  "
        "(made stricter by this project's settings; built in: free, free, free)\n"
    ) in result.output


def test_tool_show_of_a_tool_the_project_left_alone_is_as_built(tmp_path: Path) -> None:
    a_project(tmp_path)

    result = runner.invoke(app, ["tool", "show", "revise_block", "--project", str(tmp_path)])

    assert "Levels: manual free, auto free, -p free\n" in result.output


def test_tool_list_and_tool_show_stop_in_a_project_whose_settings_cannot_be_read(
    tmp_path: Path,
) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, LIBRARY + '\n[levels]\nwrite_blok = "ask"\n')

    listed = runner.invoke(app, ["tool", "list", "--project", str(tmp_path)])
    shown = runner.invoke(app, ["tool", "show", "write_block", "--project", str(tmp_path)])

    for result in (listed, shown):
        assert result.exit_code == 1
        assert "levels.write_blok: there is no tool called 'write_blok'" in result.output


def test_config_lists_the_levels_in_a_group_of_their_own(tmp_path: Path) -> None:
    a_project(tmp_path)

    result = runner.invoke(app, ["config", "--project", str(tmp_path)])

    assert result.exit_code == 0
    # The last group, after "Agents": the tool, its level, and where it is set.
    levels = result.output[result.output.index("\nLevels\n") :].splitlines()
    assert [line.split() for line in levels[2:]] == [
        ["write_block", "ask", "project"],
        ["sync_memory", "never", "project"],
    ]


def test_config_has_no_such_group_where_the_project_sets_no_level(tmp_path: Path) -> None:
    a_project(tmp_path, levels="")

    result = runner.invoke(app, ["config", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "Levels" not in result.output


def test_the_assistant_is_given_the_same_listing_by_show_config(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    result = default_registry().run(ToolContext(workspace=workspace), "show_config", {})

    assert "\nLevels\n  write_block " in result.text


# ----- what the assistant of a chat is told -----------------------------------------


class Person:
    """Stands in for the terminal: keeps what is shown, answers questions from a list."""

    def __init__(self, answers: list[str] = ()) -> None:  # type: ignore[assignment]
        self.answers = list(answers)
        self.shown: list[str] = []
        self.questions: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, question: str) -> str:
        self.questions.append(question)
        return self.answers.pop(0) if self.answers else ""


def start_chat(
    workspace: Workspace, model: ScriptedProvider, person: Person, *, mode: Mode = "manual"
) -> ChatSession:
    return ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
        mode=mode,
    )


ASKED_BEFORE = (
    "In this project the user is asked before each of these tools is run: "
    "write_block, revise_block."
)
NOT_RUN_HERE = "These are not run for you here: sync_memory."


def test_the_assistant_is_told_at_the_start_which_of_its_tools_are_stricter_here(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path, levels=STRICTER + 'revise_block = "ask"\n')
    model = ScriptedProvider([says("Hello."), says("Yes.")])
    chat = start_chat(workspace, model, Person())

    chat.handle("Hello.")
    chat.handle("Are you there?")

    # In front of the first message, after the briefing on the project;
    # the tools in the order the assistant has them.
    first = model.sent[0].text
    assert f"\n\n{ASKED_BEFORE} {NOT_RUN_HERE}\n\n" in first
    assert first.endswith("Hello.")
    # Said once, not with every message.
    assert model.sent[1].text == "Are you there?"


def test_only_the_sentence_that_has_something_to_say_is_there(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, levels='\n[levels]\nsync_memory = "never"\n')
    model = ScriptedProvider([says("Hello.")])

    start_chat(workspace, model, Person()).handle("Hello.")

    assert f"\n\n{NOT_RUN_HERE}\n\n" in model.sent[0].text
    assert "the user is asked before" not in model.sent[0].text


def test_a_tool_that_asks_by_build_is_not_named_as_one_the_project_changed(
    tmp_path: Path,
) -> None:
    # verify_block asks in a chat anyway; "ask" changes auto mode only.
    workspace = a_project(tmp_path, levels='\n[levels]\nverify_block = "ask"\n')
    model = ScriptedProvider([says("Hello.")])

    start_chat(workspace, model, Person()).handle("Hello.")

    assert "In this project the user is asked" not in model.sent[0].text
    assert "These are not run for you here" not in model.sent[0].text


def test_in_a_project_that_changes_nothing_the_assistant_is_told_nothing_of_it(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path, levels="")
    model = ScriptedProvider([says("Hello.")])

    start_chat(workspace, model, Person()).handle("Hello.")

    assert "In this project the user is asked" not in model.sent[0].text
    assert "These are not run for you here" not in model.sent[0].text


def test_in_p_mode_the_passage_is_left_out(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    model = ScriptedProvider([says("Done.")])

    start_chat(workspace, model, Person(), mode="-p").handle("Write a note about books.")

    assert "In this project the user is asked" not in model.sent[0].text
    assert "These are not run for you here" not in model.sent[0].text


def test_in_a_chat_the_user_is_asked_and_the_block_is_written_after_a_yes(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    model = ScriptedProvider([calls(("write_block", A_NOTE)), says("It is written down.")])
    person = Person(answers=["yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("Write down what you know about books.")

    # The user was shown the tool and what the assistant gave, and asked once.
    assert (
        "write_block\n"
        "  text: A Book has exactly one ISBN in this ontology.\n"
        "  ontology: library\n"
        "  about: Book, Novel"
    ) in person.shown
    assert person.questions == [
        "The assistant asks to run write_block. [y]es / [n]o, or type what you want instead: "
    ]
    assert len(BlockStore(workspace.blocks_dir).all()) == 1


def test_in_a_chat_a_no_leaves_nothing_written_and_the_assistant_reads_it(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    model = ScriptedProvider([calls(("write_block", A_NOTE)), says("Then I leave it.")])
    chat = start_chat(workspace, model, Person(answers=["no"]))

    chat.handle("Write down what you know about books.")

    assert BlockStore(workspace.blocks_dir).all() == []
    # The second request to the model carries the answer to its call.
    (answer,) = model.sent[1].answers
    assert answer.text == "The user said no: write_block was not run."


def test_save_in_a_chat_leaves_the_table_as_it_is(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    chat = start_chat(workspace, ScriptedProvider([]), Person())

    chat.handle("/steps 12")
    chat.handle("/save project")

    again = Workspace.load(workspace.root)
    assert again.settings.agents.max_steps == 12
    assert again.config.levels == {"write_block": "ask", "sync_memory": "never"}
