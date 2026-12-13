"""Tests for the switches: which tools and agents are on in a project, and the profiles.

A project can switch tools and agents off with a file of switches
(``switches.py``)::

    others = "on"

    [tools]
    save_alignment = "off"

    [agents]
    matcher = "off"

and keep several such files as profiles, of which one is in use. These
tests go through what follows: which files hold and how they combine, what
is refused, what an agent is given, what a person can still do, what the
command ``switches`` prints and writes, and what the debug log holds.
"""

from pathlib import Path

import anyio
import pytest
from mcp import Client
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.describe import AgentError
from semantic_agent.agents.loop import FINISH, run_agent
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.cli import app
from semantic_agent.mcp_server import build_server
from semantic_agent.switches import SwitchesError, profiles_of, switches_of
from semantic_agent.system import system_dir
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import ManifestError, Workspace, write_manifest

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
:Novel a owl:Class .
"""

# The manifest of the test project.
LIBRARY = '[ontologies.library]\nsource = "library.ttl"\n'

# What the tests write most often: one tool and one agent off.
TWO_OFF = 'others = "on"\n\n[tools]\nsearch_entities = "off"\n\n[agents]\nexplorer = "off"\n'


def a_project(folder: Path, manifest_end: str = "") -> Workspace:
    """Make a project with the library ontology, and ``manifest_end`` at the end of its manifest."""

    (folder / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(folder, LIBRARY + manifest_end)
    return Workspace.load(folder)


def the_projects_file(workspace: Workspace, text: str = TWO_OFF) -> Path:
    """Write the project's own switches.toml."""

    workspace.switches_file.write_text(text, encoding="utf-8")
    return workspace.switches_file


def the_systems_file(text: str) -> Path:
    """Write the switches.toml of the system workspace, which is a scratch folder in a test."""

    path = system_dir() / "switches.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def a_profile(folder: Path, name: str, text: str) -> Path:
    """Write the profile ``name`` into the workspace ``folder``: a project's or the system's."""

    path = folder / "profiles" / f"{name}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def off(*tools: str, agents: tuple[str, ...] = (), others: str = "on") -> str:
    """The text of a file of switches that turns these tools and agents off."""

    lines = [f'others = "{others}"', "", "[tools]"]
    lines += [f'{name} = "off"' for name in tools]
    lines += ["", "[agents]"]
    lines += [f'{name} = "off"' for name in agents]
    return "\n".join(lines) + "\n"


def run(workspace: Workspace, *arguments: str) -> tuple[int, str]:
    """Run ``semantic-agent <arguments>`` in the project; return exit code and output."""

    result = runner.invoke(app, [*arguments, "--project", str(workspace.root)])
    return result.exit_code, result.output


def line_of(output: str, name: str) -> list[str]:
    """The words of the line of ``switches`` that begins with a tool's or an agent's name."""

    line = next(line for line in output.splitlines() if line.startswith(f"  {name} "))
    return line.split()


# ----- the files, and how they combine ------------------------------------------------


def test_with_no_file_everything_is_on(tmp_path: Path) -> None:
    switches = switches_of(a_project(tmp_path))

    assert switches.files == ()
    assert all(switches.tool_is_on(tool.name) for tool in default_registry().all())
    assert all(switches.agent_is_on(name) for name in AGENTS)


def test_the_projects_file_switches_a_tool_and_an_agent_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace)

    switches = switches_of(workspace)

    assert not switches.tool_is_on("search_entities")
    assert not switches.agent_is_on("explorer")
    assert switches.tool_is_on("describe_entity")
    assert switches.agent_is_on("editor")
    # It can be told which file says so.
    assert switches.where_off("tools", "search_entities") == str(file)


def test_the_line_others_says_what_holds_for_what_the_file_does_not_list(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, 'others = "off"\n\n[tools]\nlist_ontologies = "on"\n')

    switches = switches_of(workspace)

    # Listed, and on.
    assert switches.tool_is_on("list_ontologies")
    # Not listed: as "others" says, for tools and for agents.
    assert not switches.tool_is_on("search_entities")
    assert not switches.agent_is_on("assistant")


def test_a_file_without_the_line_others_leaves_the_rest_on(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, '[tools]\nsearch_entities = "off"\n')

    switches = switches_of(workspace)

    assert not switches.tool_is_on("search_entities")
    assert switches.tool_is_on("describe_entity")


def test_off_in_either_file_is_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    systems = the_systems_file(off("search_entities", "class_tree"))
    projects = the_projects_file(
        workspace, '[tools]\nsearch_entities = "on"\ndescribe_entity = "off"\n'
    )

    switches = switches_of(workspace)

    # The project cannot switch on what the system's file switched off.
    assert not switches.tool_is_on("search_entities")
    assert switches.where_off("tools", "search_entities") == str(systems)
    # Each file can switch off by itself.
    assert not switches.tool_is_on("class_tree")
    assert not switches.tool_is_on("describe_entity")
    assert switches.where_off("tools", "describe_entity") == str(projects)


def test_a_project_that_stands_by_itself_does_not_read_the_systems_file(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, "\n[system]\nsystem_workspace = false\n")
    the_systems_file(off("search_entities"))

    assert switches_of(workspace).tool_is_on("search_entities")


# ----- a line that cannot be ----------------------------------------------------------


def test_a_word_that_is_neither_on_nor_off_refuses_the_file_and_names_the_line(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, '[tools]\nsearch_entities = "maybe"\n')

    with pytest.raises(SwitchesError) as refused:
        switches_of(workspace)

    assert str(refused.value) == (
        f"{file} is not valid:\n"
        "  tools.search_entities: Input should be 'on' or 'off'\n"
        'A switch is written "on" or "off".'
    )


def test_a_key_that_is_not_known_refuses_the_file(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, 'other = "off"\n')

    with pytest.raises(SwitchesError, match="other"):
        switches_of(workspace)


def test_a_file_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, "[tools\n")

    with pytest.raises(SwitchesError, match="is not valid TOML") as refused:
        switches_of(workspace)

    assert str(refused.value).startswith(str(file))


def test_a_name_that_is_no_tool_or_agent_is_passed_over_and_listed(tmp_path: Path) -> None:
    # A file made earlier must still load after a tool was renamed.
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, '[tools]\nan_old_tool = "off"\nsearch_entities = "off"\n')

    code, output = run(workspace, "switches")

    assert code == 0
    assert line_of(output, "search_entities") == ["search_entities", "off", "project"]
    lines = output.splitlines()
    place = lines.index("Not the name of a tool or an agent, and passed over")
    assert lines[place + 1] == f"  an_old_tool  in {file}"


def test_a_project_whose_switches_cannot_be_read_still_runs_your_own_commands(
    tmp_path: Path,
) -> None:
    # Only what gives tools to an agent reads the switches.
    workspace = a_project(tmp_path)
    the_projects_file(workspace, '[tools]\nsearch_entities = "maybe"\n')

    code, _output = run(workspace, "status")

    assert code == 0


# ----- profiles -----------------------------------------------------------------------

USES_MATCHING = '\n[switches]\nprofile = "matching"\n'


def test_a_profile_in_use_takes_the_place_of_the_projects_own_file(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    the_projects_file(workspace, off("search_entities"))
    profile = a_profile(workspace.space, "matching", off("class_tree"))

    switches = switches_of(workspace)

    assert switches.profile == "matching"
    assert switches.profile_named_by == str(workspace.manifest)
    # What the profile says holds; what switches.toml says does not.
    assert not switches.tool_is_on("class_tree")
    assert switches.where_off("tools", "class_tree") == str(profile)
    assert switches.tool_is_on("search_entities")


def test_the_systems_file_holds_beside_a_profile(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    the_systems_file(off("search_entities"))
    a_profile(workspace.space, "matching", off("class_tree"))

    switches = switches_of(workspace)

    assert not switches.tool_is_on("search_entities")
    assert not switches.tool_is_on("class_tree")


def test_a_profile_named_for_one_run_holds_in_place_of_the_manifests(tmp_path: Path) -> None:
    a_project(tmp_path, USES_MATCHING)
    workspace = Workspace.load(tmp_path, profile="reading")
    a_profile(workspace.space, "matching", off("class_tree"))
    a_profile(workspace.space, "reading", off("write_block"))

    switches = switches_of(workspace)

    assert switches.profile == "reading"
    assert switches.profile_named_by == "--profile"
    assert not switches.tool_is_on("write_block")
    assert switches.tool_is_on("class_tree")


def test_a_profile_of_the_system_workspace_can_be_used_by_every_project(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    profile = a_profile(system_dir(), "matching", off("class_tree"))

    switches = switches_of(workspace)

    assert switches.where_off("tools", "class_tree") == str(profile)


def test_with_a_name_in_both_the_projects_profile_is_taken(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    a_profile(system_dir(), "matching", off("class_tree"))
    a_profile(system_dir(), "reading", off("write_block"))
    own = a_profile(workspace.space, "matching", off("search_entities"))

    assert profiles_of(workspace) == {
        "matching": own,
        "reading": system_dir() / "profiles" / "reading.toml",
    }
    switches = switches_of(workspace)
    assert not switches.tool_is_on("search_entities")
    assert switches.tool_is_on("class_tree")


def test_a_profile_that_is_named_and_not_there_is_refused_with_the_names_there_are(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    a_profile(workspace.space, "reading", off("write_block"))

    with pytest.raises(SwitchesError) as refused:
        switches_of(workspace)

    message = str(refused.value)
    assert message.startswith(
        f"there is no profile called 'matching' (named by {workspace.manifest}). "
        "Profiles: reading. "
    )
    # It says how to go on without it.
    assert "'semantic-agent switches --use-none'" in message


def test_a_profile_named_for_one_run_and_not_there_is_refused_too(tmp_path: Path) -> None:
    a_project(tmp_path)
    workspace = Workspace.load(tmp_path, profile="reading")

    with pytest.raises(SwitchesError) as refused:
        switches_of(workspace)

    message = str(refused.value)
    # There is no profile to name: it says to make one, and how.
    assert message.startswith(
        "there is no profile called 'reading' (named by --profile). "
        "There are no profiles yet. Make one first, or leave --profile out."
    )
    assert message.endswith("'semantic-agent switches --create --profile NAME' makes one")


def test_a_profile_that_is_not_there_names_the_ones_that_are(tmp_path: Path) -> None:
    a_project(tmp_path)
    workspace = Workspace.load(tmp_path, profile="reading")
    workspace.profiles_dir.mkdir(parents=True)
    (workspace.profiles_dir / "matching.toml").write_text('others = "on"\n', encoding="utf-8")

    with pytest.raises(SwitchesError) as refused:
        switches_of(workspace)

    assert str(refused.value).startswith(
        "there is no profile called 'reading' (named by --profile). "
        "Profiles: matching. Name one of them, or leave --profile out."
    )


def test_a_manifest_that_names_a_profile_where_there_is_none_says_to_make_one(
    tmp_path: Path,
) -> None:
    a_project(tmp_path, '\n[switches]\nprofile = "matching"\n')
    workspace = Workspace.load(tmp_path)

    with pytest.raises(SwitchesError) as refused:
        switches_of(workspace)

    assert (
        "There are no profiles yet. Make one first, or go back to the project's own "
        "switches with 'semantic-agent switches --use-none'."
    ) in str(refused.value)


def test_a_profile_cannot_be_called_by_a_path(tmp_path: Path) -> None:
    # The name becomes the name of a file: nothing may lead out of the folder.
    with pytest.raises(ManifestError, match="letters, digits, '-' and '_'"):
        a_project(tmp_path, '\n[switches]\nprofile = "../elsewhere"\n')

    a_project(tmp_path)
    workspace = Workspace.load(tmp_path, profile="../elsewhere")
    with pytest.raises(SwitchesError, match="cannot be a profile"):
        switches_of(workspace)


def test_a_project_whose_profile_has_gone_still_loads_and_can_be_put_right(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)

    code, _output = run(workspace, "status")
    assert code == 0

    code, output = run(workspace, "switches", "--use-none")
    assert code == 0
    assert "This project uses no profile now (it was 'matching')." in output
    assert switches_of(Workspace.load(tmp_path)).profile is None


def test_the_profile_of_a_run_is_kept_when_the_project_is_read_again(tmp_path: Path) -> None:
    a_project(tmp_path)
    workspace = Workspace.load(tmp_path, profile="reading")

    assert workspace.loaded_again().profile_of_this_run == "reading"


# ----- what an agent is given ---------------------------------------------------------


class Person:
    """Stands in for the terminal: keeps what is shown, answers questions from a list."""

    def __init__(self, answers: list[str] = ()) -> None:  # type: ignore[assignment]
        self.answers = list(answers)
        self.shown: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, _question: str) -> str:
        return self.answers.pop(0) if self.answers else ""


def start_chat(workspace: Workspace, model: ScriptedProvider, person: Person) -> ChatSession:
    return ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
    )


def names_of_the_tools_sent_to(model: ScriptedProvider) -> list[str]:
    """The names of the tools that were described to the model when its conversation began."""

    return [spec.name for spec in model.tools]


def test_a_tool_that_is_off_is_not_sent_to_the_model_of_a_chat(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))
    model = ScriptedProvider([says("Hello.")])

    chat = start_chat(workspace, model, Person())
    chat.handle("Hello.")

    sent = names_of_the_tools_sent_to(model)
    assert "search_entities" not in sent
    assert "describe_entity" in sent
    # One tool fewer than the assistant names.
    assert len(sent) == len(AGENTS["assistant"].tools) - 1


def test_a_call_to_a_tool_that_is_off_finds_no_tool(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))
    asked_for = ("search_entities", {"ontology": "library", "text": "novel"})
    model = ScriptedProvider([calls(asked_for), says("I cannot search here.")])

    chat = start_chat(workspace, model, Person())
    chat.handle("Find the novels.")

    [call] = chat.record.steps[0].calls
    assert not call.ok
    assert call.answer.startswith("there is no tool called 'search_entities'.")


def test_a_specialist_is_not_given_a_tool_that_is_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))
    model = ScriptedProvider([calls((FINISH, {"answer": "Nothing found.", "terms": []}))])

    record = run_agent(AGENTS["explorer"], "Find the novels.", model, default_registry(), workspace)

    assert "search_entities" in AGENTS["explorer"].tools
    assert "search_entities" not in names_of_the_tools_sent_to(model)
    assert "search_entities" not in record.tools


def test_a_chat_program_is_not_offered_a_tool_that_is_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))

    async def scenario() -> tuple[list[str], bool, str]:
        async with Client(build_server(workspace)) as client:
            listed = await client.list_tools()
            called = await client.call_tool("search_entities", {"ontology": "library", "text": "x"})
            text = "\n".join(part.text for part in called.content)  # type: ignore[union-attr]
            return [each.name for each in listed.tools], called.is_error, text

    names, is_error, text = anyio.run(scenario)

    assert "search_entities" not in names
    assert "describe_entity" in names
    assert is_error
    assert text.startswith("there is no tool called 'search_entities'.")


def test_your_own_command_of_a_tool_that_is_off_still_works(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))

    code, output = run(workspace, "search", "library", "novel")

    assert code == 0
    assert "Novel" in output


def test_a_tool_that_is_off_can_still_be_run_by_hand(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("list_ontologies"))

    code, output = run(workspace, "tool", "run", "list_ontologies")

    assert code == 0
    assert "library" in output


# ----- an agent that is off -----------------------------------------------------------


def test_an_agent_that_is_off_is_not_started_by_agent_run(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace)

    code, output = run(workspace, "agent", "run", "explorer", "Find the novels.")

    assert code == 1
    assert output == (
        f"Error: agent 'explorer' is switched off in {file}. Turn its line to \"on\" there, "
        "or use another profile; 'semantic-agent switches' shows what is on and off\n"
    )


def test_agent_run_takes_the_profile_of_the_run(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    profile = a_profile(workspace.space, "quiet", off(agents=("explorer",)))

    code, output = run(workspace, "agent", "run", "explorer", "Find.", "--profile", "quiet")

    assert code == 1
    assert output.startswith(f"Error: agent 'explorer' is switched off in {profile}.")


def test_the_assistant_cannot_start_a_specialist_that_is_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace)
    asked: list[object] = []

    def ask(question: object) -> str:
        asked.append(question)
        return "yes"

    context = ToolContext(workspace=workspace, caller="assistant", mode="manual", ask=ask)

    result = default_registry().run(context, "run_agent", {"agent": "explorer", "goal": "Find."})

    assert not result.ok
    # The user is not asked about a run that cannot start.
    assert asked == []
    # In words for a model: no path, and nothing it could do about it.
    assert result.text == (
        "the agent 'explorer' is switched off in this project; only the user can switch it on"
    )


def test_a_specialist_started_from_a_chat_has_the_tools_of_the_runs_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_project(tmp_path)
    workspace = Workspace.load(tmp_path, profile="quiet")
    a_profile(workspace.space, "quiet", off("search_entities"))
    specialist = ScriptedProvider([calls((FINISH, {"answer": "Nothing.", "terms": []}))])
    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for", lambda _config, *, report: specialist
    )
    # The assistant asks for the explorer, and the person says yes.
    asked_for = ("run_agent", {"agent": "explorer", "goal": "Find the novels."})
    assistant = ScriptedProvider([calls(asked_for), says("Done.")])

    chat = start_chat(workspace, assistant, Person(answers=["yes"]))
    chat.handle("Ask the explorer.")

    assert "search_entities" not in names_of_the_tools_sent_to(assistant)
    assert "search_entities" not in names_of_the_tools_sent_to(specialist)
    assert "describe_entity" in names_of_the_tools_sent_to(specialist)


def test_a_chat_does_not_start_when_the_assistant_is_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, off(agents=("assistant",)))

    with pytest.raises(AgentError, match="agent 'assistant' is switched off"):
        start_chat(workspace, ScriptedProvider([]), Person())

    # The two commands that start the assistant say so and end.
    for command in (["chat", "--plain"], ["-p", "Hello."]):
        code, output = run(workspace, *command)
        assert code == 1
        assert f"Error: agent 'assistant' is switched off in {file}." in output


def test_the_assistant_is_told_which_agents_are_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace)
    context = ToolContext(workspace=workspace, caller="assistant", mode="manual")

    listed = default_registry().run(context, "list_agents", {})
    shown = default_registry().run(context, "show_agent", {"agent": "editor"})

    [explorer] = [line for line in listed.text.splitlines() if line.startswith("explorer ")]
    assert explorer.split()[1:3] == ["switched", "off"]
    # A tool the agent names, and is not given here, is marked.
    assert "  search_entities  (switched off in this project)" in shown.text.splitlines()
    assert "  describe_entity" in shown.text.splitlines()


# ----- the command: what it shows -----------------------------------------------------


def test_switches_lists_every_tool_and_agent_and_which_file_says_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    systems = the_systems_file(off("class_tree"))
    projects = the_projects_file(workspace)

    code, output = run(workspace, "switches")

    assert code == 0
    lines = output.splitlines()
    assert lines[:6] == [
        "Switches files",
        f"  system   {systems}",
        f"  project  {projects.resolve()}",
        "  profile  none in use",
        "Off in either file is off. A tool that is off is not given to any agent;",
        "your own commands still work. An agent that is off cannot be started.",
    ]
    tools = len(default_registry().all())
    assert f"Tools: {tools - 2} on, 2 off" in lines
    assert f"Agents: {len(AGENTS) - 1} on, 1 off" in lines
    assert line_of(output, "class_tree") == ["class_tree", "off", "system"]
    assert line_of(output, "search_entities") == ["search_entities", "off", "project"]
    assert line_of(output, "describe_entity") == ["describe_entity", "on"]
    assert line_of(output, "explorer") == ["explorer", "off", "project"]
    assert line_of(output, "assistant") == ["assistant", "on"]
    # Every tool and every agent has its line.
    for name in [*(tool.name for tool in default_registry().all()), *AGENTS]:
        assert line_of(output, name)[0] == name


def test_switches_says_when_a_tool_is_off_by_the_line_others(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, 'others = "off"\n\n[tools]\nlist_ontologies = "on"\n')

    _code, output = run(workspace, "switches")

    assert line_of(output, "list_ontologies") == ["list_ontologies", "on"]
    assert line_of(output, "search_entities") == ["search_entities", "off", "project", "(others)"]


def test_switches_names_both_files_when_both_say_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_systems_file(off("search_entities"))
    the_projects_file(workspace, off("search_entities"))

    _code, output = run(workspace, "switches")

    assert line_of(output, "search_entities") == ["search_entities", "off", "system,", "project"]


def test_switches_without_any_file_says_how_each_is_made(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    code, output = run(workspace, "switches")

    assert code == 0
    lines = output.splitlines()
    assert lines[1].endswith("(not there; 'semantic-agent switches --create --system' makes it)")
    assert lines[2].endswith("(not there; 'semantic-agent switches --create' makes it)")
    assert lines[-1] == (
        "Profiles: none yet; 'semantic-agent switches --create --profile NAME' makes one"
    )


def test_switches_shows_the_profile_in_use_and_the_profiles_there_are(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    own = the_projects_file(workspace, off("search_entities"))
    matching = a_profile(workspace.space, "matching", off("class_tree"))
    reading = a_profile(system_dir(), "reading", off("write_block"))

    code, output = run(workspace, "switches")

    assert code == 0
    lines = output.splitlines()
    assert lines[2] == f"  project  {own.resolve()}  (not read: the profile stands in its place)"
    assert lines[3] == (
        f"  profile  matching: {matching.resolve()}  (named by {workspace.manifest})"
    )
    assert line_of(output, "class_tree") == ["class_tree", "off", "profile"]
    assert line_of(output, "search_entities") == ["search_entities", "on"]
    assert lines[-3:] == [
        "Profiles",
        f"  matching  {matching.resolve()}  (in use)",
        f"  reading   {reading.resolve()}",
    ]


def test_switches_with_profile_shows_what_a_profile_would_give_and_changes_nothing(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    a_profile(workspace.space, "reading", off("write_block"))
    manifest_before = workspace.manifest.read_text(encoding="utf-8")

    code, output = run(workspace, "switches", "--profile", "reading")

    assert code == 0
    assert line_of(output, "write_block") == ["write_block", "off", "profile"]
    assert "(named by --profile)" in output
    assert workspace.manifest.read_text(encoding="utf-8") == manifest_before


def test_switches_outside_any_project_shows_the_systems_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    systems = the_systems_file(off("search_entities"))

    result = runner.invoke(app, ["switches"])

    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert lines[1] == f"  system   {systems}"
    assert lines[2] == f"  project  none: {tmp_path.resolve()} is not in a project"
    assert line_of(result.output, "search_entities") == ["search_entities", "off", "system"]


def test_switches_stops_with_the_error_of_a_file_that_cannot_be_read(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, '[agents]\nexplorer = "no"\n')

    code, output = run(workspace, "switches")

    assert code == 1
    assert output.startswith(f"Error: {file} is not valid:\n  agents.explorer: ")


# ----- the command: what it writes ----------------------------------------------------


def test_create_writes_a_file_with_every_tool_and_agent_that_changes_nothing(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)

    code, output = run(workspace, "switches", "--create")

    assert code == 0
    tools = [tool.name for tool in default_registry().all()]
    assert output.splitlines()[:2] == [
        f"Created {workspace.switches_file}",
        "Every tool and agent is in it, switched as it is in this project now: "
        f"{len(tools)} tools (0 off) and {len(AGENTS)} agents (0 off).",
    ]
    text = workspace.switches_file.read_text(encoding="utf-8")
    assert text.startswith(
        "# Which tools and agents are switched on. Made by 'semantic-agent switches --create'\n"
    )
    assert '\nothers = "on"\n' in text
    # The file loads, lists everything, in the order of 'tool list', and all is on.
    [file] = switches_of(workspace).files
    assert list(file.contents.tools) == tools
    assert list(file.contents.agents) == list(AGENTS)
    assert set(file.contents.tools.values()) == {"on"}
    assert set(file.contents.agents.values()) == {"on"}


def test_create_writes_what_is_off_now_as_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_systems_file(off("class_tree", agents=("explorer",)))

    code, output = run(workspace, "switches", "--create")

    assert code == 0
    assert "(1 off)" in output
    [_system, file] = switches_of(workspace).files
    assert file.contents.tools["class_tree"] == "off"
    assert file.contents.tools["search_entities"] == "on"
    assert file.contents.agents["explorer"] == "off"


def test_create_keeps_a_file_that_is_there_unless_forced(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, off("search_entities"))

    code, output = run(workspace, "switches", "--create")

    assert code == 1
    assert output == f"Error: {file} already exists; pass --force to replace it\n"
    assert file.read_text(encoding="utf-8") == off("search_entities")

    code, _output = run(workspace, "switches", "--create", "--force")

    assert code == 0
    # Replaced by a file that lists everything, with the switch each has now.
    [replaced] = switches_of(workspace).files
    assert replaced.contents.tools["search_entities"] == "off"
    assert len(replaced.contents.tools) == len(default_registry().all())


def test_create_with_profile_writes_a_profile_of_the_project(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))

    code, output = run(workspace, "switches", "--create", "--profile", "2026-12-10")

    assert code == 0
    profile = workspace.profiles_dir / "2026-12-10.toml"
    lines = output.splitlines()
    assert lines[0] == f"Created {profile}"
    assert lines[-1] == (
        "To use it in a project: semantic-agent switches --use 2026-12-10. "
        "For one run: --profile 2026-12-10 on chat, -p, 'agent run' and mcp."
    )
    assert "--create --profile 2026-12-10'" in profile.read_text(encoding="utf-8")
    assert profiles_of(workspace) == {"2026-12-10": profile}
    # The profile holds what the project has now.
    with_it = switches_of(Workspace.load(tmp_path, profile="2026-12-10"))
    assert not with_it.tool_is_on("search_entities")


def test_create_with_system_writes_into_the_system_workspace_from_its_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It needs no project; and what one project switches off stays out of it.
    monkeypatch.chdir(tmp_path)

    made = runner.invoke(app, ["switches", "--create", "--system"])
    made_profile = runner.invoke(app, ["switches", "--create", "--profile", "all", "--system"])

    assert made.exit_code == 0
    assert made_profile.exit_code == 0
    assert made.output.splitlines()[0] == f"Created {system_dir() / 'switches.toml'}"
    assert "switched as it is for all your projects now" in made.output
    assert made_profile.output.splitlines()[0] == (
        f"Created {system_dir() / 'profiles' / 'all.toml'}"
    )
    assert profiles_of(None) == {"all": system_dir() / "profiles" / "all.toml"}


def test_use_writes_the_profile_into_the_manifest_and_keeps_the_rest(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, "\n# a note of mine\n")
    a_profile(workspace.space, "matching", off("class_tree", agents=("explorer",)))

    code, output = run(workspace, "switches", "--use", "matching")

    assert code == 0
    assert output.splitlines()[0] == (
        "This project now uses the profile 'matching': 1 tool(s) and 1 agent(s) are off."
    )
    manifest = workspace.manifest.read_text(encoding="utf-8")
    assert manifest.startswith(LIBRARY + "\n# a note of mine\n")
    assert manifest.endswith('[switches]\nprofile = "matching"\n')
    assert switches_of(Workspace.load(tmp_path)).profile == "matching"


def test_use_none_takes_the_line_out_again(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    a_profile(workspace.space, "matching", off("class_tree"))
    the_projects_file(workspace, off("search_entities"))

    code, output = run(workspace, "switches", "--use-none")

    assert code == 0
    assert output == (
        "This project uses no profile now (it was 'matching'). "
        "Its own switches.toml holds again, if there is one: 1 tool(s) and 0 agent(s) are off.\n"
    )
    assert "switches" not in workspace.manifest.read_text(encoding="utf-8")
    assert not switches_of(Workspace.load(tmp_path)).tool_is_on("search_entities")

    # Asked again, there is nothing to change.
    code, output = run(workspace, "switches", "--use-none")
    assert (code, output) == (0, "This project uses no profile: nothing to change.\n")


def test_use_of_a_profile_that_is_not_there_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    before = workspace.manifest.read_text(encoding="utf-8")

    code, output = run(workspace, "switches", "--use", "matching")

    assert code == 1
    assert output.startswith("Error: there is no profile called 'matching' (named by --use).")
    assert workspace.manifest.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("options", "said"),
    [
        (["--create", "--use", "matching"], "--create, --use and --use-none are three different"),
        (["--use", "matching", "--use-none"], "--create, --use and --use-none are three different"),
        (["--system"], "--system goes with --create"),
        (["--force"], "--force goes with --create"),
        (["--use", "matching", "--profile", "reading"], "--profile does not go with --use"),
        (["--create", "--profile", "a b"], "'a b' cannot be a profile"),
    ],
)
def test_options_that_do_not_go_together_are_refused(
    tmp_path: Path, options: list[str], said: str
) -> None:
    workspace = a_project(tmp_path)

    code, output = run(workspace, "switches", *options)

    assert code == 1
    assert output.startswith(f"Error: {said}")
    assert not workspace.switches_file.exists()


# ----- 'tool list' and 'tool show' ----------------------------------------------------


def test_tool_list_has_off_in_place_of_the_levels_of_a_tool_that_is_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    the_projects_file(workspace, off("search_entities"))

    code, output = run(workspace, "tool", "list")

    assert code == 0
    lines = output.splitlines()
    [off_row] = [line.split() for line in lines if line.startswith("search_entities ")]
    [on_row] = [line.split() for line in lines if line.startswith("describe_entity ")]
    # name, group, effect, command, then the three levels.
    assert off_row[4:7] == ["off", "off", "off"]
    assert on_row[4:7] == ["free", "free", "free"]
    assert lines[-1] == (
        "off: switched off in this project, and given to no agent; see 'semantic-agent switches'"
    )


def test_tool_list_in_a_project_that_switches_nothing_off_has_no_such_line(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    _code, output = run(workspace, "tool", "list")

    assert "switched off" not in output


def test_tool_show_names_the_file_that_switches_the_tool_off(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, off("search_entities"))

    _code, shown_off = run(workspace, "tool", "show", "search_entities")
    _code, shown_on = run(workspace, "tool", "show", "describe_entity")

    assert shown_off.splitlines()[3] == (
        f"Switched off in this project, by {file}: no agent is given it. "
        "Your own command and 'tool run' still work."
    )
    assert "Switched off" not in shown_on


def test_tool_list_stops_with_the_error_of_switches_that_cannot_be_read(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, '[tools]\nsearch_entities = "maybe"\n')

    code, output = run(workspace, "tool", "list")

    assert code == 1
    assert output.startswith(f"Error: {file} is not valid:")


def test_switches_is_a_persons_alone_and_no_tool_does_it() -> None:
    from semantic_agent.tools.levels import COMMANDS_WITHOUT_A_TOOL

    assert "switches" in COMMANDS_WITHOUT_A_TOOL
    assert not [tool.name for tool in default_registry().all() if "switch" in tool.name]


# ----- the listing of the settings ----------------------------------------------------


def test_config_names_the_profile_in_use_in_a_group_of_its_own(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)

    code, output = run(workspace, "config")

    assert code == 0
    lines = output.splitlines()
    place = lines.index("Switches")
    assert lines[place + 1].split() == ["profile", "matching", "project"]


def test_config_has_no_such_group_where_no_profile_is_in_use(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    _code, output = run(workspace, "config")

    assert "Switches" not in output.splitlines()


# ----- the debug log ------------------------------------------------------------------


def the_log_of(workspace: Workspace) -> list[str]:
    """Return the lines of the newest debug log of the project, without their times."""

    logs = sorted(
        (workspace.cache_dir / "logs").glob("*.log"), key=lambda file: file.stat().st_mtime_ns
    )
    return logs[-1].read_text(encoding="utf-8").splitlines()


def lines_about(log: list[str], words: str) -> list[str]:
    return [line for line in log if words in line]


def test_the_debug_log_names_the_files_read_and_the_file_that_refused(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, USES_MATCHING)
    systems = the_systems_file(off("class_tree"))
    profile = a_profile(workspace.space, "matching", off(agents=("explorer",)))

    code, _output = run(workspace, "--debug", "agent", "run", "explorer", "Find.")

    assert code == 1
    log = the_log_of(workspace)
    [read_system] = lines_about(log, f"switches: read {systems}")
    assert read_system.endswith("1 tool(s) and 0 agent(s) off, others on")
    [in_use] = lines_about(log, "switches: the profile matching is in use")
    assert in_use.endswith(f"({profile}), named by {workspace.manifest}")
    [read_profile] = lines_about(log, f"switches: read {profile}")
    assert read_profile.endswith("0 tool(s) and 1 agent(s) off, others on")
    # The refusal says which file refused.
    [refused] = lines_about(log, "not started")
    assert refused.endswith(f"not started: the agent explorer is switched off in {profile}")


def test_the_debug_log_names_the_tools_an_agent_was_not_given(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    file = the_projects_file(workspace, off("search_entities", "class_tree"))

    result = runner.invoke(
        app, ["--debug", "chat", "--plain", "--project", str(tmp_path)], input="/quit\n"
    )

    assert result.exit_code == 0
    [held_back] = lines_about(the_log_of(workspace), "not given to the agent")
    assert held_back.endswith(
        f"not given to the agent assistant: search_entities, class_tree (switched off in {file})"
    )


def test_without_any_file_the_less_detailed_log_says_nothing_about_switches(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)

    runner.invoke(app, ["--debug", "chat", "--plain", "--project", str(tmp_path)], input="/quit\n")
    less_detailed = the_log_of(workspace)
    runner.invoke(
        app, ["--debug-all", "chat", "--plain", "--project", str(tmp_path)], input="/quit\n"
    )
    detailed = the_log_of(workspace)

    assert lines_about(less_detailed, "switch") == []
    # The detailed log says where it looked.
    assert len(lines_about(detailed, "switches: no file at")) == 2


def test_the_debug_log_says_what_the_command_wrote(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    run(workspace, "--debug", "switches", "--create", "--profile", "matching")
    made = the_log_of(workspace)
    run(workspace, "--debug", "switches", "--use", "matching")
    used = the_log_of(workspace)

    profile = workspace.profiles_dir / "matching.toml"
    assert len(lines_about(made, f"wrote the file of switches {profile}")) == 1
    assert len(lines_about(used, "the project now uses the profile matching: written into")) == 1
