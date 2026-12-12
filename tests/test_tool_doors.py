"""Tests that a terminal command prints what its tool gives.

A command that has a tool does no work of its own: it turns what was typed
into the tool's arguments, runs the tool, and prints its text (``run_tool``
in ``cli_common.py``). These tests run each such command and its tool on
the same project and compare the two, character for character.

Whoever makes a command a door to a tool adds a row to ``DOORS``.
"""

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.agents import AGENTS
from semantic_agent.agents.providers import what_models_need
from semantic_agent.agents.record import CallRecord, Run, RunStore, StepRecord
from semantic_agent.blocks import (
    Block,
    BlockStore,
    Selector,
    block_id,
    fetch_block,
    form_in_words,
    verify_block,
    write_block,
)
from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.proposals import (
    ProposalStore,
    accept_proposal,
    propose_add,
    propose_remove,
    propose_replace,
    reject_proposal,
)
from semantic_agent.settings import SettingsTables, layer_settings
from semantic_agent.state import add_ontology
from semantic_agent.system import load_system_config
from semantic_agent.tools import Question, ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, config_as_text, create_manifest, write_manifest

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""

# The class Book of the library, and the id of the block that holds
# everything about it. The id is worked out from the ontology's name and the
# recipe, so it is known here and the rows of DOORS can name it.
BOOK = "http://example.org/lib#Book"
BOOK_BLOCK = block_id("library", Selector(kind="entity", iri=BOOK))

# The same for the class Novel. The project does not hold this block: a
# test that needs it takes it.
NOVEL = "http://example.org/lib#Novel"
NOVEL_BLOCK = block_id("library", Selector(kind="entity", iri=NOVEL))

# The id of the run the project holds. It is fixed here so that the rows of
# DOORS can name it: the loop makes a run's id from the moment it starts.
RUN = "r-0123456789"


def a_recorded_run() -> Run:
    """The record of a run of the explorer: a search, then its result.

    It is written by hand, in the form the loop writes, so no model is
    needed. What the model was sent first is long, so that ``run show``
    shortens it unless --full is given.
    """

    return Run(
        id=RUN,
        agent="explorer",
        goal="Which books?",
        model="scripted",
        instructions="Answer questions about the ontologies.",
        tools=["search_entities", "finish"],
        started_at=datetime(2026, 12, 1, 9, 30, tzinfo=UTC),
        steps=[
            StepRecord(
                sent="A briefing on the project. " * 20 + "\nYour task:\nWhich books?",
                reply="Let me look.",
                calls=[
                    CallRecord(
                        name="search_entities",
                        arguments={"ontology": "library", "text": "novel"},
                        ok=True,
                        answer="class  Novel  <http://example.org/lib#Novel>",
                    )
                ],
                stop="tools",
                model="scripted",
            ),
            StepRecord(
                sent="",
                reply="",
                calls=[CallRecord(name="finish", arguments={"answer": "Novel."})],
                stop="tools",
                model="scripted",
            ),
        ],
        outcome="finished",
        result={"answer": "Novel."},
    )


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project with the library ontology, one accepted change, one block and one run."""

    create_manifest(tmp_path)
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    workspace, _name = add_ontology(Workspace.load(tmp_path), tmp_path / "library.ttl")
    added = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept_proposal(workspace, added.id)
    take_the_block_about_book(workspace)
    RunStore(workspace.runs_dir).save(a_recorded_run())
    return workspace


def take_the_block_about_book(workspace: Workspace) -> Block:
    """Take the block of everything the library says about Book, as it is now.

    Taken a second time after the ontology has changed, the block gets a
    second version.
    """

    graph, fingerprint = workspace.load_graph("library")
    selector = Selector(kind="entity", iri=BOOK)
    store = BlockStore(workspace.blocks_dir)
    block, _outcome = fetch_block(store, "library", graph, fingerprint, selector, workspace.root)
    return block


# One row for each command that is a door to a tool: the words typed after
# "semantic-agent", the tool, and the tool's arguments that say the same.
DOORS: list[tuple[list[str], str, dict[str, object]]] = [
    (["check"], "check_project", {}),
    (["status"], "show_status", {}),
    (["config"], "show_config", {}),
    (["proposal", "history"], "show_history", {}),
    (["endpoint", "status"], "endpoint_status", {}),
    (["inspect", "library"], "inspect_ontology", {"ontology": "library"}),
    (["run", "list"], "list_runs", {}),
    (["run", "show", RUN], "show_run", {"run": RUN}),
    (["run", "show", RUN, "--full"], "show_run", {"run": RUN, "full": True}),
    (["block", "list"], "list_blocks", {}),
    (["block", "list", "--ontology", "library"], "list_blocks", {"ontology": "library"}),
    (["block", "list", "--about", BOOK], "list_blocks", {"about": BOOK}),
    (["block", "show", BOOK_BLOCK], "show_block", {"block": BOOK_BLOCK}),
    (
        ["block", "get", "library", "--about", "Book"],
        "get_block_about",
        {"ontology": "library", "entity": "Book"},
    ),
    (["block", "refresh", BOOK_BLOCK], "refresh_block", {"block": BOOK_BLOCK}),
    (["proposal", "list"], "list_proposals", {}),
    (["proposal", "list", "--status", "accepted"], "list_proposals", {"status": "accepted"}),
    (["proposal", "list", "--status", "rejected"], "list_proposals", {"status": "rejected"}),
    (["proposal", "list", "--ontology", "library"], "list_proposals", {"ontology": "library"}),
    (
        ["schema", "library", "Novel"],
        "class_schema",
        {"ontology": "library", "class_name": "Novel"},
    ),
    (["schema", "library", BOOK], "class_schema", {"ontology": "library", "class_name": BOOK}),
    (["ontologies"], "list_ontologies", {}),
    (["search", "library", "book"], "search_entities", {"ontology": "library", "text": "book"}),
    (["describe", "library", "Book"], "describe_entity", {"ontology": "library", "entity": "Book"}),
    (["tree", "library"], "class_tree", {"ontology": "library"}),
    (["tree", "library", "--root", "Book"], "class_tree", {"ontology": "library", "root": "Book"}),
]


def what_the_command_should_print(
    project: Workspace, tool: str, arguments: dict[str, object]
) -> str:
    """Run the tool as a terminal command does, and return what the command should print.

    That is the tool's text. If the tool could not do what was asked, the
    text is printed as an error; if it found a problem, the problem is
    printed as an error after the text.
    """

    # The project is loaded anew, as a command loads it.
    context = ToolContext(workspace=Workspace.load(project.root))
    result = default_registry().run_for_a_person(context, tool, arguments)
    if not result.ok:
        return f"Error: {result.text}\n"
    if result.problem:
        return f"{result.text}\nError: {result.problem}\n"
    return f"{result.text}\n"


# `parametrize` runs the test once for each row of the list.
@pytest.mark.parametrize(("words", "tool", "arguments"), DOORS)
def test_a_command_prints_what_its_tool_gives(
    project: Workspace, words: list[str], tool: str, arguments: dict[str, object]
) -> None:
    expected = what_the_command_should_print(project, tool, arguments)

    typed = runner.invoke(app, [*words, "--project", str(project.root)])

    assert typed.output == expected
    assert typed.exit_code == 0


@pytest.mark.parametrize(("words", "tool", "arguments"), DOORS)
def test_the_tool_of_a_command_names_that_command(
    project: Workspace, words: list[str], tool: str, arguments: dict[str, object]
) -> None:
    found = default_registry().find(tool)

    assert found is not None
    # "block get --about" is the command "block get", used with --about.
    command = found.command.partition(" --")[0].split()
    # The words typed, without the options, are the command, then the values
    # it is given: "run show r-0123456789" is "run show", given a run's id.
    typed = [word for word in words if not word.startswith("-")]
    given = [str(value) for value in arguments.values()]
    assert typed[: len(command)] == command
    assert all(word in given for word in typed[len(command) :])


# ----- check ------------------------------------------------------------------------------


def test_check_prints_a_problem_as_an_error_after_the_listing(project: Workspace) -> None:
    # A statement written into the overlay by hand, which no proposal put there.
    overlay = project.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8") + "\n<http://example.org/lib#Poem> a owl:Class .\n",
        encoding="utf-8",
    )
    expected = what_the_command_should_print(project, "check_project", {})

    typed = runner.invoke(app, ["check", "--project", str(project.root)])

    assert typed.exit_code == 1
    # Every command first warns that an ontology is not as the tool left it.
    # After that warning comes what the tool gives, and nothing else.
    warning, _, after_it = typed.output.partition("'semantic-agent check' says what differs.\n")
    assert warning.startswith("Warning: the accepted changes of 'library' are not as")
    assert after_it == expected
    listing, _, last_line = typed.output.rstrip("\n").rpartition("\n")
    assert "  PROBLEM  " in listing
    assert last_line.startswith("Error: ")
    assert "problem(s) found; nothing was changed" in last_line


def test_check_as_a_tool_tells_a_model_the_problem_and_no_full_path(project: Workspace) -> None:
    overlay = project.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8") + "\n<http://example.org/lib#Poem> a owl:Class .\n",
        encoding="utf-8",
    )
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "check_project", {})

    # The tool did what was asked: it looked, and says what it found.
    assert result.ok
    assert "  PROBLEM  " in result.text
    assert "problem(s) found; nothing was changed" in result.text.splitlines()[-1]
    assert str(project.root) not in result.text


# ----- status -----------------------------------------------------------------------------


def test_status_prints_a_problem_as_an_error_after_the_listing(project: Workspace) -> None:
    # Both files of the ontology are taken away: the tool's own copy, and
    # the file it was copied from.
    project.ontology_base("library").unlink()
    project.ontology_origin("library").unlink()
    expected = what_the_command_should_print(project, "show_status", {})

    typed = runner.invoke(app, ["status", "--project", str(project.root)])

    assert typed.exit_code == 1
    # Every command first warns that an ontology is not as the tool left it.
    # After that warning comes what the tool gives, and nothing else.
    warning, _, after_it = typed.output.partition("'semantic-agent check' says what differs.\n")
    assert warning.startswith("Warning: the ontology 'library' cannot be read")
    assert after_it == expected
    listing, _, last_line = typed.output.rstrip("\n").rpartition("\n")
    assert "library.ttl  [file not found]" in listing
    assert last_line.startswith("Error: 1 ontology file(s) not found; put each file back")


def test_status_as_a_tool_tells_a_model_the_problem_and_no_full_path(project: Workspace) -> None:
    project.ontology_base("library").unlink()
    project.ontology_origin("library").unlink()
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "show_status", {})

    # The tool did what was asked: it looked, and says what it found.
    assert result.ok
    assert "Project:   <workspace>" in result.text
    assert "  library: <workspace>/library.ttl  [file not found]" in result.text
    assert result.text.splitlines()[-1].startswith("1 ontology file(s) not found")
    assert str(project.root) not in result.text


# ----- config -----------------------------------------------------------------------------


def test_config_as_a_tool_never_shows_the_password_in_an_address(
    project: Workspace, system_home: Path
) -> None:
    # Two models whose address holds a password: one declared in the
    # system's models file, the other in the project's.
    (system_home / "models.toml").write_text(
        '[models.gateway]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "https://ann:PASSWORD123@gateway.example.org/v1"\n',
        encoding="utf-8",
    )
    write_models_file(
        project.root,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "llama"\n'
        'base_url = "http://ann:PASSWORD456@localhost:8000/v1"\n',
    )
    context = ToolContext(workspace=Workspace.load(project.root))

    for_a_model = default_registry().run(context, "show_config", {})
    for_a_person = default_registry().run_for_a_person(context, "show_config", {})

    # Where requests go is still said, with the password left out...
    assert for_a_model.ok
    assert "qwen, at https://ann:***@gateway.example.org/v1" in for_a_model.text
    assert "llama, at http://ann:***@localhost:8000/v1" in for_a_model.text
    # ...for a model, and for the person at the terminal as well.
    assert "PASSWORD" not in for_a_model.text
    assert "PASSWORD" not in for_a_person.text


def test_config_as_a_tool_tells_a_model_the_manifest_and_no_full_path_of_the_project(
    project: Workspace,
) -> None:
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "show_config", {})

    assert result.ok
    assert "  project         <workspace>/.semantic-space/config.toml" in result.text
    assert str(project.root) not in result.text


def test_config_outside_a_project_prints_the_same_listing_for_the_system_alone(
    tmp_path: Path, system_home: Path
) -> None:
    # An empty folder is not a project: there is no workspace, and so no tool
    # to run. The command then prints the text of the function the tool
    # calls, for the settings of the system settings file alone.
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    system_alone = layer_settings(load_system_config(), SettingsTables())
    expected = config_as_text(
        system_alone,
        manifest=None,
        uses_system=True,
        folder=tmp_path,
        needs=what_models_need(system_alone.models),
    )

    typed = runner.invoke(app, ["config", "--project", str(tmp_path)])

    assert typed.output == f"{expected}\n"
    assert typed.exit_code == 0
    assert f"  project         none: {tmp_path.resolve()} is not in a project\n" in typed.output
    assert "  name             Ann" in typed.output


# ----- proposal history -------------------------------------------------------------------


def test_proposal_history_says_so_when_nothing_has_been_decided(tmp_path: Path) -> None:
    # A project in which nothing has been proposed: it has no change log yet.
    create_manifest(tmp_path)
    empty = Workspace.load(tmp_path)
    expected = what_the_command_should_print(empty, "show_history", {})

    typed = runner.invoke(app, ["proposal", "history", "--project", str(tmp_path)])

    assert typed.output == expected == "No changes yet.\n"
    assert typed.exit_code == 0


def test_proposal_history_reports_a_change_log_that_cannot_be_read(project: Workspace) -> None:
    # A line written into the change log by hand, which is not a decision.
    with project.change_log.open("a", encoding="utf-8") as stream:
        stream.write("not a decision\n")
    expected = what_the_command_should_print(project, "show_history", {})

    typed = runner.invoke(app, ["proposal", "history", "--project", str(project.root)])

    # Nothing of the log is printed, only what is wrong with it, as an error.
    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith(
        f"Error: {project.change_log} holds a line that is not a decision:\n"
    )


def test_show_history_gives_a_model_every_decision_oldest_first(project: Workspace) -> None:
    # The project has one accepted proposal. A second one is rejected after it.
    second = propose_add(project, "library", ":Letter a owl:Class .")
    reject_proposal(project, second.id, reason="not needed")
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "show_history", {})

    assert result.ok
    accepted, rejected = result.text.splitlines()
    assert "  accepted  library  by command line  " in accepted
    assert rejected.endswith(f"  {second.id}  rejected  library  by command line  (not needed)")


# ----- endpoint status --------------------------------------------------------------------
#
# The fixtures ``driver``, ``endpoint_workspace`` (one endpoint, called "main")
# and ``oxigraph_installed`` come from ``conftest.py``. The lines expected
# below are those the command printed before it was a door to its tool.


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_status_names_a_running_endpoint_with_its_address_and_pid(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    started = driver.start()  # the fixture stops it again after the test
    expected = what_the_command_should_print(
        endpoint_workspace, "endpoint_status", {"endpoint": "main"}
    )

    typed = runner.invoke(
        app, ["endpoint", "status", "main", "--project", str(endpoint_workspace.root)]
    )

    assert typed.output == expected
    assert typed.output == f"main: running at {started.sparql_url} (pid {started.pid})\n"
    assert typed.exit_code == 0


def test_endpoint_status_without_a_name_gives_a_line_for_each_endpoint_by_name(
    tmp_path: Path,
) -> None:
    # Two endpoints, declared in the other order than that of their names.
    # Neither is started: the ports are only written down.
    write_manifest(
        tmp_path,
        '[endpoints.zeta]\nkind = "managed"\nport = 9001\n'
        '[endpoints.alpha]\nkind = "managed"\nport = 9002\n',
    )
    expected = what_the_command_should_print(Workspace.load(tmp_path), "endpoint_status", {})

    typed = runner.invoke(app, ["endpoint", "status", "--project", str(tmp_path)])

    assert typed.output == expected
    assert typed.output == "alpha: stopped\nzeta: stopped\n"
    assert typed.exit_code == 0


def test_endpoint_status_of_a_name_that_is_no_endpoint_says_which_there_are(
    endpoint_workspace: Workspace,
) -> None:
    expected = what_the_command_should_print(
        endpoint_workspace, "endpoint_status", {"endpoint": "other"}
    )

    typed = runner.invoke(
        app, ["endpoint", "status", "other", "--project", str(endpoint_workspace.root)]
    )

    assert typed.output == expected
    assert typed.output == (
        f"Error: no endpoint named 'other' in {endpoint_workspace.manifest} (declared: main)\n"
    )
    assert typed.exit_code == 1


def test_endpoint_status_in_a_project_without_endpoints_is_an_error(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    workspace = Workspace.load(tmp_path)
    expected = what_the_command_should_print(workspace, "endpoint_status", {})

    typed = runner.invoke(app, ["endpoint", "status", "--project", str(tmp_path)])

    assert typed.output == expected
    assert typed.output == f"Error: {workspace.manifest} declares no endpoints\n"
    assert typed.exit_code == 1


def test_endpoint_status_as_a_tool_tells_a_model_the_names_and_no_full_path(
    endpoint_workspace: Workspace,
) -> None:
    context = ToolContext(workspace=endpoint_workspace)

    asked_for_all = default_registry().run(context, "endpoint_status", {})
    asked_for_another = default_registry().run(context, "endpoint_status", {"endpoint": "other"})

    assert asked_for_all.ok
    assert asked_for_all.text == "main: stopped"
    # A name that is not an endpoint: the model is told which names there are.
    assert not asked_for_another.ok
    assert "no endpoint named 'other'" in asked_for_another.text
    assert "(declared: main)" in asked_for_another.text
    assert str(endpoint_workspace.root) not in asked_for_another.text


# What a model reads from a tool that needs the endpoint "main", which is stopped.
NOT_RUNNING_FOR_A_MODEL = (
    "endpoint 'main' is not running; ask to start it with start_endpoint, "
    "or the user starts it with 'semantic-agent endpoint up'"
)


# ----- memory sync ------------------------------------------------------------------------


@pytest.mark.usefixtures("oxigraph_installed")
def test_memory_sync_prints_what_its_tool_gives(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    driver.start()  # the fixture stops it again after the test
    expected = what_the_command_should_print(endpoint_workspace, "sync_memory", {})

    typed = runner.invoke(app, ["memory", "sync", "--project", str(endpoint_workspace.root)])

    assert typed.output == expected
    # The line the command printed before it was a door to its tool.
    assert typed.output == "Long-term memory: 0 verified block version(s); 0 added, 0 removed.\n"
    assert typed.exit_code == 0


@pytest.mark.usefixtures("oxigraph_installed")
def test_sync_memory_is_run_for_a_model_without_a_question_in_every_mode(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    driver.start()
    tool = default_registry().find("sync_memory")
    assert tool is not None

    # It brings a copy up to date that can be rebuilt, and decides nothing.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    for mode in MODES:
        context = ToolContext(workspace=endpoint_workspace, mode=mode)
        answer = default_registry().run(context, "sync_memory", {"endpoint": "main"})
        # A model reads the same line as a person.
        assert answer == ToolResult(
            ok=True, text="Long-term memory: 0 verified block version(s); 0 added, 0 removed."
        )


def test_memory_sync_of_an_endpoint_that_is_not_running_says_who_starts_it(
    endpoint_workspace: Workspace,
) -> None:
    expected = what_the_command_should_print(endpoint_workspace, "sync_memory", {})

    typed = runner.invoke(app, ["memory", "sync", "--project", str(endpoint_workspace.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        "Error: endpoint 'main' is not running; start it with 'semantic-agent endpoint up'\n"
    )
    # A model reads the tool with which it asks for that, and who else can.
    context = ToolContext(workspace=Workspace.load(endpoint_workspace.root))
    for_a_model = default_registry().run(context, "sync_memory", {})
    assert for_a_model == ToolResult(ok=False, text=NOT_RUNNING_FOR_A_MODEL)


def test_only_the_assistant_has_sync_memory() -> None:
    assert [agent.name for agent in AGENTS.values() if "sync_memory" in agent.tools] == [
        "assistant"
    ]


# ----- endpoint up and endpoint down ------------------------------------------------------
#
# Their tools, ``start_endpoint`` and ``stop_endpoint``, start and stop a
# server on this machine. For a model they are run only after the user's yes.


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def in_a_chat(project: Workspace, user: User) -> ToolContext:
    """The context of a tool that the assistant calls in a chat with this user."""

    return ToolContext(workspace=Workspace.load(project.root), mode="manual", ask=user.ask)


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_up_and_down_print_what_their_tools_give(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    project = ["--project", str(endpoint_workspace.root)]

    # The tool starts the server; the command then finds it running, loads
    # it again and prints the same lines.
    expected = what_the_command_should_print(endpoint_workspace, "start_endpoint", {})
    typed = runner.invoke(app, ["endpoint", "up", *project])
    status = driver.status()
    assert typed.output == expected
    # The lines the command printed before it was a door to its tool. (The
    # project has no ontology, so none is loaded.)
    assert typed.output == (
        f"main: running at {status.sparql_url} (pid {status.pid})\n"
        "  long-term memory: 0 verified block version(s), 0 decided proposal(s)\n"
    )
    assert typed.exit_code == 0

    expected = what_the_command_should_print(endpoint_workspace, "stop_endpoint", {})
    typed = runner.invoke(app, ["endpoint", "down", "main", *project])
    assert typed.output == expected == "main: stopped\n"
    assert typed.exit_code == 0
    assert not driver.status().running


@pytest.mark.usefixtures("oxigraph_installed")
def test_the_assistant_starts_and_stops_an_endpoint_only_after_the_users_yes(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    user = User("yes", "yes")
    context = in_a_chat(endpoint_workspace, user)

    started = default_registry().run(context, "start_endpoint", {})
    status = driver.status()
    stopped = default_registry().run(context, "stop_endpoint", {"endpoint": "main"})

    # The user was asked each time, with nothing to read above the question.
    assert [(question.shown, question.line) for question in user.asked] == [
        ("", "The assistant asks to start the endpoint 'main', a SPARQL server on this machine."),
        ("", "The assistant asks to stop the endpoint 'main'. Its stored data is kept."),
    ]
    # After the yes the assistant reads what the command prints.
    assert started == ToolResult(
        ok=True,
        text=(
            f"main: running at {status.sparql_url} (pid {status.pid})\n"
            "  long-term memory: 0 verified block version(s), 0 decided proposal(s)"
        ),
    )
    assert status.running
    assert stopped == ToolResult(ok=True, text="main: stopped")
    assert not driver.status().running


@pytest.mark.usefixtures("oxigraph_installed")
def test_starting_an_endpoint_shows_each_line_as_it_is_done(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    shown: list[str] = []
    context = ToolContext(workspace=endpoint_workspace, show=shown.append)

    result = default_registry().run_for_a_person(context, "start_endpoint", {})

    # Whoever watches sees the lines one by one; the answer holds them all.
    assert shown == result.text.splitlines()
    assert shown[0].startswith("main: running at ")
    assert driver.status().running


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: the endpoint 'main' was not started."),
        ("", "The user did not decide: the endpoint 'main' was not started."),
        (
            "later, I am on battery",
            'The user did not say yes, and wrote: "later, I am on battery". '
            "The endpoint 'main' was not started.",
        ),
    ],
)
def test_without_a_yes_the_endpoint_is_not_started_and_the_assistant_is_told(
    driver: EndpointDriver, endpoint_workspace: Workspace, answer: str, told: str
) -> None:
    context = in_a_chat(endpoint_workspace, User(answer))

    result = default_registry().run(context, "start_endpoint", {})

    assert result == ToolResult(ok=False, text=told)
    assert not driver.status().running


@pytest.mark.usefixtures("oxigraph_installed")
def test_without_a_yes_a_running_endpoint_is_not_stopped(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    driver.start()
    context = in_a_chat(endpoint_workspace, User("no"))

    result = default_registry().run(context, "stop_endpoint", {})

    assert result == ToolResult(
        ok=False,
        text="The user said no: the endpoint 'main' was not stopped, and is still running.",
    )
    assert driver.status().running


@pytest.mark.usefixtures("oxigraph_installed")
def test_the_user_is_not_asked_when_nothing_would_be_started_or_stopped(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    user = User()  # any question would find no answer, and fail the test
    context = in_a_chat(endpoint_workspace, user)

    # Stopped, and asked to stop.
    assert default_registry().run(context, "stop_endpoint", {}) == ToolResult(
        ok=False, text="The endpoint 'main' is stopped already."
    )

    # Running, and asked to start.
    status = driver.start()
    assert default_registry().run(context, "start_endpoint", {}) == ToolResult(
        ok=False,
        text=(
            "The endpoint 'main' is running already: "
            f"main: running at {status.sparql_url} (pid {status.pid})."
        ),
    )
    assert user.asked == []


def test_several_endpoints_are_asked_about_in_one_question(tmp_path: Path) -> None:
    # Two endpoints, neither started: the ports are only written down.
    write_manifest(
        tmp_path,
        '[endpoints.zeta]\nkind = "managed"\nport = 9001\n'
        '[endpoints.alpha]\nkind = "managed"\nport = 9002\n',
    )
    user = User("no")
    context = in_a_chat(Workspace.load(tmp_path), user)

    not_started = default_registry().run(context, "start_endpoint", {})
    stopped_already = default_registry().run(context, "stop_endpoint", {})

    (question,) = user.asked
    assert question.line == (
        "The assistant asks to start the endpoints 'alpha' and 'zeta', "
        "SPARQL servers on this machine."
    )
    assert not_started.text == (
        "The user said no: the endpoints 'alpha' and 'zeta' were not started."
    )
    assert stopped_already.text == "The endpoints 'alpha' and 'zeta' are stopped already."


def test_where_nobody_can_be_asked_an_endpoint_is_not_started_for_a_model(
    endpoint_workspace: Workspace,
) -> None:
    in_p_mode = ToolContext(workspace=endpoint_workspace, mode="-p")
    in_a_run = ToolContext(workspace=endpoint_workspace, mode="-p", treated_like_p=True)

    assert default_registry().run(in_p_mode, "start_endpoint", {}).text == (
        "start_endpoint is not run in -p mode: nobody is there to ask. "
        "A person can do it with 'semantic-agent endpoint up'"
    )
    assert default_registry().run(in_a_run, "stop_endpoint", {}).text == (
        "stop_endpoint is not run here: user is not in the loop to authorize. "
        "User can do it with 'semantic-agent endpoint down'"
    )


def test_only_the_assistant_has_the_tools_that_start_and_stop_an_endpoint() -> None:
    for name in ("start_endpoint", "stop_endpoint"):
        assert [agent.name for agent in AGENTS.values() if name in agent.tools] == ["assistant"]


def test_the_tools_that_need_an_endpoint_say_how_it_is_started() -> None:
    how = (
        "If an endpoint is stopped, ask to start it with start_endpoint; "
        "where you do not have that tool, the user starts it."
    )
    for name in ("query_memory", "sync_memory", "endpoint_status"):
        tool = default_registry().find(name)
        assert tool is not None
        assert tool.description.endswith(how), name


# ----- inspect ----------------------------------------------------------------------------

# An ontology with one of everything that `inspect` has words for: an
# import, a deprecated class and a deprecated property, a formula, a key, a
# chain of properties, and an individual.
PRESS_TTL = """\
@prefix : <http://example.org/press#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://example.org/press> a owl:Ontology ; owl:imports <http://example.org/base> .

:Person a owl:Class ; owl:hasKey ( :email ) .
:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
:Book a owl:Class ; owl:disjointWith :Person .
:Scroll a owl:Class ; owl:deprecated true .

:writes a owl:ObjectProperty , owl:AsymmetricProperty ;
    rdfs:domain :Author ; rdfs:range :Book ; owl:inverseOf :writtenBy .
:writtenBy a owl:ObjectProperty .
:coAuthorOf a owl:ObjectProperty ; owl:propertyChainAxiom ( :writes :writtenBy ) .
:penned a owl:ObjectProperty ; owl:deprecated true ; owl:equivalentProperty :writes .
:email a owl:DatatypeProperty .

:anna a owl:NamedIndividual , :Author .
"""

# What `inspect press` prints, from its fourth line on. (The third line is
# the fingerprint, which the test reads from the ontology.)
PRESS_LISTING = """\
Imports (listed only, not loaded): http://example.org/base
Classes:
  Author  <http://example.org/press#Author>
      subclass of: Person
      subclass of: writes some Book
  Book  <http://example.org/press#Book>
      disjoint with: Person
  Person  <http://example.org/press#Person>
      disjoint with: Book
      key: email
  Scroll  <http://example.org/press#Scroll>  [deprecated]
Properties:
  coAuthorOf (object)  <http://example.org/press#coAuthorOf>
      chain: writes o writtenBy
  email (data)  <http://example.org/press#email>
  penned (object)  <http://example.org/press#penned>  [deprecated]
      equivalent to: writes
  writes (object, asymmetric)  <http://example.org/press#writes>
      domain: Author
      range: Book
      inverse of: writtenBy
      equivalent to: penned
  writtenBy (object)  <http://example.org/press#writtenBy>
      inverse of: writes
Individuals:
  anna  <http://example.org/press#anna>
      types: Author
"""


def take_novel_out(project: Workspace) -> None:
    """Accept a change that takes the class Novel out of the library ontology.

    After it the project keeps a removed list for the ontology, beside the
    file of added statements that it has already.
    """

    graph, fingerprint = project.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(project.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="entity", iri="http://example.org/lib#Novel"),
        project.root,
    )
    accept_proposal(project, propose_remove(project, block.id).id)


def test_inspect_prints_a_summary_then_every_thing_with_its_details(project: Workspace) -> None:
    (project.root / "press.ttl").write_text(PRESS_TTL, encoding="utf-8")
    workspace, _name = add_ontology(Workspace.load(project.root), project.root / "press.ttl")
    fingerprint = workspace.load_snapshot("press").content_hash

    typed = runner.invoke(app, ["inspect", "press", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == (
        "press: 4 classes, 5 properties, 1 individuals\n"
        "Ontology IRI: http://example.org/press\n"
        f"Fingerprint: {fingerprint[:12]}\n" + PRESS_LISTING
    )


def test_inspect_shows_a_person_the_full_paths_of_the_accepted_changes(
    project: Workspace,
) -> None:
    take_novel_out(project)
    expected = what_the_command_should_print(project, "inspect_ontology", {"ontology": "library"})

    typed = runner.invoke(app, ["inspect", "library", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    # The two files that hold the accepted changes, as they are on this disk.
    kept = project.root / ".semantic-space" / "ontologies" / "library"
    assert f"Added statements: {kept / 'accepted.ttl'}\n" in typed.output
    assert f"Removed statements: {kept / 'removed.json'}\n" in typed.output
    # What was accepted shows: Essay was put in, and Novel was taken out.
    assert "library: 2 classes, 0 properties, 0 individuals\n" in typed.output
    assert "  Essay  <http://example.org/lib#Essay>\n" in typed.output
    assert "Novel" not in typed.output


def test_inspect_as_a_tool_gives_a_model_no_full_path_of_the_project(project: Workspace) -> None:
    take_novel_out(project)
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "inspect_ontology", {"ontology": "library"})

    assert result.ok
    # The same lines as a person gets, with the project folder shortened.
    kept = "<workspace>/.semantic-space/ontologies/library"
    assert f"Added statements: {kept}/accepted.ttl\n" in result.text
    assert f"Removed statements: {kept}/removed.json\n" in result.text
    assert str(project.root) not in result.text


def test_inspect_of_a_name_that_is_not_an_ontology_of_the_project_is_an_error(
    project: Workspace,
) -> None:
    typed = runner.invoke(app, ["inspect", "papers", "--project", str(project.root)])

    assert typed.exit_code == 1
    # Nothing is listed; the error names the manifest and what it declares.
    assert typed.output == (
        f"Error: no ontology named 'papers' in {project.manifest} (declared: library)\n"
    )
    assert typed.output == what_the_command_should_print(
        project, "inspect_ontology", {"ontology": "papers"}
    )


def test_inspect_as_a_tool_tells_a_model_which_ontologies_the_project_has(
    project: Workspace,
) -> None:
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "inspect_ontology", {"ontology": "papers"})

    # The same words as a person gets, with the project folder shortened.
    # The model can try again with a name that exists.
    assert not result.ok
    assert result.text == (
        "no ontology named 'papers' in <workspace>/.semantic-space/config.toml (declared: library)"
    )


def test_inspect_of_an_ontology_whose_file_cannot_be_read_is_an_error(
    project: Workspace,
) -> None:
    # The manifest names a file that is not there.
    with project.manifest.open("a", encoding="utf-8") as manifest:
        manifest.write('\n[ontologies.lost]\nsource = "lost.ttl"\n')
    expected = what_the_command_should_print(project, "inspect_ontology", {"ontology": "lost"})

    typed = runner.invoke(app, ["inspect", "lost", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    # Nothing is listed; the error names the file, with its full path.
    assert typed.output.startswith(f"Error: cannot read {project.root / 'lost.ttl'}: ")
    assert typed.output.count("\n") == 1


# ----- run list, run show -----------------------------------------------------------------


def test_run_list_without_runs_prints_what_its_tool_gives(project: Workspace) -> None:
    RunStore(project.runs_dir).path_of(RUN).unlink()
    expected = what_the_command_should_print(project, "list_runs", {})

    typed = runner.invoke(app, ["run", "list", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected == "No runs.\n"


def test_run_show_of_a_run_that_is_not_there_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    expected = what_the_command_should_print(project, "show_run", {"run": "r-0000000000"})

    typed = runner.invoke(app, ["run", "show", "r-0000000000", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert expected.startswith("Error: no run 'r-0000000000' in ")


@pytest.mark.parametrize(
    ("words", "tool", "arguments"),
    [(["run", "list"], "list_runs", {}), (["run", "show", RUN], "show_run", {"run": RUN})],
)
def test_a_run_file_that_cannot_be_read_is_printed_as_the_error_of_the_tool(
    project: Workspace, words: list[str], tool: str, arguments: dict[str, object]
) -> None:
    RunStore(project.runs_dir).path_of(RUN).write_text("not a run", encoding="utf-8")
    expected = what_the_command_should_print(project, tool, arguments)

    typed = runner.invoke(app, [*words, "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert expected.startswith("Error: ")
    assert f"{RUN}.json is not a valid run file:\n" in expected


def test_show_run_tells_a_model_of_a_missing_run_without_the_full_path(
    project: Workspace,
) -> None:
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "show_run", {"run": "r-0000000000"})

    assert not result.ok
    assert result.text.startswith("no run 'r-0000000000' in <workspace>")
    assert str(project.root) not in result.text


# ----- block show, block list -------------------------------------------------------------


def test_block_show_takes_a_block_as_block_list_prints_it(project: Workspace) -> None:
    listed = runner.invoke(app, ["block", "list", "--project", str(project.root)])
    # The first word of a line of the list: the block's id, "@", its version.
    as_listed = listed.output.split()[0]
    assert as_listed.startswith(f"{BOOK_BLOCK}@")
    expected = what_the_command_should_print(project, "show_block", {"block": as_listed})

    typed = runner.invoke(app, ["block", "show", as_listed, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    assert typed.output.startswith(f"Block {as_listed}\n")


def test_block_show_takes_the_version_after_an_option_as_well(project: Workspace) -> None:
    first = take_the_block_about_book(project).latest.version
    a_second_version_of_the_block_about_book(project)
    expected = what_the_command_should_print(
        project, "show_block", {"block": f"{BOOK_BLOCK}@{first}"}
    )

    typed = runner.invoke(
        app, ["block", "show", BOOK_BLOCK, "--version", first, "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected
    # The earlier version is shown, not the latest.
    assert typed.output.startswith(f"Block {BOOK_BLOCK}@{first}\n")


def test_block_show_refuses_a_version_that_is_given_both_ways(project: Workspace) -> None:
    version = take_the_block_about_book(project).latest.version

    typed = runner.invoke(
        app,
        [
            "block",
            "show",
            f"{BOOK_BLOCK}@{version}",
            "--version",
            version,
            "--project",
            str(project.root),
        ],
    )

    assert typed.exit_code == 1
    assert typed.output == "Error: give the version once: as ID@VERSION, or with --version\n"


def a_second_version_of_the_block_about_book(project: Workspace) -> Block:
    """Change what the library says about Book, and take its block again."""

    changed = propose_add(project, "library", ':Book rdfs:label "Book"@en .')
    accept_proposal(project, changed.id)
    return take_the_block_about_book(Workspace.load(project.root))


def test_block_show_lists_every_version_with_its_time_and_its_form(project: Workspace) -> None:
    first = take_the_block_about_book(project).latest
    second = a_second_version_of_the_block_about_book(project).latest
    assert first.version != second.version
    assert form_in_words(second) == "2 statements, can be rewritten"
    expected = what_the_command_should_print(project, "show_block", {"block": BOOK_BLOCK})

    typed = runner.invoke(app, ["block", "show", BOOK_BLOCK, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    # After the block, an empty line, and then the versions: one line each.
    taken = first.captured_at.strftime("%Y-%m-%d %H:%M")
    taken_again = second.captured_at.strftime("%Y-%m-%d %H:%M")
    assert typed.output.endswith(
        "\n\n"
        "All versions, oldest first:\n"
        f"  {first.version}  taken {taken}  ({form_in_words(first)})\n"
        f"  {second.version}  taken {taken_again}  ({form_in_words(second)})\n"
    )


def test_show_block_gives_a_model_the_same_lines_about_the_versions(project: Workspace) -> None:
    a_second_version_of_the_block_about_book(project)
    context = ToolContext(workspace=Workspace.load(project.root))

    for_a_person = default_registry().run_for_a_person(context, "show_block", {"block": BOOK_BLOCK})
    for_a_model = default_registry().run(context, "show_block", {"block": BOOK_BLOCK})

    assert for_a_model.ok
    assert for_a_model.text == for_a_person.text
    assert "\nAll versions, oldest first:\n  " in for_a_model.text


def test_block_show_of_a_block_that_is_not_there_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    expected = what_the_command_should_print(project, "show_block", {"block": "b-0000000000"})

    typed = runner.invoke(app, ["block", "show", "b-0000000000", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    # A person is told the folder in full; a model is not.
    assert typed.output == f"Error: no block 'b-0000000000' in {project.blocks_dir}\n"
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "show_block", {"block": "b-0000000000"})
    assert not for_a_model.ok
    assert str(project.root) not in for_a_model.text


def test_block_show_of_a_version_the_block_does_not_have_says_which_it_has(
    project: Workspace,
) -> None:
    version = take_the_block_about_book(project).latest.version
    expected = what_the_command_should_print(
        project, "show_block", {"block": f"{BOOK_BLOCK}@00000000"}
    )

    typed = runner.invoke(
        app, ["block", "show", f"{BOOK_BLOCK}@00000000", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        f"Error: block {BOOK_BLOCK} has no version '00000000' (it has: {version})\n"
    )


def test_block_list_says_so_when_no_block_is_kept(tmp_path: Path) -> None:
    create_manifest(tmp_path)
    empty = Workspace.load(tmp_path)
    expected = what_the_command_should_print(empty, "list_blocks", {})

    typed = runner.invoke(app, ["block", "list", "--project", str(tmp_path)])

    assert typed.output == expected == "No blocks.\n"
    assert typed.exit_code == 0


# ----- block get --------------------------------------------------------------------------

# The four ways of `block get`, each with the tool it runs and the tool's
# arguments. (`--about Book` is also a row of DOORS: the project holds that
# block already. The others are taken for the first time here.)
WAYS_OF_BLOCK_GET: list[tuple[list[str], str, dict[str, object]]] = [
    (["--about", "Novel"], "get_block_about", {"ontology": "library", "entity": "Novel"}),
    (
        ["--about", "Novel", "--note", "to read it"],
        "get_block_about",
        {"ontology": "library", "entity": "Novel", "note": "to read it"},
    ),
    (["--mentions", "Book"], "get_block_mentions", {"ontology": "library", "entity": "Book"}),
    (
        ["--lines", "5-6"],
        "get_block_lines",
        {"ontology": "library", "first_line": 5, "last_line": 6},
    ),
    (
        ["--query", "SELECT ?s WHERE { ?s a <http://www.w3.org/2002/07/owl#Class> }"],
        "get_block_query",
        {
            "ontology": "library",
            "query": "SELECT ?s WHERE { ?s a <http://www.w3.org/2002/07/owl#Class> }",
        },
    ),
]


@pytest.mark.parametrize(("words", "tool", "arguments"), WAYS_OF_BLOCK_GET)
def test_block_get_takes_a_block_and_prints_what_its_tool_gives(
    project: Workspace, words: list[str], tool: str, arguments: dict[str, object]
) -> None:
    typed = runner.invoke(app, ["block", "get", "library", *words, "--project", str(project.root)])

    # The command took the block for the first time ...
    assert typed.exit_code == 0
    assert typed.output.splitlines()[0].endswith("  (new)")
    # ... so the tool, asked for the same, finds it there, and gives the same text.
    expected = what_the_command_should_print(project, tool, arguments)
    assert expected.splitlines()[0].endswith("  (unchanged)")
    assert typed.output.replace("  (new)\n", "  (unchanged)\n", 1) == expected


def test_block_get_about_a_thing_names_what_was_written_about_it(project: Workspace) -> None:
    graph, _fingerprint = project.load_graph("library")
    written = write_block(
        BlockStore(project.blocks_dir),
        about=[BOOK],
        text="Books are works.",
        ontology="library",
        graph=graph,
    )
    arguments: dict[str, object] = {"ontology": "library", "entity": "Book"}
    expected = what_the_command_should_print(project, "get_block_about", arguments)

    typed = runner.invoke(
        app, ["block", "get", "library", "--about", "Book", "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected
    # A person is told the command that reads the written block ...
    assert typed.output.endswith(
        "\n\nWritten about this (read one with 'semantic-agent block show ID'):\n"
        f"  {written.id}  not verified  Books are works.\n"
    )
    # ... and a model the tool.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "get_block_about", arguments)
    assert for_a_model.text.endswith(
        "\n\nWritten about this (read one with show_block):\n"
        f"  {written.id}  not verified  Books are works."
    )


def test_block_get_of_a_name_that_nothing_has_says_what_to_try(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "entity": "Poem"}
    expected = what_the_command_should_print(project, "get_block_about", arguments)

    typed = runner.invoke(
        app, ["block", "get", "library", "--about", "Poem", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    # What is wrong is said in the same words to a person and to a model.
    # What to do about it differs: a person is told a command ...
    assert typed.output == (
        "Error: nothing is called 'Poem' in ontology 'library'; try 'inspect library'\n"
    )
    # ... and a model a tool.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "get_block_about", arguments)
    assert for_a_model == ToolResult(
        ok=False,
        text=(
            "nothing is called 'Poem' in ontology 'library'. "
            "Use search_entities to find the right name"
        ),
    )


def test_block_get_of_a_name_that_several_things_have_lists_them(project: Workspace) -> None:
    # A property called "book", beside the class "Book": names are compared
    # without regard to upper and lower case.
    added = propose_add(project, "library", ":book a owl:ObjectProperty .")
    accept_proposal(project, added.id)
    arguments: dict[str, object] = {"ontology": "library", "entity": "book"}
    expected = what_the_command_should_print(project, "get_block_mentions", arguments)

    typed = runner.invoke(
        app, ["block", "get", "library", "--mentions", "book", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        "Error: 'book' names several things; use one of these IRIs: "
        "http://example.org/lib#Book, http://example.org/lib#book\n"
    )


# What `block get library --lines SPAN` answers to a span that cannot be.
# The command says it in the words that were typed; the tool is not asked.
@pytest.mark.parametrize(
    ("span", "message"),
    [
        ("abc", "--lines must look like 480-512, not 'abc'"),
        ("6", "--lines must look like 480-512, not '6'"),
        ("0-3", "--lines 0-3: lines are counted from 1"),
        ("6-5", "--lines 6-5: the last line must not be smaller than the first"),
    ],
)
def test_block_get_checks_the_span_of_lines_as_it_was_typed(
    project: Workspace, span: str, message: str
) -> None:
    typed = runner.invoke(
        app, ["block", "get", "library", "--lines", span, "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == f"Error: {message}\n"


def test_block_get_of_lines_the_file_does_not_have_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    arguments: dict[str, object] = {"ontology": "library", "first_line": 5, "last_line": 99}
    expected = what_the_command_should_print(project, "get_block_lines", arguments)

    typed = runner.invoke(
        app, ["block", "get", "library", "--lines", "5-99", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith("Error: lines 5 to 99 are not in ")
    assert typed.output.endswith(", which has 6 lines\n")


def test_block_get_from_a_name_that_is_no_ontology_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    arguments: dict[str, object] = {"ontology": "papers", "entity": "Book"}
    expected = what_the_command_should_print(project, "get_block_about", arguments)

    typed = runner.invoke(
        app, ["block", "get", "papers", "--about", "Book", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith("Error: no ontology named 'papers'")


def test_block_get_wants_exactly_one_of_its_four_ways(project: Workspace) -> None:
    none = runner.invoke(app, ["block", "get", "library", "--project", str(project.root)])
    two = runner.invoke(
        app,
        [
            *["block", "get", "library", "--about", "Book", "--lines", "5-6", "--project"],
            str(project.root),
        ],
    )

    for typed in (none, two):
        assert typed.exit_code == 1
        assert typed.output == (
            "Error: give exactly one of --about, --mentions, --lines and --query\n"
        )


# ----- block combine, block refresh -------------------------------------------------------


def take_the_block_about_novel(project: Workspace) -> None:
    """Take the block of everything the library says about Novel."""

    context = ToolContext(workspace=Workspace.load(project.root))
    arguments: dict[str, object] = {"ontology": "library", "entity": "Novel"}
    taken = default_registry().run_for_a_person(context, "get_block_about", arguments)
    assert taken.ok, taken.text


def test_block_combine_joins_two_blocks_and_prints_what_its_tool_gives(
    project: Workspace,
) -> None:
    take_the_block_about_novel(project)

    typed = runner.invoke(
        app, ["block", "combine", BOOK_BLOCK, NOVEL_BLOCK, "--project", str(project.root)]
    )

    # The command made the joined block ...
    assert typed.exit_code == 0
    assert typed.output.splitlines()[0].endswith("  (new)")
    assert "  title:    About Book + About Novel\n" in typed.output
    # ... so the tool, asked for the same, finds it there, and gives the same text.
    arguments: dict[str, object] = {"blocks": [BOOK_BLOCK, NOVEL_BLOCK]}
    expected = what_the_command_should_print(project, "combine_blocks", arguments)
    assert expected.splitlines()[0].endswith("  (unchanged)")
    assert typed.output.replace("  (new)\n", "  (unchanged)\n", 1) == expected


def test_block_combine_takes_a_block_as_block_list_prints_it(project: Workspace) -> None:
    take_the_block_about_novel(project)
    version = take_the_block_about_book(project).latest.version
    arguments: dict[str, object] = {"blocks": [BOOK_BLOCK, NOVEL_BLOCK]}
    # The two are joined once, so that the joined block is there; asked
    # again, the tool says "(unchanged)", and so should the command.
    what_the_command_should_print(project, "combine_blocks", arguments)
    expected = what_the_command_should_print(project, "combine_blocks", arguments)

    # The first block is named with its version. The version is not used:
    # the joined block is made of the recipes of its parts.
    as_listed = f"{BOOK_BLOCK}@{version}"
    typed = runner.invoke(
        app, ["block", "combine", as_listed, NOVEL_BLOCK, "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected


def test_block_combine_wants_at_least_two_blocks(project: Workspace) -> None:
    kept_before = len(BlockStore(project.blocks_dir).all())

    typed = runner.invoke(app, ["block", "combine", BOOK_BLOCK, "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == "Error: give at least two blocks to combine\n"
    # No copy of the one block was made.
    assert len(BlockStore(project.blocks_dir).all()) == kept_before


def test_block_combine_with_a_block_that_is_not_there_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    arguments: dict[str, object] = {"blocks": [BOOK_BLOCK, "b-0000000000"]}
    expected = what_the_command_should_print(project, "combine_blocks", arguments)

    typed = runner.invoke(
        app, ["block", "combine", BOOK_BLOCK, "b-0000000000", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == f"Error: no block 'b-0000000000' in {project.blocks_dir}\n"


def test_block_refresh_takes_a_block_as_block_list_prints_it(project: Workspace) -> None:
    version = take_the_block_about_book(project).latest.version
    expected = what_the_command_should_print(project, "refresh_block", {"block": BOOK_BLOCK})

    # The version is not used: a refresh is of the block, as it is now.
    typed = runner.invoke(
        app, ["block", "refresh", f"{BOOK_BLOCK}@{version}", "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected
    assert typed.output.splitlines()[0] == f"Block {BOOK_BLOCK}@{version}  (unchanged)"


def test_block_refresh_keeps_a_new_version_when_the_ontology_has_changed(
    project: Workspace,
) -> None:
    changed = propose_add(project, "library", ':Book rdfs:label "Book"@en .')
    accept_proposal(project, changed.id)

    typed = runner.invoke(app, ["block", "refresh", BOOK_BLOCK, "--project", str(project.root)])

    # The command kept the new version ...
    assert typed.exit_code == 0
    assert typed.output.splitlines()[0].endswith("  (new version)")
    # ... so the tool, asked for the same, finds nothing new, and gives the same text.
    expected = what_the_command_should_print(project, "refresh_block", {"block": BOOK_BLOCK})
    assert expected.splitlines()[0].endswith("  (unchanged)")
    assert typed.output.replace("  (new version)\n", "  (unchanged)\n", 1) == expected


def test_block_refresh_of_a_block_that_is_not_there_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    expected = what_the_command_should_print(project, "refresh_block", {"block": "b-0000000000"})

    typed = runner.invoke(app, ["block", "refresh", "b-0000000000", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == f"Error: no block 'b-0000000000' in {project.blocks_dir}\n"


# ----- block write, block revise ----------------------------------------------------------

# What a model is told after it wrote or revised a block, and a person is not.
HOW_IT_IS_KEPT = (
    "This is working material. It is kept in long-term memory only if a person verifies it."
)


def without_the_ids_of_written_blocks(text: str, project: Workspace) -> str:
    """Return ``text`` with the id of every written block of the project replaced by "b-ID".

    A written block gets an id made by chance, so the block a command wrote
    and the block its tool wrote have different ids, and nothing else that
    differs.
    """

    for block in BlockStore(project.blocks_dir).all():
        if block.selector.kind == "written":
            text = text.replace(block.id, "b-ID")
    return text


# Ways of `block write`, each with the arguments of the tool that say the
# same. "FACTS" stands for a Turtle file that the test writes.
FACTS = ':Book rdfs:comment "Printed and bound."@en .\n'
WAYS_OF_BLOCK_WRITE: list[tuple[list[str], dict[str, object]]] = [
    (["--text", "Books are works."], {"text": "Books are works."}),
    (
        [
            "--text",
            "Books are works.",
            "--ontology",
            "library",
            "--about",
            "Book",
            "--about",
            "Novel",
            "--note",
            "from the talk",
        ],
        {
            "text": "Books are works.",
            "ontology": "library",
            "about": ["Book", "Novel"],
            "note": "from the talk",
        },
    ),
    (
        ["--statements", "FACTS", "--ontology", "library"],
        {"statements": FACTS, "ontology": "library"},
    ),
    (
        ["--text", "Books are works.", "--based-on", BOOK_BLOCK],
        {"text": "Books are works.", "based_on": [BOOK_BLOCK]},
    ),
]


@pytest.mark.parametrize(("words", "arguments"), WAYS_OF_BLOCK_WRITE)
def test_block_write_writes_a_block_and_prints_what_its_tool_gives(
    project: Workspace, words: list[str], arguments: dict[str, object]
) -> None:
    facts = project.root / "facts.ttl"
    facts.write_text(FACTS, encoding="utf-8")
    typed_words = [str(facts) if word == "FACTS" else word for word in words]

    typed = runner.invoke(app, ["block", "write", *typed_words, "--project", str(project.root)])
    expected = what_the_command_should_print(project, "write_block", arguments)

    # The command wrote one block and the tool another: two blocks that
    # differ in their id alone.
    assert typed.exit_code == 0
    assert re.match(r"Block b-[0-9a-f]{10}@[0-9a-f]{8}  \(written\)\n", typed.output)
    assert without_the_ids_of_written_blocks(typed.output, project) == (
        without_the_ids_of_written_blocks(expected, project)
    )
    # A person is not told what a model is told at the end.
    assert HOW_IT_IS_KEPT not in typed.output


def test_write_block_tells_a_model_how_the_block_is_kept_and_a_person_nothing(
    project: Workspace,
) -> None:
    context = ToolContext(workspace=Workspace.load(project.root))
    arguments: dict[str, object] = {"text": "Books are works."}

    for_a_model = default_registry().run(context, "write_block", arguments)
    for_a_person = default_registry().run_for_a_person(context, "write_block", arguments)

    assert for_a_model.text.endswith(f"\n\nBooks are works.\n\n{HOW_IT_IS_KEPT}")
    assert for_a_person.text.endswith("\n\nBooks are works.")


def test_block_write_about_a_thing_wants_its_ontology_named(project: Workspace) -> None:
    typed = runner.invoke(
        app,
        [
            "block",
            "write",
            "--text",
            "Books are works.",
            "--about",
            "Book",
            "--project",
            str(project.root),
        ],
    )

    assert typed.exit_code == 1
    assert typed.output == (
        "Error: --about needs --ontology: say which ontology those things belong to\n"
    )


def test_block_write_about_a_name_that_nothing_has_says_what_to_try(project: Workspace) -> None:
    arguments: dict[str, object] = {"text": "Poems.", "ontology": "library", "about": ["Poem"]}
    expected = what_the_command_should_print(project, "write_block", arguments)

    typed = runner.invoke(
        app,
        [
            "block",
            "write",
            "--text",
            "Poems.",
            "--ontology",
            "library",
            "--about",
            "Poem",
            "--project",
            str(project.root),
        ],
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        "Error: nothing is called 'Poem' in ontology 'library'; try 'inspect library'\n"
    )


def test_block_write_says_so_when_the_file_of_statements_cannot_be_read(
    project: Workspace,
) -> None:
    missing = project.root / "no-such-file.ttl"

    typed = runner.invoke(
        app, ["block", "write", "--statements", str(missing), "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == f"Error: cannot read {missing}: No such file or directory\n"


def test_block_write_with_nothing_to_write_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    expected = what_the_command_should_print(project, "write_block", {})

    typed = runner.invoke(app, ["block", "write", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        "Error: give either text or statements for a written block, and not both\n"
    )


def a_written_block(project: Workspace) -> Block:
    """Write a block that says "Books are works." and return it."""

    return write_block(BlockStore(project.blocks_dir), text="Books are works.")


def test_block_revise_gives_a_new_version_and_prints_what_its_tool_gives(
    project: Workspace,
) -> None:
    # Two blocks that say the same: one for the command, one for the tool.
    for_the_command = a_written_block(project)
    for_the_tool = a_written_block(project)
    better = "Books are works, and so are poems."

    typed = runner.invoke(
        app,
        ["block", "revise", for_the_command.id, "--text", better, "--project", str(project.root)],
    )
    expected = what_the_command_should_print(
        project, "revise_block", {"block": for_the_tool.id, "text": better}
    )

    assert typed.exit_code == 0
    assert typed.output.splitlines()[0].endswith("  (new version)")
    assert without_the_ids_of_written_blocks(typed.output, project) == (
        without_the_ids_of_written_blocks(expected, project)
    )
    assert HOW_IT_IS_KEPT not in typed.output
    # The earlier version is kept beside the new one.
    assert len(BlockStore(project.blocks_dir).get(for_the_command.id).versions) == 2


def test_block_revise_reads_the_new_statements_from_a_file(project: Workspace) -> None:
    graph, _fingerprint = project.load_graph("library")
    store = BlockStore(project.blocks_dir)
    written = write_block(
        store, statements=':Book rdfs:comment "Printed."@en .', ontology="library", graph=graph
    )
    facts = project.root / "facts.ttl"
    facts.write_text(FACTS, encoding="utf-8")

    typed = runner.invoke(
        app,
        ["block", "revise", written.id, "--statements", str(facts), "--project", str(project.root)],
    )

    assert typed.exit_code == 0
    assert typed.output.splitlines()[0].endswith("  (new version)")
    assert "Printed and bound." in typed.output


def test_revise_block_tells_a_model_how_the_block_is_kept(project: Workspace) -> None:
    written = a_written_block(project)
    context = ToolContext(workspace=Workspace.load(project.root))

    for_a_model = default_registry().run(
        context, "revise_block", {"block": written.id, "text": "Books are bound works."}
    )

    assert for_a_model.ok
    assert for_a_model.text.endswith(f"\n\nBooks are bound works.\n\n{HOW_IT_IS_KEPT}")


# What `block revise` answers when it cannot give the block a new version:
# the words typed after "block revise", and the tool's arguments that say the same.
def test_block_revise_of_a_block_taken_from_an_ontology_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    arguments: dict[str, object] = {"block": BOOK_BLOCK, "text": "Books."}
    expected = what_the_command_should_print(project, "revise_block", arguments)

    typed = runner.invoke(
        app, ["block", "revise", BOOK_BLOCK, "--text", "Books.", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        f"Error: block {BOOK_BLOCK} was taken from an ontology, so it cannot be revised; "
        "it changes when the ontology changes\n"
    )


def test_block_revise_with_the_same_content_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    written = a_written_block(project)
    arguments: dict[str, object] = {"block": written.id, "text": "Books are works."}
    expected = what_the_command_should_print(project, "revise_block", arguments)

    typed = runner.invoke(
        app,
        [
            "block",
            "revise",
            written.id,
            "--text",
            "Books are works.",
            "--project",
            str(project.root),
        ],
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        f"Error: the new content says the same as block {written.id} already does\n"
    )


# ----- propose add, propose remove, propose replace ---------------------------------------


def without_what_differs_between_two_proposals(text: str) -> str:
    """Return ``text`` with every proposal's id and the minute it was made replaced.

    A proposal gets an id made by chance, so the proposal a command made
    and the one its tool made differ in their id, and may differ in the
    minute; in nothing else.
    """

    text = re.sub(r"p-[0-9a-f]{10}", "p-ID", text)
    return re.sub(r", \d{4}-\d\d-\d\d \d\d:\d\d\n", ", TIME\n", text)


def the_last_lines_for_a_person(output: str) -> str:
    """Return what a command prints below a new proposal, with the id replaced."""

    return without_what_differs_between_two_proposals(output).partition("\n\nNothing has")[2]


POEM = ":Poem a owl:Class ; rdfs:subClassOf :Book .\n"


def test_propose_add_reads_the_file_and_prints_what_its_tool_gives(project: Workspace) -> None:
    file = project.root / "poem.ttl"
    file.write_text(POEM, encoding="utf-8")
    arguments: dict[str, object] = {"ontology": "library", "turtle": POEM, "note": "a poem"}

    typed = runner.invoke(
        app,
        [
            "propose",
            "add",
            "library",
            str(file),
            "--note",
            "a poem",
            "--project",
            str(project.root),
        ],
    )
    expected = what_the_command_should_print(project, "propose_add", arguments)

    assert typed.exit_code == 0
    assert typed.output.startswith("Proposal p-")
    assert without_what_differs_between_two_proposals(typed.output) == (
        without_what_differs_between_two_proposals(expected)
    )
    # Below the proposal a person is told the two commands that decide on it.
    assert the_last_lines_for_a_person(typed.output) == (
        " been changed yet.\n"
        "  to accept: semantic-agent proposal accept p-ID\n"
        "  to reject: semantic-agent proposal reject p-ID\n"
    )


def test_propose_add_reads_the_turtle_that_is_piped_in(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "turtle": POEM}

    typed = runner.invoke(
        app, ["propose", "add", "library", "-", "--project", str(project.root)], input=POEM
    )
    expected = what_the_command_should_print(project, "propose_add", arguments)

    assert typed.exit_code == 0
    assert without_what_differs_between_two_proposals(typed.output) == (
        without_what_differs_between_two_proposals(expected)
    )


def test_propose_add_says_so_when_the_file_cannot_be_read(project: Workspace) -> None:
    missing = project.root / "no-such-file.ttl"

    typed = runner.invoke(
        app, ["propose", "add", "library", str(missing), "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == f"Error: cannot read {missing}: No such file or directory\n"


def test_propose_add_of_what_is_there_already_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    file = project.root / "book.ttl"
    file.write_text(":Book a owl:Class .\n", encoding="utf-8")
    arguments: dict[str, object] = {"ontology": "library", "turtle": ":Book a owl:Class .\n"}
    expected = what_the_command_should_print(project, "propose_add", arguments)

    typed = runner.invoke(
        app, ["propose", "add", "library", str(file), "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == ("Error: nothing to add: ontology 'library' already says all of this\n")


def test_a_model_is_told_after_a_proposal_that_a_person_decides(project: Workspace) -> None:
    context = ToolContext(workspace=Workspace.load(project.root))

    for_a_model = default_registry().run(
        context, "propose_add", {"ontology": "library", "turtle": POEM}
    )

    assert for_a_model.ok
    assert for_a_model.text.endswith(
        "\n\nNothing has been changed. A person has to accept this proposal first."
    )
    assert "semantic-agent proposal accept" not in for_a_model.text


def test_propose_remove_prints_what_its_tool_gives(project: Workspace) -> None:
    # Nothing else refers to Novel, so its block can be taken out as it is.
    take_the_block_about_novel(project)
    arguments: dict[str, object] = {"block": NOVEL_BLOCK, "note": "not needed"}

    typed = runner.invoke(
        app,
        ["propose", "remove", NOVEL_BLOCK, "--note", "not needed", "--project", str(project.root)],
    )
    expected = what_the_command_should_print(project, "propose_remove", arguments)

    assert typed.exit_code == 0
    assert "  change:   remove the statements of a block\n" in typed.output
    assert without_what_differs_between_two_proposals(typed.output) == (
        without_what_differs_between_two_proposals(expected)
    )


def test_propose_remove_of_a_thing_others_refer_to_says_what_to_do(project: Workspace) -> None:
    # Novel is a subclass of Book: one statement elsewhere refers to Book.
    arguments: dict[str, object] = {"block": BOOK_BLOCK}
    expected = what_the_command_should_print(project, "propose_remove", arguments)

    typed = runner.invoke(app, ["propose", "remove", BOOK_BLOCK, "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    # What is wrong is said in the same words to a person and to a model.
    # A person is told a command and an option ...
    what_is_wrong = f"1 statements elsewhere still refer to <{BOOK}>. "
    assert typed.output == (
        f"Error: {what_is_wrong}See them with 'block get library --mentions {BOOK}', "
        "or pass --cascade to remove them as well\n"
    )
    # ... and a model a tool and an argument.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "propose_remove", arguments)
    assert for_a_model == ToolResult(
        ok=False,
        text=(
            f"{what_is_wrong}See them with get_block_mentions, "
            "or set cascade to true to remove them as well"
        ),
    )


def test_propose_remove_with_cascade_prints_what_its_tool_gives(project: Workspace) -> None:
    arguments: dict[str, object] = {"block": BOOK_BLOCK, "cascade": True}

    typed = runner.invoke(
        app, ["propose", "remove", BOOK_BLOCK, "--cascade", "--project", str(project.root)]
    )
    expected = what_the_command_should_print(project, "propose_remove", arguments)

    assert typed.exit_code == 0
    assert without_what_differs_between_two_proposals(typed.output) == (
        without_what_differs_between_two_proposals(expected)
    )


def test_cascade_for_a_block_that_is_not_about_one_thing_is_refused_in_the_readers_words(
    project: Workspace,
) -> None:
    # A block of two lines of the file: it holds statements, not one thing.
    context = ToolContext(workspace=Workspace.load(project.root))
    taken = default_registry().run_for_a_person(
        context, "get_block_lines", {"ontology": "library", "first_line": 5, "last_line": 6}
    )
    assert taken.ok, taken.text
    lines_block = taken.text.split()[1].partition("@")[0]
    arguments: dict[str, object] = {"block": lines_block, "cascade": True}
    expected = what_the_command_should_print(project, "propose_remove", arguments)

    typed = runner.invoke(
        app, ["propose", "remove", lines_block, "--cascade", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    only_applies = "only applies to a block that holds everything about one thing"
    assert typed.output == f"Error: --cascade {only_applies}\n"
    for_a_model = default_registry().run(context, "propose_remove", arguments)
    assert for_a_model == ToolResult(ok=False, text=f"cascade {only_applies}")


def test_propose_replace_reads_the_file_and_prints_what_its_tool_gives(
    project: Workspace,
) -> None:
    rewrite = ':Book a owl:Class ; rdfs:label "Book"@en .\n'
    file = project.root / "book.ttl"
    file.write_text(rewrite, encoding="utf-8")
    arguments: dict[str, object] = {"block": BOOK_BLOCK, "turtle": rewrite}

    typed = runner.invoke(
        app, ["propose", "replace", BOOK_BLOCK, str(file), "--project", str(project.root)]
    )
    expected = what_the_command_should_print(project, "propose_replace", arguments)

    assert typed.exit_code == 0
    assert "  change:   replace a block by a rewritten version\n" in typed.output
    assert without_what_differs_between_two_proposals(typed.output) == (
        without_what_differs_between_two_proposals(expected)
    )


def test_a_proposal_from_a_block_that_is_out_of_date_says_how_to_take_it_again(
    project: Workspace,
) -> None:
    # The ontology says more about Book now than the version of its block
    # that was read before, and that the proposal names.
    version = take_the_block_about_book(project).latest.version
    changed = propose_add(project, "library", ':Book rdfs:label "Book"@en .')
    accept_proposal(project, changed.id)
    as_read = f"{BOOK_BLOCK}@{version}"
    arguments: dict[str, object] = {"block": as_read, "cascade": True}
    expected = what_the_command_should_print(project, "propose_remove", arguments)

    typed = runner.invoke(
        app, ["propose", "remove", as_read, "--cascade", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    what_is_wrong = (
        f"block {BOOK_BLOCK} is not at version {version} any more: the ontology has changed since. "
    )
    assert typed.output == (
        f"Error: {what_is_wrong}Take it again with 'block refresh {BOOK_BLOCK}' "
        "and make the proposal from what it says now\n"
    )
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "propose_remove", arguments)
    assert for_a_model == ToolResult(
        ok=False,
        text=(
            f"{what_is_wrong}Take it again with refresh_block "
            "and make the proposal from what it says now"
        ),
    )


# ----- proposal list, proposal show -------------------------------------------------------


def test_proposal_list_gives_each_proposal_a_line_with_the_time_it_was_made(
    project: Workspace,
) -> None:
    # The project holds one accepted proposal. A second one waits, with a note.
    waiting = propose_add(project, "library", POEM, note="a poem")
    accepted = next(
        proposal
        for proposal in ProposalStore(project.proposals_dir).all()
        if proposal.status == "accepted"
    )
    expected = what_the_command_should_print(project, "list_proposals", {})

    typed = runner.invoke(app, ["proposal", "list", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    # Oldest first. The status and the kind of change are filled out, so
    # that the columns stand below each other.
    made_first = accepted.created_at.strftime("%Y-%m-%d %H:%M")
    made_second = waiting.created_at.strftime("%Y-%m-%d %H:%M")
    assert typed.output == (
        f"{accepted.id}  accepted  library  add      {made_first}\n"
        f"{waiting.id}  proposed  library  add      {made_second}  a poem\n"
    )
    # A model is given the same lines.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "list_proposals", {})
    assert for_a_model.text + "\n" == typed.output


def test_proposal_list_refuses_a_word_that_is_no_status(project: Workspace) -> None:
    typed = runner.invoke(
        app, ["proposal", "list", "--status", "pending", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == (
        "Error: --status must be proposed, accepted or rejected, not 'pending'\n"
    )


def test_proposal_list_says_so_when_no_proposal_has_that_status(project: Workspace) -> None:
    expected = what_the_command_should_print(project, "list_proposals", {"status": "proposed"})

    typed = runner.invoke(
        app, ["proposal", "list", "--status", "proposed", "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected == "No proposals.\n"


def test_proposal_show_of_one_that_waits_says_how_to_accept_it(project: Workspace) -> None:
    waiting = propose_add(project, "library", POEM)
    expected = what_the_command_should_print(project, "show_proposal", {"proposal": waiting.id})

    typed = runner.invoke(app, ["proposal", "show", waiting.id, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    # A person is told the command that accepts it ...
    assert typed.output.endswith(f"\n\nTo accept it: semantic-agent proposal accept {waiting.id}\n")
    # ... and a model that it could be accepted, which is not the model's to do.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "show_proposal", {"proposal": waiting.id})
    assert for_a_model.text.endswith("\n\nNot decided yet. It can be accepted as it is.")
    assert "semantic-agent proposal accept" not in for_a_model.text


def test_proposal_show_of_one_that_cannot_be_accepted_says_why_in_the_readers_words(
    project: Workspace,
) -> None:
    # A proposal to rewrite Book, made from its block as it was read. Then
    # the ontology comes to say more about Book, so the block is out of date.
    version = take_the_block_about_book(project).latest.version
    rewrite = ':Book a owl:Class ; rdfs:comment "Printed."@en .'
    stale = propose_replace(project, f"{BOOK_BLOCK}@{version}", rewrite)
    changed = propose_add(project, "library", ':Book rdfs:label "Book"@en .')
    accept_proposal(project, changed.id)
    expected = what_the_command_should_print(project, "show_proposal", {"proposal": stale.id})

    typed = runner.invoke(app, ["proposal", "show", stale.id, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    what_is_wrong = (
        f"block {BOOK_BLOCK} is not at version {version} any more: the ontology has changed since. "
    )
    assert typed.output.endswith(
        f"\n\nCannot be accepted as it is: {what_is_wrong}"
        f"Take it again with 'block refresh {BOOK_BLOCK}' "
        "and make the proposal from what it says now\n"
    )
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "show_proposal", {"proposal": stale.id})
    assert for_a_model.text.endswith(
        f"\n\nNot decided yet. Cannot be accepted as it is: {what_is_wrong}"
        "Take it again with refresh_block and make the proposal from what it says now"
    )


def test_proposal_show_of_an_accepted_one_says_who_when_and_the_fingerprints(
    project: Workspace,
) -> None:
    accepted = next(
        proposal
        for proposal in ProposalStore(project.proposals_dir).all()
        if proposal.status == "accepted"
    )
    assert accepted.decided_at is not None
    expected = what_the_command_should_print(project, "show_proposal", {"proposal": accepted.id})

    typed = runner.invoke(app, ["proposal", "show", accepted.id, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    decided = accepted.decided_at.strftime("%Y-%m-%d %H:%M")
    assert typed.output.endswith(
        f"\n\nAccepted by command line, {decided}\n"
        "  fingerprint of the ontology: "
        f"{accepted.fingerprint_before[:12]} -> {accepted.fingerprint_after[:12]}\n"
    )
    # A model is given the same lines.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "show_proposal", {"proposal": accepted.id})
    assert for_a_model.text + "\n" == typed.output


def test_proposal_show_of_a_rejected_one_gives_the_reason_on_a_line_of_its_own(
    project: Workspace,
) -> None:
    turned_down = propose_add(project, "library", POEM)
    rejected = reject_proposal(project, turned_down.id, reason="not a book", decided_by="ann")
    assert rejected.decided_at is not None
    expected = what_the_command_should_print(project, "show_proposal", {"proposal": rejected.id})

    typed = runner.invoke(app, ["proposal", "show", rejected.id, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    decided = rejected.decided_at.strftime("%Y-%m-%d %H:%M")
    assert typed.output.endswith(f"\n\nRejected by ann, {decided}\n  reason: not a book\n")


def test_proposal_show_of_a_proposal_that_is_not_there_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    expected = what_the_command_should_print(project, "show_proposal", {"proposal": "p-0000000000"})

    typed = runner.invoke(app, ["proposal", "show", "p-0000000000", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith("Error: no proposal 'p-0000000000'")


# ----- memory query -----------------------------------------------------------------------
#
# The fixtures ``driver``, ``endpoint_workspace`` (one endpoint, called "main")
# and ``oxigraph_installed`` come from ``conftest.py``.

# A question the memory can always answer: is anything in it?
IS_ANYTHING_THERE = "ASK { GRAPH ?g { ?s ?p ?o } }"


@pytest.mark.usefixtures("oxigraph_installed")
def test_memory_query_asks_the_running_endpoint_and_prints_what_its_tool_gives(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    driver.start()  # the fixture stops it again after the test
    arguments: dict[str, object] = {"query": IS_ANYTHING_THERE}
    expected = what_the_command_should_print(endpoint_workspace, "query_memory", arguments)

    typed = runner.invoke(
        app, ["memory", "query", IS_ANYTHING_THERE, "--project", str(endpoint_workspace.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected


@pytest.mark.usefixtures("oxigraph_installed")
def test_memory_query_hands_the_endpoint_and_the_limit_to_its_tool(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    driver.start()
    every_graph = "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } }"
    arguments: dict[str, object] = {"query": every_graph, "limit": 1, "endpoint": "main"}
    expected = what_the_command_should_print(endpoint_workspace, "query_memory", arguments)

    typed = runner.invoke(
        app,
        [
            "memory",
            "query",
            every_graph,
            "--limit",
            "1",
            "--endpoint",
            "main",
            "--project",
            str(endpoint_workspace.root),
        ],
    )

    assert typed.exit_code == 0
    assert typed.output == expected


def test_memory_query_of_an_endpoint_that_is_not_running_says_who_starts_it(
    endpoint_workspace: Workspace,
) -> None:
    arguments: dict[str, object] = {"query": IS_ANYTHING_THERE}
    expected = what_the_command_should_print(endpoint_workspace, "query_memory", arguments)

    typed = runner.invoke(
        app, ["memory", "query", IS_ANYTHING_THERE, "--project", str(endpoint_workspace.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    # A person is told the command that starts it ...
    assert typed.output == (
        "Error: endpoint 'main' is not running; start it with 'semantic-agent endpoint up'\n"
    )
    # ... and a model the tool with which it asks for that, and who else can.
    context = ToolContext(workspace=Workspace.load(endpoint_workspace.root))
    for_a_model = default_registry().run(context, "query_memory", arguments)
    assert for_a_model == ToolResult(ok=False, text=NOT_RUNNING_FOR_A_MODEL)


def test_memory_query_in_a_project_with_several_endpoints_wants_one_named(
    tmp_path: Path,
) -> None:
    write_manifest(
        tmp_path,
        '[endpoints.zeta]\nkind = "managed"\nport = 9001\n'
        '[endpoints.alpha]\nkind = "managed"\nport = 9002\n',
    )
    several = Workspace.load(tmp_path)
    arguments: dict[str, object] = {"query": IS_ANYTHING_THERE}
    expected = what_the_command_should_print(several, "query_memory", arguments)

    typed = runner.invoke(app, ["memory", "query", IS_ANYTHING_THERE, "--project", str(tmp_path)])

    assert typed.exit_code == 1
    assert typed.output == expected
    # A person names it with an option, a model with an argument.
    several_endpoints = "the workspace has several endpoints; say which with "
    assert typed.output == f"Error: {several_endpoints}--endpoint: alpha, zeta\n"
    for_a_model = default_registry().run(ToolContext(workspace=several), "query_memory", arguments)
    assert for_a_model == ToolResult(
        ok=False, text=f"{several_endpoints}the argument endpoint: alpha, zeta"
    )
    # Named, the endpoint is found: what is wrong now is that it is not running.
    named = default_registry().run(
        ToolContext(workspace=several), "query_memory", {**arguments, "endpoint": "alpha"}
    )
    assert named.text.startswith("endpoint 'alpha' is not running")


def test_memory_query_of_a_name_that_is_no_endpoint_prints_the_error_of_its_tool(
    endpoint_workspace: Workspace,
) -> None:
    arguments: dict[str, object] = {"query": IS_ANYTHING_THERE, "endpoint": "other"}
    expected = what_the_command_should_print(endpoint_workspace, "query_memory", arguments)

    typed = runner.invoke(
        app,
        [
            "memory",
            "query",
            IS_ANYTHING_THERE,
            "--endpoint",
            "other",
            "--project",
            str(endpoint_workspace.root),
        ],
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert "other" in typed.output


def test_memory_query_wants_a_limit_of_one_or_more(endpoint_workspace: Workspace) -> None:
    typed = runner.invoke(
        app,
        [
            "memory",
            "query",
            IS_ANYTHING_THERE,
            "--limit",
            "0",
            "--project",
            str(endpoint_workspace.root),
        ],
    )

    assert typed.exit_code == 1
    assert typed.output == "Error: --limit must be 1 or more\n"


def test_query_memory_takes_a_limit_as_large_as_a_person_may_type(
    endpoint_workspace: Workspace,
) -> None:
    context = ToolContext(workspace=Workspace.load(endpoint_workspace.root))

    result = default_registry().run(
        context, "query_memory", {"query": IS_ANYTHING_THERE, "limit": 5000}
    )

    # The limit is taken: what is wrong is that the endpoint is not running.
    assert result.text.startswith("endpoint 'main' is not running")


# ----- schema -----------------------------------------------------------------------------


def test_schema_finds_a_class_whose_name_a_property_has_as_well(project: Workspace) -> None:
    # A property called "book", beside the class "Book": names are compared
    # without regard to upper and lower case. A schema is of a class, so
    # the property is not in the way.
    added = propose_add(project, "library", ":book a owl:ObjectProperty .")
    accept_proposal(project, added.id)
    arguments: dict[str, object] = {"ontology": "library", "class_name": "book"}
    expected = what_the_command_should_print(project, "class_schema", arguments)

    typed = runner.invoke(app, ["schema", "library", "book", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    assert f'"iri": "{BOOK}"' in typed.output
    # A model gets the same schema.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "class_schema", arguments)
    assert for_a_model.ok
    assert for_a_model.text + "\n" == typed.output


def test_schema_of_a_name_that_no_class_has_says_what_to_try(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "class_name": "Poem"}
    expected = what_the_command_should_print(project, "class_schema", arguments)

    typed = runner.invoke(app, ["schema", "library", "Poem", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    # What is wrong is said in the same words to a person and to a model.
    # What to do about it differs: a person is told a command ...
    assert typed.output == (
        "Error: no class is called 'Poem' in ontology 'library'; "
        "run 'inspect library' to list them\n"
    )
    # ... and a model a tool.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "class_schema", arguments)
    assert for_a_model == ToolResult(
        ok=False,
        text=(
            "no class is called 'Poem' in ontology 'library'. "
            "Use search_entities to find the right name"
        ),
    )


def test_schema_of_a_property_says_that_no_class_is_called_that(project: Workspace) -> None:
    added = propose_add(project, "library", ":writtenBy a owl:ObjectProperty .")
    accept_proposal(project, added.id)

    typed = runner.invoke(app, ["schema", "library", "writtenBy", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == (
        "Error: no class is called 'writtenBy' in ontology 'library'; "
        "run 'inspect library' to list them\n"
    )


def test_schema_of_a_name_that_several_classes_have_lists_them(project: Workspace) -> None:
    # A second class with the label "Book", in another namespace.
    added = propose_add(
        project, "library", '<http://example.org/shop#Volume> a owl:Class ; rdfs:label "Book" .'
    )
    accept_proposal(project, added.id)
    arguments: dict[str, object] = {"ontology": "library", "class_name": "Book"}
    expected = what_the_command_should_print(project, "class_schema", arguments)

    typed = runner.invoke(app, ["schema", "library", "Book", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith("Error: 'Book' names several classes; use one of these IRIs: ")
    assert BOOK in typed.output
    assert "http://example.org/shop#Volume" in typed.output


def test_schema_of_a_name_that_is_no_ontology_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    arguments: dict[str, object] = {"ontology": "papers", "class_name": "Book"}
    expected = what_the_command_should_print(project, "class_schema", arguments)

    typed = runner.invoke(app, ["schema", "papers", "Book", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith("Error: no ontology named 'papers'")


# ----- ontologies, search, describe, tree -------------------------------------------------


def test_ontologies_says_so_in_a_project_that_has_none(tmp_path: Path) -> None:
    create_manifest(tmp_path)
    empty = Workspace.load(tmp_path)
    expected = what_the_command_should_print(empty, "list_ontologies", {})

    typed = runner.invoke(app, ["ontologies", "--project", str(tmp_path)])

    assert typed.exit_code == 0
    assert typed.output == expected == "The workspace has no ontologies.\n"


def test_ontologies_gives_each_ontology_a_line_with_its_size(project: Workspace) -> None:
    typed = runner.invoke(app, ["ontologies", "--project", str(project.root)])

    assert typed.exit_code == 0
    # Book, Novel, and Essay, which an accepted proposal added.
    assert typed.output == "library: 3 classes, 0 properties, 0 individuals  <no IRI>\n"


def test_search_takes_every_word_after_the_ontology_as_a_search_word(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "text": "novel book"}
    expected = what_the_command_should_print(project, "search_entities", arguments)

    # Two words, typed without quotes: a thing is found if it shares one of them.
    typed = runner.invoke(
        app, ["search", "library", "novel", "book", "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert typed.output == expected
    # Each shares one word of the two, and the two words are as rare as each
    # other: half. Things with the same score come in order of their names.
    assert typed.output == f"0.50  class  Book  <{BOOK}>\n0.50  class  Novel  <{NOVEL}>\n"


def test_search_says_how_to_see_more_in_the_readers_words(project: Workspace) -> None:
    # Book and Novel each share a word with what is typed; one of the two is shown.
    arguments: dict[str, object] = {"ontology": "library", "text": "book novel", "limit": 1}
    expected = what_the_command_should_print(project, "search_entities", arguments)

    typed = runner.invoke(
        app,
        ["search", "library", "book", "novel", "--limit", "1", "--project", str(project.root)],
    )

    assert typed.exit_code == 0
    assert typed.output == expected
    # A person is told the option ...
    assert typed.output == (
        f"0.50  class  Book  <{BOOK}>\n... and 1 more; raise --limit to see them\n"
    )
    # ... and a model the argument.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "search_entities", arguments)
    assert for_a_model.text == (
        f"0.50  class  Book  <{BOOK}>\n... and 1 more; raise 'limit' to see them"
    )


def test_search_says_so_when_nothing_matches(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "text": "zebra"}
    expected = what_the_command_should_print(project, "search_entities", arguments)

    typed = runner.invoke(app, ["search", "library", "zebra", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected == "Nothing in 'library' matches 'zebra'.\n"


@pytest.mark.parametrize("limit", ["0", "201"])
def test_search_wants_a_limit_the_tool_takes(project: Workspace, limit: str) -> None:
    typed = runner.invoke(
        app, ["search", "library", "book", "--limit", limit, "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == "Error: --limit must be between 1 and 200\n"


def test_describe_names_what_was_written_about_the_thing(project: Workspace) -> None:
    graph, _fingerprint = project.load_graph("library")
    written = write_block(
        BlockStore(project.blocks_dir),
        about=[BOOK],
        text="Books are works.",
        ontology="library",
        graph=graph,
    )
    arguments: dict[str, object] = {"ontology": "library", "entity": "Book"}
    expected = what_the_command_should_print(project, "describe_entity", arguments)

    typed = runner.invoke(app, ["describe", "library", "Book", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    assert typed.output.startswith(f"class Book  <{BOOK}>\n")
    assert "  subclasses: Novel\n" in typed.output
    assert typed.output.endswith(
        "\n\nWritten about this (read one with 'semantic-agent block show ID'):\n"
        f"  {written.id}  not verified  Books are works.\n"
    )


def test_describe_of_a_name_that_nothing_has_says_what_to_try(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "entity": "Poem"}
    expected = what_the_command_should_print(project, "describe_entity", arguments)

    typed = runner.invoke(app, ["describe", "library", "Poem", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        "Error: nothing is called 'Poem' in ontology 'library'; try 'inspect library'\n"
    )


def test_tree_draws_the_hierarchy_and_names_the_classes_that_stand_alone(
    project: Workspace,
) -> None:
    typed = runner.invoke(app, ["tree", "library", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == (
        "Book\n  Novel\n\nClasses with no parent and nothing below them (1): Essay\n"
    )


def test_tree_says_how_to_see_more_levels_in_the_readers_words(project: Workspace) -> None:
    arguments: dict[str, object] = {"ontology": "library", "levels": 1}
    expected = what_the_command_should_print(project, "class_tree", arguments)

    typed = runner.invoke(app, ["tree", "library", "--levels", "1", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    shown = "Shown: the first 1 of 2 levels, 1 of 2 classes. To see more, "
    # A person is told the options ...
    assert f"\n\n{shown}name a class with --root, or raise --levels or --limit.\n" in typed.output
    # ... and a model the arguments.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "class_tree", arguments)
    assert f"\n\n{shown}name a class as 'root', or raise 'levels' or 'limit'." in for_a_model.text


def test_tree_says_how_to_find_the_classes_it_does_not_name(project: Workspace) -> None:
    # Two more classes that stand alone, beside Essay.
    added = propose_add(project, "library", ":Play a owl:Class . :Poem a owl:Class .")
    accept_proposal(project, added.id)
    arguments: dict[str, object] = {"ontology": "library", "limit": 1}
    expected = what_the_command_should_print(project, "class_tree", arguments)

    typed = runner.invoke(app, ["tree", "library", "--limit", "1", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    alone = "Classes with no parent and nothing below them (3): Essay, and 2 more; "
    # A person is told the command that finds them ...
    assert typed.output.endswith(
        f"{alone}'semantic-agent search library WORDS' finds any of them\n"
    )
    # ... and a model the tool.
    context = ToolContext(workspace=Workspace.load(project.root))
    for_a_model = default_registry().run(context, "class_tree", arguments)
    assert for_a_model.text.endswith(f"{alone}search_entities finds any of them")


def test_tree_under_a_thing_that_is_not_a_class_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    added = propose_add(project, "library", ":writtenBy a owl:ObjectProperty .")
    accept_proposal(project, added.id)
    arguments: dict[str, object] = {"ontology": "library", "root": "writtenBy"}
    expected = what_the_command_should_print(project, "class_tree", arguments)

    typed = runner.invoke(
        app, ["tree", "library", "--root", "writtenBy", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output == (
        "Error: <http://example.org/lib#writtenBy> is not a class, "
        "so it has no place in the class hierarchy\n"
    )


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--levels", "0", "--levels must be 1 or more"),
        ("--limit", "0", "--limit must be between 1 and 3000"),
        ("--limit", "3001", "--limit must be between 1 and 3000"),
    ],
)
def test_tree_wants_numbers_the_tool_takes(
    project: Workspace, option: str, value: str, message: str
) -> None:
    typed = runner.invoke(app, ["tree", "library", option, value, "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == f"Error: {message}\n"


# ----- proposal accept, proposal reject -------------------------------------------------------
#
# The two commands run the tools accept_proposal and reject_proposal. Typed
# by the user, they are the user's decision: no question is asked.


def test_proposal_accept_carries_the_change_out_and_says_what_changed(project: Workspace) -> None:
    waiting = propose_add(project, "library", POEM)

    typed = runner.invoke(app, ["proposal", "accept", waiting.id, "--project", str(project.root)])

    accepted = ProposalStore(project.proposals_dir).get(waiting.id)
    assert typed.exit_code == 0
    assert typed.output == (
        f"Accepted {waiting.id}. Ontology 'library' has changed:\n"
        f"  fingerprint: {accepted.fingerprint_before[:12]} -> {accepted.fingerprint_after[:12]}\n"
        f"  added statements:   {project.ontology_overlay('library')}\n"
        "No endpoint is running; it is brought up to date by 'endpoint up'.\n"
    )
    # No name is set, so it is recorded as the user's decision; nobody asked for it.
    assert accepted.status == "accepted"
    assert accepted.decided_by == "User"
    assert accepted.asked_by == ""
    assert accepted.mode == ""


def test_proposal_accept_records_the_name_given_with_by(project: Workspace) -> None:
    waiting = propose_add(project, "library", POEM)

    typed = runner.invoke(
        app, ["proposal", "accept", waiting.id, "--by", "ann", "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert ProposalStore(project.proposals_dir).get(waiting.id).decided_by == "ann"


def test_proposal_reject_keeps_the_reason_and_says_that_nothing_changed(project: Workspace) -> None:
    waiting = propose_add(project, "library", POEM)

    typed = runner.invoke(
        app,
        [
            "proposal",
            "reject",
            waiting.id,
            "--reason",
            "not a book",
            "--project",
            str(project.root),
        ],
    )

    rejected = ProposalStore(project.proposals_dir).get(waiting.id)
    assert typed.exit_code == 0
    assert typed.output == (
        f"Rejected {waiting.id}. Ontology 'library' is unchanged.\n"
        "No endpoint is running; it is brought up to date by 'endpoint up'.\n"
    )
    assert rejected.status == "rejected"
    assert rejected.reason == "not a book"
    assert rejected.decided_by == "User"


def test_proposal_accept_of_a_proposal_that_is_not_there_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    typed = runner.invoke(
        app, ["proposal", "accept", "p-0000000000", "--project", str(project.root)]
    )

    assert typed.exit_code == 1
    assert typed.output.startswith("Error: no proposal 'p-0000000000'")


def test_the_tools_that_decide_name_their_commands_and_their_levels() -> None:
    for name, command in (
        ("accept_proposal", "proposal accept"),
        ("reject_proposal", "proposal reject"),
        ("verify_block", "block verify"),
        ("unverify_block", "block unverify"),
    ):
        tool = default_registry().find(name)
        assert tool is not None
        assert tool.effect == "decide"
        assert tool.command == command
        # Asked for in a chat, judged in auto mode, never run where nobody is.
        assert [level_of(tool, mode) for mode in MODES] == ["ask", "judge", "never"]


# ----- block verify, block unverify -------------------------------------------------------
#
# The two commands run the tools verify_block and unverify_block. Typed by
# the user, they are the user's decision: no question is asked.


def test_block_verify_keeps_the_block_and_says_what_the_endpoint_holds(project: Workspace) -> None:
    version = take_the_block_about_book(project).latest.version

    typed = runner.invoke(app, ["block", "verify", BOOK_BLOCK, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == (
        f"Verified {BOOK_BLOCK}@{version}: About Book\n"
        "No endpoint is running; long-term memory is updated by 'endpoint up'.\n"
    )
    # No name is set, so it is the user's; nobody asked for it.
    verified = BlockStore(project.blocks_dir).get(BOOK_BLOCK).latest
    assert verified.verified
    assert (verified.verified_by, verified.asked_by, verified.mode) == ("User", "", "")


def test_block_verify_records_the_name_given_with_by(project: Workspace) -> None:
    typed = runner.invoke(
        app, ["block", "verify", BOOK_BLOCK, "--by", "ann", "--project", str(project.root)]
    )

    assert typed.exit_code == 0
    assert BlockStore(project.blocks_dir).get(BOOK_BLOCK).latest.verified_by == "ann"


def test_block_unverify_takes_the_block_out_again(project: Workspace) -> None:
    version = take_the_block_about_book(project).latest.version
    verify_block(BlockStore(project.blocks_dir), BOOK_BLOCK, by="ann")

    typed = runner.invoke(app, ["block", "unverify", BOOK_BLOCK, "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == (
        f"No longer verified: {BOOK_BLOCK}@{version}: About Book\n"
        "No endpoint is running; long-term memory is updated by 'endpoint up'.\n"
    )
    assert not BlockStore(project.blocks_dir).get(BOOK_BLOCK).latest.verified


def test_block_verify_of_what_is_verified_already_prints_the_error_of_its_tool(
    project: Workspace,
) -> None:
    version = take_the_block_about_book(project).latest.version
    verify_block(BlockStore(project.blocks_dir), BOOK_BLOCK, by="ann")

    typed = runner.invoke(app, ["block", "verify", BOOK_BLOCK, "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == (f"Error: block {BOOK_BLOCK}@{version} is already verified (by ann)\n")


# ----- the debug mode ---------------------------------------------------------------------


def test_the_debug_log_says_where_an_error_of_a_tool_came_from(project: Workspace) -> None:
    # A line written into the change log by hand, which is not a decision.
    with project.change_log.open("a", encoding="utf-8") as stream:
        stream.write("not a decision\n")

    typed = runner.invoke(app, ["--debug", "proposal", "history", "--project", str(project.root)])

    # The command says what is wrong. In debug mode, the lines that follow
    # name the function that found it, though the error was raised inside
    # a tool and reached the command only as words.
    assert typed.exit_code == 1
    assert "Error: " in typed.output
    assert "show_history raised:" in typed.output
    assert "in read_change_log" in typed.output
