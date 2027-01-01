"""Tests for a model that is reached through the ``claude`` or the ``codex`` program.

No real program is started: a stand-in of the same name is put first on the
``PATH`` (``program_standin.py``). It is a separate program that reads its
command line, uses our tools through MCP with the real library, and prints
events as the real program does. What its "model" says and does is fixed in
advance, so a whole chat runs without anything being sent anywhere.

The tests check what the code promises: that the model's tool calls are
carried out by our own loop (so that the limits and the record hold), what
the program is told on its command line, and that a failure is reported in
words that say what to do.
"""

import json
import logging
import os
import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from conftest import write_models_file
from program_standin import (
    CLAUDE_MODEL,
    CLAUDE_SESSION,
    CODEX_THREAD,
    Standin,
    install,
)
from semantic_agent.agents import (
    AGENTS,
    FINISH,
    Exchange,
    Limits,
    ProviderError,
    ToolAnswer,
    ToolCall,
    ToolSpec,
    instructions_for,
    provider_for,
    run_agent,
)
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.claude_code_provider import ClaudeCode
from semantic_agent.agents.codex_provider import Codex
from semantic_agent.agents.program_provider import ProgramProvider, _meant
from semantic_agent.cli import app
from semantic_agent.settings import ModelConfig, describe_model
from semantic_agent.tools import default_registry
from semantic_agent.workspace import Workspace, manifest_path, write_manifest

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""

# The two steps most tests script: the model looks something up, then answers.
LOOK_UP = {"call": "search_entities", "arguments": {"ontology": "library", "text": "novel"}}
ANSWER = {"say": "Novel is a kind of Book."}

# A correct result for the explorer agent.
GOOD_ANSWER = {"answer": "Novel is the only kind of Book.", "terms": [NS + "Novel", NS + "Book"]}


def a_workspace(folder: Path, provider: str, model: str = "model-1") -> Workspace:
    """Make a project whose only declared model is reached through a program."""

    folder.mkdir()
    (folder / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(folder, '[ontologies.library]\nsource = "library.ttl"\n')
    write_models_file(folder, f'[models.plan]\nprovider = "{provider}"\nmodel = "{model}"\n')
    return Workspace.load(folder)


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project whose model is reached through the ``claude`` program."""

    return a_workspace(tmp_path / "project", "claude-code")


@pytest.fixture
def codex_workspace(tmp_path: Path) -> Workspace:
    """A project whose model is reached through the ``codex`` program."""

    return a_workspace(tmp_path / "project", "codex")


def a_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, script: list[list[dict[str, Any]]]
) -> Standin:
    """Install a stand-in for the program ``name``, and put it first on the ``PATH``."""

    standin = install(tmp_path / f"standin-{name}", name, script)
    monkeypatch.setenv("PATH", standin.path_with_it_first())
    return standin


class Person:
    """Stands in for the terminal: keeps what is shown, and what was written piece by piece."""

    def __init__(self) -> None:
        self.shown: list[str] = []
        self.pieces: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, _question: str) -> str:
        return ""

    @property
    def screen(self) -> str:
        return "\n".join(self.shown)


def start_chat(
    workspace: Workspace, person: Person, *, limits: Limits | None = None, live: bool = False
) -> ChatSession:
    """Start a chat with the project's model: the real provider, and a stand-in program.

    With ``live``, the chat's output can show words while they are written.
    """

    io = ChatIO(show=person.show, ask=person.ask)
    if live:
        io = ChatIO(show=person.show, ask=person.ask, writing=person.pieces.append)
    return ChatSession(
        workspace, AGENTS["assistant"], default_registry(), io, person="ann", limits=limits
    )


def option(arguments: list[str], name: str) -> str:
    """Return the value that follows the option ``name`` on a command line."""

    return arguments[arguments.index(name) + 1]


def codex_settings(arguments: list[str]) -> dict[str, Any]:
    """Return the settings a ``codex`` command line carries: each ``-c KEY=VALUE``."""

    settings = {}
    for index, argument in enumerate(arguments):
        if argument == "-c":
            key, _equals, value = arguments[index + 1].partition("=")
            settings[key] = tomllib.loads(f"value = {value}")["value"]
    return settings


# ----- a chat through the claude program ----------------------------------------------


def test_a_question_is_looked_up_and_answered(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[LOOK_UP, ANSWER]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Is there a class for novels?")

    # The person sees the tool that was used, and the answer.
    assert any("search_entities" in line and line.endswith("ok") for line in person.shown)
    assert person.shown[-1] == "Novel is a kind of Book."
    # The tool was carried out here, by our own loop: the record holds the
    # call, its arguments and its answer, as for every other model.
    first, second = chat.record.steps
    (call,) = first.calls
    assert (call.name, call.arguments["text"], call.ok) == ("search_entities", "novel", True)
    assert call.answer == f"1.00  class  Novel  <{NS}Novel>"
    assert (first.stop, second.stop) == ("tools", "end")
    assert second.reply == "Novel is a kind of Book."
    # And the program's model was given that same answer, through MCP.
    assert claude.seen("answer") == [{"what": "answer", "failed": False, "text": call.answer}]


def test_the_claude_program_is_told_what_it_needs(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    chat = start_chat(workspace, Person())

    chat.handle("Is there a class for novels?")

    (start,) = claude.seen("start")
    arguments = start["argv"]
    # One message, answered and done, with the events as lines of JSON.
    assert arguments[:5] == [
        "--print",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    assert option(arguments, "--model") == "model-1"
    # No effort is set for the model: the program is handed none, and its own holds.
    assert "--effort" not in arguments
    # Our instructions take the place of the program's own.
    assert option(arguments, "--system-prompt") == instructions_for("assistant", ending="chat")
    # None of the program's own tools, and no MCP server but ours.
    assert option(arguments, "--tools") == ""
    assert "--strict-mcp-config" in arguments
    servers = json.loads(option(arguments, "--mcp-config"))["mcpServers"]
    assert list(servers) == ["semantic-agent"]
    assert servers["semantic-agent"]["args"][:2] == ["-m", "semantic_agent.agents.program_tools"]
    # Our tools may be used without asking: nobody could answer.
    allowed = option(arguments, "--allowedTools").split(",")
    assert allowed == [f"mcp__semantic-agent__{name}" for name in AGENTS["assistant"].tools]
    # A new conversation names no earlier one.
    assert "--resume" not in arguments
    # The message is not on the command line. It arrives on standard input:
    # the briefing on the project, then what the person typed.
    assert "Is there a class for novels?" not in arguments
    assert "Ontology library" in start["stdin"]
    assert start["stdin"].endswith("Is there a class for novels?")


def test_the_program_is_offered_the_assistants_tools_and_no_others(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    chat = start_chat(workspace, Person())

    chat.handle("Hello")

    # What the MCP server it was told to start offers, asked with the real library.
    (tools,) = claude.seen("tools")
    assert tools["names"] == list(AGENTS["assistant"].tools)


def test_the_next_message_goes_on_with_the_same_conversation(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER], [{"say": "You're welcome."}]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Is there a class for novels?")
    chat.handle("Thanks!")

    _first, second = claude.seen("start")
    # The second run names the conversation the program began in the first.
    assert option(second["argv"], "--resume") == CLAUDE_SESSION
    # The program keeps the conversation, so only the new message is sent.
    assert second["stdin"] == "Thanks!"
    assert person.shown[-1] == "You're welcome."


def test_words_are_shown_while_they_are_written(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    person = Person()
    chat = start_chat(workspace, person, live=True)

    chat.handle("Is there a class for novels?")

    assert person.pieces == ["Novel ", "is ", "a ", "kind ", "of ", "Book."]
    # The record holds them whole, once.
    assert chat.record.steps[-1].reply == "Novel is a kind of Book."


def test_the_tokens_and_the_model_are_recorded(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "claude", [[LOOK_UP, ANSWER]])
    chat = start_chat(workspace, Person())

    chat.handle("Is there a class for novels?")

    # Each reply of the model: 100 tokens sent anew, 40 read from the cache
    # and 10 written to it, which we count together; and 7 written.
    for step in chat.record.steps:
        assert (step.input_tokens, step.cached_tokens, step.output_tokens) == (150, 40, 7)
        # The model that answered, as the program names it.
        assert step.model == CLAUDE_MODEL


def test_a_tool_that_fails_is_told_to_the_model_and_the_turn_goes_on(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_such_ontology = {"call": "search_entities", "arguments": {"ontology": "x", "text": "y"}}
    claude = a_program(tmp_path, monkeypatch, "claude", [[no_such_ontology, {"say": "Sorry."}]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Search in x.")

    (answer,) = claude.seen("answer")
    assert answer["failed"]
    assert "x" in answer["text"]
    assert chat.record.steps[0].calls[0].ok is False
    assert person.shown[-1] == "Sorry."


# ----- the limits of the loop hold -----------------------------------------------------


def test_a_long_turn_stops_and_can_go_on(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The model would call a tool three times. One step is allowed.
    claude = a_program(
        tmp_path, monkeypatch, "claude", [[LOOK_UP, LOOK_UP, LOOK_UP, ANSWER], [{"say": "Done."}]]
    )
    person = Person()
    chat = start_chat(workspace, person, limits=Limits(max_steps=1))

    chat.handle("Search a lot.")

    assert "used all 1 steps of this turn. Type 'continue'" in person.screen
    # The loop stopped after the first call: the second was never carried
    # out, and the model was not given the first one's answer.
    assert len(chat.record.steps) == 1
    assert claude.seen("answer") == []

    chat.handle("continue")

    # The program was started again, to go on with the same conversation.
    # The answer the model was owed goes in front of the message, in words.
    _first, second = claude.seen("start")
    assert option(second["argv"], "--resume") == CLAUDE_SESSION
    assert "your last turn was stopped" in second["stdin"]
    assert f"class  Novel  <{NS}Novel>" in second["stdin"]
    assert second["stdin"].endswith("continue")
    assert person.shown[-1] == "Done."


def test_a_run_of_an_agent_ends_with_its_result(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `finish` is a tool of the loop, not of the registry. It reaches the
    # model, and the result comes back, the same way as every other tool.
    hand_in = {"call": FINISH, "arguments": GOOD_ANSWER}
    claude = a_program(tmp_path, monkeypatch, "claude", [[LOOK_UP, hand_in]])
    _name, config = workspace.model()

    run = run_agent(
        AGENTS["explorer"],
        "Which classes are kinds of Book?",
        provider_for(config),
        default_registry(),
        workspace,
    )

    assert run.outcome == "finished"
    assert run.result == GOOD_ANSWER
    (tools,) = claude.seen("tools")
    assert tools["names"][-2:] == ["finish", "give_up"]


# ----- when the program fails ----------------------------------------------------------


# A made-up key. What matters here is its variable; its value is never looked at.
MADE_UP_KEY = "sk-made-up-0123456789"

# What the person reads at the start of a chat, and what the debug log says.
NOT_HANDED_ON = (
    "ANTHROPIC_API_KEY is set in this shell. It is not handed to the claude program, which "
    "uses its own sign-in: your plan is used, not the key."
)
NOT_HANDED_ON_IN_THE_LOG = (
    "ANTHROPIC_API_KEY is not handed to the claude program: with it the program would use "
    "the key and not its own sign-in"
)


def test_the_claude_program_is_not_handed_the_key_in_the_shell(
    workspace: Workspace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    # With the key, Claude Code would use it, and not the plan it is signed in to.
    monkeypatch.setenv("ANTHROPIC_API_KEY", MADE_UP_KEY)
    # A variable that somebody sets on purpose for Claude Code is passed on.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.example.org")
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER], [ANSWER]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Is there a class for novels?")
    chat.handle("And one for books?")

    # The program is started for each message: neither start had the key.
    first, second = claude.seen("start")
    for start in (first, second):
        assert "ANTHROPIC_API_KEY" not in start["variables"]
        assert {"ANTHROPIC_BASE_URL", "PATH"} <= set(start["variables"])
    # The person is told once, and so is the debug log.
    assert person.shown.count(NOT_HANDED_ON) == 1
    lines = [record.getMessage() for record in caplog.records]
    assert lines.count(NOT_HANDED_ON_IN_THE_LOG) == 1
    assert MADE_UP_KEY not in "\n".join(lines)
    # This program itself still has the key, for a model that is reached with it.
    assert os.environ["ANTHROPIC_API_KEY"] == MADE_UP_KEY


def test_nothing_is_said_of_a_key_that_is_not_in_the_shell(
    workspace: Workspace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Is there a class for novels?")

    assert NOT_HANDED_ON not in person.shown
    assert NOT_HANDED_ON_IN_THE_LOG not in [record.getMessage() for record in caplog.records]


def test_the_codex_program_is_handed_the_shell_whole(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", MADE_UP_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", MADE_UP_KEY)
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER]])
    person = Person()
    chat = start_chat(codex_workspace, person)

    chat.handle("Is there a class for novels?")

    (start,) = codex.seen("start")
    assert {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"} <= set(start["variables"])
    assert not any("is not handed to" in line for line in person.shown)


def test_a_program_that_is_not_installed_is_reported(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))  # an empty folder: no program at all
    person = Person()
    chat = start_chat(workspace, person)

    assert chat.handle("Hello?")  # the chat goes on

    assert person.shown[-1] == (
        "Error: the claude program was not found; install it, sign in to it, and see "
        "that 'claude' can be started in this terminal"
    )


def test_a_program_that_is_not_signed_in_says_how_to_sign_in(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "claude", [[{"fail": "Not logged in · Please run /login"}]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Hello?")

    assert person.shown[-1] == (
        "Error: the claude program reported: Not logged in · Please run /login. "
        "If it says that you are not signed in: start 'claude', type /login, and try again."
    )
    # What the program printed in place of an answer is not kept as one.
    assert chat.record.steps == []


def test_a_program_that_ends_without_an_answer_is_reported_with_its_last_words(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broke = {"die": "first line\nerror: unknown option '--tools'", "status": 3}
    a_program(tmp_path, monkeypatch, "claude", [[broke], [ANSWER]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Hello?")
    assert person.shown[-1] == (
        "Error: the claude program ended without an answer (exit status 3): "
        "error: unknown option '--tools'"
    )

    # Nothing is lost: the briefing was not delivered, so it goes with the next message.
    chat.handle("Hello again?")
    assert person.shown[-1] == "Novel is a kind of Book."
    assert "Ontology library" in chat.record.steps[0].sent


def test_no_program_is_left_running_after_a_conversation(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "claude", [[LOOK_UP, ANSWER]])
    provider = ProgramProvider(ClaudeCode(), "model-1")
    lookup = ToolSpec("search_entities", "Find things.", {"type": "object"})
    conversation = provider.start("Be brief.", [lookup])

    # The model calls a tool, and the program waits for the answer.
    reply = conversation.send("Is there a class for novels?")
    assert [call.name for call in reply.calls] == ["search_entities"]
    assert conversation._run is not None
    process = conversation._run.process
    assert process.poll() is None  # still running

    # The conversation is dropped in the middle of the turn, as at the end
    # of a run of an agent. The program is stopped with it.
    del conversation, reply
    assert process.poll() is not None


def test_ctrl_c_stops_the_program_and_the_chat_goes_on(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER], [{"say": "Still here."}]])
    person = Person()
    pressed: list[bool] = []

    def ctrl_c_at_the_first_word(_piece: str) -> None:
        """Stands in for the person pressing Ctrl-C while the model writes."""

        if not pressed:
            pressed.append(True)
            raise KeyboardInterrupt

    chat = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask, writing=ctrl_c_at_the_first_word),
        person="ann",
    )

    chat.handle("Is there a class for novels?")
    assert "(Stopped. Type your next message.)" in person.shown
    assert chat.record.steps == []  # no reply was kept

    # The next message starts the program again, in the same conversation.
    chat.handle("Are you there?")
    _first, second = claude.seen("start")
    assert option(second["argv"], "--resume") == CLAUDE_SESSION
    assert chat.record.steps[-1].reply == "Still here."


# ----- a conversation that is handed over from before ----------------------------------


def test_an_earlier_conversation_is_handed_over_in_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[{"say": "Yes."}]])
    earlier = [
        Exchange(
            text="Is there a class for novels?",
            calls=(ToolCall("call-1", "search_entities", {"text": "novel"}),),
        ),
        Exchange(
            answers=(ToolAnswer("call-1", ok=True, text="class  Novel"),),
            reply="Novel is a kind of Book.",
        ),
    ]
    conversation = ProgramProvider(ClaudeCode(), "model-1").start("Be brief.", [], earlier)

    reply = conversation.send("Are you sure?")

    assert reply.text == "Yes."
    (start,) = claude.seen("start")
    assert start["stdin"] == (
        "[Note from the program: this conversation began earlier, with you or with another "
        "model. What follows is everything that was said and done in it, in order. Go on "
        "from where it ends.\n"
        "\n"
        "You were told:\n"
        "Is there a class for novels?\n"
        "\n"
        'You called the tool search_entities {"text": "novel"}\n'
        "\n"
        "The tool answered:\n"
        "class  Novel\n"
        "\n"
        "You said:\n"
        "Novel is a kind of Book.\n"
        "\n"
        "End of the earlier conversation.]\n"
        "\n"
        "Are you sure?"
    )


def test_an_answer_owed_from_an_earlier_conversation_names_its_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[{"say": "Novel is a kind of Book."}]])
    # The earlier conversation stopped right after the model asked for a
    # tool: the tool had run, and its answer was never sent.
    earlier = [
        Exchange(
            text="Is there a class for novels?",
            calls=(ToolCall("call-1", "search_entities", {"text": "novel"}),),
        ),
    ]
    conversation = ProgramProvider(ClaudeCode(), "model-1").start("Be brief.", [], earlier)

    conversation.send("Go on.", [ToolAnswer("call-1", ok=True, text="class  Novel")])

    # The model reads that it made the call, and then what the call gave.
    (start,) = claude.seen("start")
    assert start["stdin"] == (
        "[Note from the program: this conversation began earlier, with you or with another "
        "model. What follows is everything that was said and done in it, in order. Go on "
        "from where it ends.\n"
        "\n"
        "You were told:\n"
        "Is there a class for novels?\n"
        "\n"
        'You called the tool search_entities {"text": "novel"}\n'
        "\n"
        "End of the earlier conversation.]\n"
        "\n"
        "[Note from the program: your last turn was stopped before the results of these "
        "tool calls reached you.\n"
        "\n"
        'You called search_entities {"text": "novel"}. It answered:\n'
        "class  Novel]\n"
        "\n"
        "Go on."
    )


# ----- the codex program ---------------------------------------------------------------


def test_a_question_is_looked_up_and_answered_through_codex(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = a_program(tmp_path, monkeypatch, "codex", [[LOOK_UP, ANSWER]])
    person = Person()
    chat = start_chat(codex_workspace, person, live=True)

    chat.handle("Is there a class for novels?")

    first, second = chat.record.steps
    (call,) = first.calls
    assert (call.name, call.ok, call.answer) == (
        "search_entities",
        True,
        f"1.00  class  Novel  <{NS}Novel>",
    )
    assert second.reply == "Novel is a kind of Book."
    assert codex.seen("answer") == [{"what": "answer", "failed": False, "text": call.answer}]
    # Codex hands the words over whole, so they are shown in one piece.
    assert person.pieces == ["Novel is a kind of Book."]
    # It reports the tokens once, at the end of the turn.
    assert (first.input_tokens, first.output_tokens) == (0, 0)
    assert (second.input_tokens, second.cached_tokens, second.output_tokens) == (120, 30, 9)


def test_the_codex_program_is_told_what_it_needs(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER], [{"say": "You're welcome."}]])
    chat = start_chat(codex_workspace, Person())

    chat.handle("Is there a class for novels?")
    chat.handle("Thanks!")

    first, second = codex.seen("start")
    arguments = first["argv"]
    # A new conversation, with the events as lines of JSON, and the message
    # on standard input.
    assert arguments[:5] == ["exec", "--json", "--skip-git-repo-check", "--model", "model-1"]
    assert arguments[-1] == "-"
    assert first["stdin"].endswith("Is there a class for novels?")

    settings = codex_settings(arguments)
    # Whatever the program runs itself may change nothing, and it is given
    # no shell and no web search of its own.
    assert settings["sandbox_mode"] == "read-only"
    assert settings["features.shell_tool"] is False
    assert settings["web_search"] == "disabled"
    # Our instructions arrive whole, quotation marks and line breaks included.
    assert settings["developer_instructions"] == instructions_for("assistant", ending="chat")
    # Our MCP server, required, and its tools used without asking.
    assert settings["mcp_servers.semantic-agent.args"][:2] == [
        "-m",
        "semantic_agent.agents.program_tools",
    ]
    assert settings["mcp_servers.semantic-agent.required"] is True
    assert settings["mcp_servers.semantic-agent.default_tools_approval_mode"] == "approve"
    # No effort is set for the model: the program is handed none, and its own holds.
    assert "model_reasoning_effort" not in settings

    # The second run goes on with the conversation the first one began.
    assert second["argv"][:2] == ["exec", "resume"]
    assert second["argv"][-2:] == [CODEX_THREAD, "-"]
    assert second["stdin"] == "Thanks!"


def test_the_tokens_of_a_turn_are_what_codex_used_since_the_turn_before(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex reports the tokens of the whole conversation so far. These are
    # the totals of a real chat of three turns, on 7 December 2026.
    def reports(sent: int, cached: int, written: int) -> dict[str, Any]:
        total = {"input_tokens": sent, "cached_input_tokens": cached, "output_tokens": written}
        return {"tokens": total}

    script = [
        [{"say": "One."}, reports(18_748, 0, 21)],
        [{"say": "Two."}, reports(37_527, 18_560, 195)],
        [{"say": "Three."}, reports(127_576, 102_784, 760)],
    ]
    a_program(tmp_path, monkeypatch, "codex", script)
    chat = start_chat(codex_workspace, Person())

    chat.handle("First")
    chat.handle("Second")
    chat.handle("Third")

    # Each turn is recorded with what it used itself.
    used = [
        (step.input_tokens, step.cached_tokens, step.output_tokens) for step in chat.record.steps
    ]
    assert used == [(18_748, 0, 21), (18_779, 18_560, 174), (90_049, 84_224, 565)]
    # So the whole chat adds up to the last total, and not to the sum of the totals.
    assert chat.record.tokens() == (127_576, 760, 102_784)


def test_a_failure_of_codex_says_how_to_sign_in(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "codex", [[{"fail": "401 Unauthorized"}]])
    person = Person()
    chat = start_chat(codex_workspace, person)

    chat.handle("Hello?")

    assert person.shown[-1] == (
        "Error: the codex program reported: 401 Unauthorized. "
        "If it says that you are not signed in: run 'codex login', and try again."
    )


# ----- the name of a model -------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "asked_for"),
    [
        ("GPT-6.2-Sol", "gpt-6.2-sol"),  # as Codex shows it, and as it takes it
        ("GPT-6.1 Terra", "gpt-6.1-terra"),  # shown with a space
        ("gpt 6.2 sol", "gpt-6.2-sol"),
        ("gpt-6.2-sol", "gpt-6.2-sol"),  # right already
        ("my-own-model", "my-own-model"),  # not in the list: left to Codex
        ("GPT-Reserve", "GPT-Reserve"),  # in the catalogue, but not listed for choosing
    ],
)
def test_a_models_name_as_codex_shows_it_is_taken_as_its_id(
    written: str, asked_for: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = a_workspace(tmp_path / "project", "codex", model=written)
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER], [{"say": "You're welcome."}]])
    chat = start_chat(workspace, Person())

    chat.handle("Is there a class for novels?")
    chat.handle("Thanks!")

    first, second = codex.seen("start")
    assert option(first["argv"], "--model") == asked_for
    assert option(second["argv"], "--model") == asked_for
    # Codex was asked for its models once, not for every message.
    assert len(codex.seen("catalogue")) == 1
    # The record names the model that was asked for.
    assert chat.record.steps[0].model == asked_for


def test_a_refused_model_is_answered_with_the_names_codex_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What the real program said on 7 December 2026 about a model it was
    # asked for by a name it does not take.
    said = "The 'gpt-7' model is not supported when using Codex with a ChatGPT account."
    workspace = a_workspace(tmp_path / "project", "codex", model="gpt-7")
    a_program(tmp_path, monkeypatch, "codex", [[{"fail": said}]])
    person = Person()
    chat = start_chat(workspace, person)

    chat.handle("Hello?")

    # Its sentence ends with a full stop already; ours does not add a second.
    # Then the names to choose from, in place of the advice about signing in.
    assert person.shown[-1] == (
        "Error: the codex program reported: The 'gpt-7' model is not supported when "
        "using Codex with a ChatGPT account. "
        "Names of models it takes: model-1, gpt-6.2-sol, gpt-6.1-terra."
    )


def test_a_short_name_of_claude_code_is_taken_in_small_letters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = a_workspace(tmp_path / "project", "claude-code", model="Sonnet")
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    chat = start_chat(workspace, Person())

    chat.handle("Is there a class for novels?")

    (start,) = claude.seen("start")
    assert option(start["argv"], "--model") == "sonnet"


def test_a_full_name_for_claude_code_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Claude Code takes a model's full name too; only its short names are known here.
    workspace = a_workspace(tmp_path / "project", "claude-code", model="claude-sonnet-5-5")
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    chat = start_chat(workspace, Person())

    chat.handle("Is there a class for novels?")

    (start,) = claude.seen("start")
    assert option(start["argv"], "--model") == "claude-sonnet-5-5"


def test_a_name_that_fits_two_models_is_left_as_it_is() -> None:
    offered = [("gpt-6-sol", "GPT 6 Sol"), ("gpt6sol", "Another")]

    assert _meant("GPT6-SOL", offered) == "GPT6-SOL"  # both fit: the program decides
    assert _meant("gpt6sol", offered) == "gpt6sol"  # a name the program takes, as it is
    assert _meant("anything", []) == "anything"  # a program that cannot say


# ----- how hard the model thinks ------------------------------------------------------------


def with_effort(workspace: Workspace, level: str) -> Workspace:
    """Set ``effort`` in the table of the project's one model, and load the project again."""

    models_file = workspace.models_file
    text = models_file.read_text(encoding="utf-8")
    models_file.write_text(text + f'effort = "{level}"\n', encoding="utf-8")
    return Workspace.load(workspace.root)


def test_the_claude_program_is_handed_the_effort_of_the_models_table(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER], [{"say": "You're welcome."}]])
    chat = start_chat(with_effort(workspace, "high"), Person())

    chat.handle("Is there a class for novels?")
    chat.handle("Thanks!")

    # Each run is handed the level, the one that goes on with the conversation too.
    first, second = claude.seen("start")
    assert option(first["argv"], "--effort") == "high"
    assert option(second["argv"], "--effort") == "high"
    assert option(second["argv"], "--resume") == CLAUDE_SESSION


def test_the_codex_program_is_handed_the_effort_as_one_more_setting(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER], [{"say": "You're welcome."}]])
    chat = start_chat(with_effort(codex_workspace, "ultra"), Person())

    chat.handle("Is there a class for novels?")
    chat.handle("Thanks!")

    first, second = codex.seen("start")
    assert codex_settings(first["argv"])["model_reasoning_effort"] == "ultra"
    assert codex_settings(second["argv"])["model_reasoning_effort"] == "ultra"
    assert second["argv"][:2] == ["exec", "resume"]


def test_effort_set_in_a_chat_reaches_the_program_and_save_keeps_it(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER]])
    person = Person()
    chat = start_chat(codex_workspace, person)

    chat.handle("/effort high")
    assert person.shown[-1] == "Effort is now high. /save keeps it for next time."
    chat.handle("Is there a class for novels?")

    (start,) = codex.seen("start")
    assert codex_settings(start["argv"])["model_reasoning_effort"] == "high"

    # /save writes the level into the model's table, in the project's models file.
    chat.handle("/save project")
    models = tomllib.loads(codex_workspace.models_file.read_text(encoding="utf-8"))
    assert models["models"]["plan"] == {"provider": "codex", "model": "model-1", "effort": "high"}
    assert Workspace.load(codex_workspace.root).model()[1].effort == "high"


def test_the_debug_log_says_which_effort_a_program_is_started_with(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "codex", [[ANSWER], [ANSWER]])
    project = str(codex_workspace.root)
    typed = "Is there a class for novels?\n/quit\n"

    # Once with the model as it is declared, once with a level in its table.
    CliRunner().invoke(app, ["--debug", "chat", "--plain", "--project", project], input=typed)
    with_effort(codex_workspace, "high")
    CliRunner().invoke(app, ["--debug", "chat", "--plain", "--project", project], input=typed)

    logs = sorted(
        (codex_workspace.cache_dir / "logs").glob("*.log"),
        key=lambda file: file.stat().st_mtime_ns,
    )
    without, with_a_level = (file.read_text(encoding="utf-8") for file in logs)
    assert "starting the codex program for the model model-1, its own effort, anew: " in without
    assert "starting the codex program for the model model-1, effort high, anew: " in with_a_level


def test_codex_that_cannot_be_asked_offers_no_names(tmp_path: Path) -> None:
    assert Codex().offered(str(tmp_path / "no-such-program")) == []


def test_text_for_codex_is_written_as_toml() -> None:
    text = 'Say "hi".\nThen a tab:\tand a backslash: \\ and é and \x7f.'

    (setting,) = [
        argument
        for argument in Codex().command("codex", "m", "", text, [], ["python", "-m", "x"], "")
        if argument.startswith("developer_instructions=")
    ]

    value = setting.partition("=")[2]
    assert tomllib.loads(f"value = {value}")["value"] == text


# ----- an event of another shape than expected -----------------------------------------


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"type": "assistant"},
        {"type": "assistant", "message": "not an object"},
        {"type": "assistant", "message": {"content": [1, {"type": "text", "text": 5}]}},
        {"type": "stream_event", "event": []},
        {"type": "stream_event", "event": {"type": "message_start", "message": {"usage": "?"}}},
        {"type": "system", "subtype": "init", "mcp_servers": "none"},
        {"type": "item.completed", "item": None},
        {"type": "turn.completed", "usage": {"input_tokens": "many"}},
    ],
)
def test_an_event_of_another_shape_is_read_as_empty(event: dict[str, Any]) -> None:
    # Neither reader stumbles: nothing is shown, and nothing is said to be wrong.
    for program in (ClaudeCode(), Codex()):
        heard = program.hear(event)
        assert (heard.piece, heard.words, heard.problem) == ("", "", "")


def test_claude_says_when_it_could_not_start_our_tools() -> None:
    servers = [{"name": "semantic-agent", "status": "failed"}]
    event = {"type": "system", "subtype": "init", "session_id": "s", "mcp_servers": servers}

    heard = ClaudeCode().hear(event)

    assert heard.problem == "it could not start the tools of semantic-agent"


# ----- the settings --------------------------------------------------------------------


def test_the_settings_name_the_two_programs() -> None:
    claude = ModelConfig(provider="claude-code", model="sonnet")
    codex = ModelConfig(provider="codex", model="model-1")

    assert describe_model(claude) == "sonnet, at the claude program on this machine"
    assert describe_model(codex) == "model-1, at the codex program on this machine"
    assert isinstance(provider_for(claude), ProgramProvider)
    assert isinstance(provider_for(codex), ProgramProvider)


@pytest.mark.parametrize(
    "setting", [{"base_url": "http://localhost:8000/v1"}, {"api_key_env": "A_KEY"}]
)
def test_a_program_takes_no_address_and_no_key(setting: dict[str, str]) -> None:
    # The program holds the sign-in and knows where to send a request.
    with pytest.raises(ValidationError) as caught:
        ModelConfig(provider="claude-code", model="sonnet", **setting)

    assert (
        "omit base_url, api_key_env and max_tokens for a model reached through the claude program"
        in str(caught.value)
    )


# ----- the two models that are there without any settings ------------------------------


@pytest.fixture
def plain_workspace(tmp_path: Path) -> Workspace:
    """A project that declares an ontology and no model at all."""

    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(folder, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(folder)


def test_a_program_can_be_named_without_any_settings(
    plain_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER]])
    person = Person()
    chat = ChatSession(
        plain_workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        model_name="codex",  # as 'chat --model codex' gives it
    )

    chat.handle("Is there a class for novels?")

    assert person.shown[-1] == "Novel is a kind of Book."
    # No model is asked for: the program uses the one it would use by itself.
    (start,) = codex.seen("start")
    assert "--model" not in start["argv"]
    # Codex does not say which model that is, so the record says it in words.
    assert chat.record.steps[0].model == "its usual model"


def test_claude_code_says_which_model_its_usual_one_is(
    plain_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = a_program(tmp_path, monkeypatch, "claude", [[ANSWER]])
    _name, config = plain_workspace.model("claude-code")
    conversation = provider_for(config).start("Be brief.", [])

    reply = conversation.send("Is there a class for novels?")

    (start,) = claude.seen("start")
    assert "--model" not in start["argv"]
    assert reply.model == CLAUDE_MODEL


def test_a_programs_model_is_used_only_when_it_is_named(plain_workspace: Workspace) -> None:
    settings = plain_workspace.settings

    # Three models are there without any settings...
    assert sorted(settings.models) == ["claude", "claude-code", "codex"]
    assert describe_model(settings.models["codex"]) == (
        "its usual model, at the codex program on this machine"
    )
    # ...but a chat that names none takes Claude through Anthropic, as
    # before: nobody's plan is used without their saying so.
    assert plain_workspace.usual_model_name() == "claude"


def test_a_declared_model_is_still_the_only_one_to_choose_from(tmp_path: Path) -> None:
    folder = tmp_path / "one-model"
    folder.mkdir()
    write_manifest(folder, "")
    write_models_file(
        folder,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\nbase_url = "http://x/v1"\n',
    )

    workspace = Workspace.load(folder)

    # The two built-in models do not make it "several models, choose one".
    assert workspace.usual_model_name() == "local"


def test_the_settings_can_name_a_programs_model_as_the_usual_one(tmp_path: Path) -> None:
    folder = tmp_path / "usual"
    folder.mkdir()
    write_manifest(folder, '[agents]\nmodel = "codex"\n')  # and no [models.codex] table

    workspace = Workspace.load(folder)

    name, config = workspace.model()
    assert (name, config.provider, config.model) == ("codex", "codex", "its usual model")


def test_a_table_takes_the_place_of_the_built_in_model(tmp_path: Path) -> None:
    folder = tmp_path / "own-table"
    folder.mkdir()
    write_manifest(folder, "")
    write_models_file(folder, '[models.codex]\nprovider = "codex"\nmodel = "model-1"\n')

    workspace = Workspace.load(folder)

    assert workspace.settings.models["codex"].model == "model-1"
    assert workspace.settings.origins["models.codex"] == "project"
    # A model that a file declares counts like any other.
    assert workspace.usual_model_name() == "codex"


def test_the_model_may_be_left_out_for_a_program_only() -> None:
    assert ModelConfig(provider="codex").model == "its usual model"

    with pytest.raises(ValidationError) as caught:
        ModelConfig(provider="openai")

    assert "model is missing: write the model's name, as the provider knows it" in str(caught.value)


def test_save_keeps_a_programs_model_as_the_usual_one(
    plain_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "codex", [])
    person = Person()
    chat = ChatSession(
        plain_workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
    )

    chat.handle("/model codex")
    assert person.shown[-1].startswith(
        "Now using 'codex': its usual model, at the codex program on this machine."
    )
    chat.handle("/save project")

    # The manifest names it, and the project's models file declares it, with
    # no model id: the program's own is used.
    manifest = tomllib.loads(manifest_path(plain_workspace.root).read_text(encoding="utf-8"))
    models = tomllib.loads(plain_workspace.models_file.read_text(encoding="utf-8"))
    assert models["models"]["codex"] == {"provider": "codex"}
    assert manifest["agents"]["model"] == "codex"
    # The project loads again, and now uses it without being told.
    assert Workspace.load(plain_workspace.root).usual_model_name() == "codex"


# ----- choosing another model in a chat ------------------------------------------------


def test_model_lists_the_names_an_installed_program_offers(
    codex_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "codex", [])  # codex is installed; claude is not
    person = Person()
    chat = start_chat(codex_workspace, person)

    chat.handle("/model")

    # The project's own model, and under it the other models Codex lists.
    at = person.shown.index(
        "  * plan       model-1, at the codex program on this machine  [project]"
    )
    assert person.shown[at + 1] == "      also: gpt-6.2-sol, gpt-6.1-terra"
    # The built-in model of the same program, with all of them.
    at = person.shown.index(
        "    codex      its usual model, at the codex program on this machine  [built in]"
    )
    assert person.shown[at + 1] == "      also: model-1, gpt-6.2-sol, gpt-6.1-terra"
    assert "Use one listed after 'also' with: /model codex MODEL-ID" in person.shown
    # Claude Code is not installed here, so nothing is listed for it.
    at = person.shown.index(
        "    claude-code its usual model, at the claude program on this machine  [built in]"
    )
    assert not person.shown[at + 1].startswith("      also:")


def test_model_lists_the_short_names_of_claude_code(
    plain_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_program(tmp_path, monkeypatch, "claude", [])
    person = Person()
    chat = ChatSession(
        plain_workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
    )

    chat.handle("/model")

    assert "      also: sonnet, opus, haiku, fable" in person.shown


def test_without_the_programs_model_lists_no_other_names(plain_workspace: Workspace) -> None:
    person = Person()
    chat = ChatSession(
        plain_workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
    )

    chat.handle("/model")

    assert not any(line.startswith("      also:") for line in person.shown)
    assert not any("MODEL-ID" in line for line in person.shown)


def test_the_chat_goes_on_with_another_model_of_the_program(
    plain_workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = a_program(tmp_path, monkeypatch, "codex", [[ANSWER]])
    person = Person()
    chat = ChatSession(
        plain_workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
    )

    # No table is written anywhere: the built-in model, with another ID.
    chat.handle("/model codex gpt-6.2-sol")
    assert person.shown[-1].startswith(
        "Now using 'codex': gpt-6.2-sol, at the codex program on this machine."
    )
    chat.handle("Is there a class for novels?")

    (start,) = codex.seen("start")
    assert option(start["argv"], "--model") == "gpt-6.2-sol"

    # /save keeps the choice: the table now names the model.
    chat.handle("/save project")
    models = tomllib.loads(plain_workspace.models_file.read_text(encoding="utf-8"))
    assert models["models"]["codex"] == {"provider": "codex", "model": "gpt-6.2-sol"}


def test_nothing_is_started_until_a_message_is_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))  # no program at all
    conversation = ProgramProvider(ClaudeCode(), "model-1").start("Be brief.", [])

    # Only now is the program looked for.
    with pytest.raises(ProviderError, match="the claude program was not found"):
        conversation.send("Hello")
