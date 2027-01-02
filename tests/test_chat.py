"""Tests for the chat: a person and the assistant, turn by turn.

The model is scripted (``agents/scripted.py``) and so is the person: what
they type at a question comes from a list, and everything the session
prints is kept. So a whole conversation runs without a terminal and
without a real model.
"""

import io
import logging
import stat
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field
from rich.console import Console
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.agents import (
    AGENTS,
    FINISH,
    Limits,
    ProviderError,
    Reply,
    Run,
    RunStore,
    run_agent,
)
from semantic_agent.agents.chat import ChatIO, ChatSession, latest_chat
from semantic_agent.agents.provider import Usage
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.blocks import (
    Block,
    BlockStore,
    block_as_text,
    revise_block,
    verify_block,
    write_block,
)
from semantic_agent.cli import app
from semantic_agent.cli_chat import _TurnDisplay, run_command_in_chat
from semantic_agent.ontology.formats import write_safely
from semantic_agent.proposals import Proposal, ProposalStore, proposal_as_text, read_change_log
from semantic_agent.settings import CLAUDE_EFFORTS, OPENAI_EFFORTS, ModelConfig
from semantic_agent.system import load_system_config, system_config_path, system_models_path
from semantic_agent.tools import Arguments, Tool, ToolContext, ToolRegistry, default_registry
from semantic_agent.workspace import Workspace, manifest_path, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""

ADD_ESSAY = ("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."})


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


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

    @property
    def screen(self) -> str:
        return "\n".join(self.shown)


def start_chat(
    workspace: Workspace,
    model: ScriptedProvider,
    person: Person,
    *,
    registry: ToolRegistry | None = None,
    limits: Limits | None = None,
) -> ChatSession:
    return ChatSession(
        workspace,
        AGENTS["assistant"],
        registry or default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
        limits=limits,
        run_command=run_command_in_chat,  # as the terminal's chat has it
    )


# ----- talking ----------------------------------------------------------------------


def test_a_question_is_looked_up_and_answered(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "novel"})),
            says("Novel is a kind of Book."),
            says("You're welcome."),
        ]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Is there a class for novels?")
    chat.handle("Thanks!")

    assert "  · search_entities ontology='library' text='novel'  ok" in person.shown
    assert "Novel is a kind of Book." in person.shown
    # The first message carries the briefing on the workspace; later ones do not.
    assert "Ontology library" in model.sent[0].text
    assert model.sent[0].text.endswith("Is there a class for novels?")
    assert model.sent[2].text == "Thanks!"
    # The model was told it is in a chat, and has no finish tool.
    assert "You are talking with a person in a terminal" in model.instructions
    assert "finish" not in [tool.name for tool in model.tools]


def test_a_chat_is_kept_as_a_record(workspace: Workspace) -> None:
    chat = start_chat(workspace, ScriptedProvider([says("Hello.")]), Person())

    chat.handle("Hi")
    record = chat.close()

    assert record is not None
    kept = RunStore(workspace.runs_dir).get(record.id)
    assert (kept.kind, kept.agent, kept.outcome) == ("chat", "assistant", "closed")
    assert kept.steps[0].reply == "Hello."


# ----- proposals are put to the person at once ------------------------------------


def test_a_proposal_is_accepted_when_the_person_says_yes(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("I proposed adding Essay."), says("Noted.")])
    person = Person(answers=["y"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert person.questions == [f"Accept {proposal.id}? [y]es / [n]o / [l]ater: "]
    assert "Puts in 1 statements:" in person.screen  # the proposal was shown first
    assert proposal.id in person.screen
    assert ProposalStore(workspace.proposals_dir).get(proposal.id).status == "accepted"
    assert ProposalStore(workspace.proposals_dir).get(proposal.id).decided_by == "ann"
    assert NS + "Essay" in workspace.load_snapshot("library").ontology.classes

    # The model is told at the next message.
    chat.handle("Good.")
    assert model.sent[-1].text.startswith(
        f"[Note from the program: The person accepted proposal {proposal.id};"
    )
    assert model.sent[-1].text.endswith("Good.")


def test_a_proposal_is_rejected_with_a_reason(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed."), says("Understood.")])
    person = Person(answers=["n", "essays are not books"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")
    chat.handle("Sorry.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.status == "rejected"
    assert proposal.reason == "essays are not books"
    assert "Their reason: essays are not books" in model.sent[-1].text


def test_a_proposal_can_be_left_for_later(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=["l"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")
    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.status == "proposed"
    assert f"Left for later. Decide with /accept {proposal.id}" in person.screen

    chat.handle("/proposals")
    assert f"  {proposal.id}  library  add" in person.screen
    chat.handle(f"/accept {proposal.id}")
    assert ProposalStore(workspace.proposals_dir).get(proposal.id).status == "accepted"
    # It is not asked about a second time.
    assert len(person.questions) == 1


# Only the whole word decides. Before, the first letter of anything typed did:
# "yesterday I asked about something else" accepted a proposal.


@pytest.mark.parametrize("answer", ["y", "yes", "Y", " Yes "])
def test_a_plain_yes_accepts_a_proposal(workspace: Workspace, answer: str) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    chat = start_chat(workspace, model, Person(answers=[answer]))

    chat.handle("Add a class Essay.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.status == "accepted"
    assert NS + "Essay" in workspace.load_snapshot("library").ontology.classes


@pytest.mark.parametrize("answer", ["n", "no", "N", " No "])
def test_a_plain_no_rejects_a_proposal(workspace: Workspace, answer: str) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=[answer, "essays are not books"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.status == "rejected"
    assert proposal.reason == "essays are not books"
    assert NS + "Essay" not in workspace.load_snapshot("library").ontology.classes


@pytest.mark.parametrize("answer", ["l", "later", "Later", ""])
def test_later_or_just_enter_leaves_a_proposal_open(workspace: Workspace, answer: str) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=[answer])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.status == "proposed"
    assert f"Left for later. Decide with /accept {proposal.id}" in person.screen
    # Nothing more was sent to the model: "later" is not a message for it.
    assert len(model.sent) == 2


@pytest.mark.parametrize(
    "sentence",
    [
        "yesterday I asked about something else",
        "not today",
        "let it be a kind of Book first",
    ],
)
def test_a_sentence_decides_nothing_and_goes_to_the_assistant(
    workspace: Workspace, sentence: str
) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed."), says("I see.")])
    person = Person(answers=[sentence])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")

    # Nothing was decided: the proposal is open, the ontology and the change log as before.
    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.status == "proposed"
    assert NS + "Essay" not in workspace.load_snapshot("library").ontology.classes
    assert read_change_log(workspace.change_log) == []
    # Only the one question was asked: no "Why not?", which is for a plain no.
    assert person.questions == [f"Accept {proposal.id}? [y]es / [n]o / [l]ater: "]
    assert f"Left open. Decide with /accept {proposal.id} or /reject." in person.screen

    # The person's words went to the assistant as their next message, behind a
    # note that says the proposal is still open.
    assert model.sent[-1].text.startswith(
        f"[Note from the program: The person has not decided on proposal {proposal.id}; "
        "it is still open.]"
    )
    assert model.sent[-1].text.endswith(sentence)
    assert "I see." in person.shown
    # The same proposal is not asked about a second time.
    assert len(person.questions) == 1


def test_a_command_typed_at_the_question_is_carried_out(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=["/proposals"])
    chat = start_chat(workspace, model, person)

    goes_on = chat.handle("Add a class Essay.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert goes_on
    assert proposal.status == "proposed"
    assert f"  {proposal.id}  library  add" in person.screen  # what /proposals prints
    assert len(model.sent) == 2  # a command is for the program, not for the model


def test_quit_typed_at_the_question_ends_the_chat_and_decides_nothing(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=["/quit"])
    chat = start_chat(workspace, model, person)

    goes_on = chat.handle("Add a class Essay.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert not goes_on
    assert proposal.status == "proposed"
    assert read_change_log(workspace.change_log) == []


def test_history_lists_what_was_decided(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), says("Proposed."), calls(ADD_ESSAY), says("Proposed again.")]
    )
    person = Person(answers=["n", "essays are not books", "y"])
    chat = start_chat(workspace, model, person)

    # Nothing has been decided yet.
    chat.handle("/history")
    assert "No changes yet." in person.screen

    # The assistant proposes twice: the first is rejected, the second accepted.
    chat.handle("Add a class Essay.")
    chat.handle("Try again.")
    chat.handle("/history")

    # The history is the last thing on the screen: one line per decision, oldest first.
    rejected, accepted = person.screen.splitlines()[-2:]
    assert "  rejected  library  by ann  (essays are not books)" in rejected
    assert "  accepted  library  by ann  " in accepted
    assert " -> " in accepted  # the ontology's fingerprint before and after
    statuses = {each.id: each.status for each in ProposalStore(workspace.proposals_dir).all()}
    assert statuses[rejected.split()[2]] == "rejected"
    assert statuses[accepted.split()[2]] == "accepted"
    # Looking at the history tells the model nothing and asks it nothing.
    assert len(model.sent) == 4


def test_check_says_that_everything_is_as_recorded(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=["y"])
    chat = start_chat(workspace, model, person)
    chat.handle("Add a class Essay.")  # accepted: the ontology now has one change

    chat.handle("/check")

    # The check is the last thing on the screen: the ontology, then its findings.
    text = person.shown[-1]
    assert text.startswith("library\n  ok       read from your file library.ttl directly")
    assert "  ok       1 accepted change(s); carried out again, they give exactly" in text
    assert text.endswith("Everything is as recorded.")
    # The command prints the same text.
    result = runner.invoke(app, ["check", "--project", str(workspace.root)])
    assert result.output == text + "\n"
    # Checking tells the model nothing and asks it nothing.
    assert len(model.sent) == 2


def test_check_finds_a_file_edited_by_hand(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    person = Person(answers=["y"])
    chat = start_chat(workspace, model, person)
    chat.handle("Add a class Essay.")  # accepted: the overlay holds the class Essay

    # Someone adds a statement to the overlay by hand; no proposal put it there.
    overlay = workspace.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8")
        + f"<{NS}Poem> a <http://www.w3.org/2002/07/owl#Class> .\n",
        encoding="utf-8",
    )
    chat.handle("/check")

    # The findings, then how many of them are problems, said as an error.
    text, error = person.shown[-2:]
    assert "  PROBLEM  the overlay holds 2 statement(s); the accepted proposals give 1" in text
    assert "Everything is as recorded." not in text
    assert error == "Error: 2 problem(s) found; nothing was changed"
    # The command prints the same lines, and ends with status 1. (Before them
    # comes the warning that every command gives at its start in such a project.)
    result = runner.invoke(app, ["check", "--project", str(workspace.root)])
    assert result.exit_code == 1
    assert result.output.startswith("Warning: the accepted changes of 'library' are not as")
    assert result.output.endswith(f"{text}\n{error}\n")


def test_status_lists_the_project_as_the_command_does(workspace: Workspace) -> None:
    model = ScriptedProvider([])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("/status")

    # The status is the last thing on the screen: the folders, then what is declared.
    text = person.shown[-1]
    assert text.startswith(f"Project:   {workspace.root.resolve()}\n")
    assert f"Ontologies (1):\n  library: {workspace.root / 'library.ttl'}\n" in text
    assert text.endswith("Endpoints (0):")
    # The command prints the same text.
    result = runner.invoke(app, ["status", "--project", str(workspace.root)])
    assert result.output == text + "\n"
    # Looking at the status tells the model nothing and asks it nothing.
    assert model.sent == []


def test_status_says_what_to_do_about_a_missing_ontology_file(workspace: Workspace) -> None:
    model = ScriptedProvider([])
    person = Person()
    chat = start_chat(workspace, model, person)

    # The file of the ontology is moved away while the chat is open.
    (workspace.root / "library.ttl").rename(workspace.root / "elsewhere.ttl")
    chat.handle("/status")

    # The listing marks the file, and the last line says how to put it right.
    text, error = person.shown[-2:]
    assert f"  library: {workspace.root / 'library.ttl'}  [file not found]" in text
    assert error == (
        "Error: 1 ontology file(s) not found; put each file back at the place shown "
        f"above, or correct its source in {workspace.manifest}"
    )
    # The command prints the same lines, and ends with status 1.
    result = runner.invoke(app, ["status", "--project", str(workspace.root)])
    assert result.exit_code == 1
    assert result.output.endswith(f"{text}\n{error}\n")

    # Putting the file back is one of the two ways: the status is then clean.
    (workspace.root / "elsewhere.ttl").rename(workspace.root / "library.ttl")
    chat.handle("/status")
    assert "[file not found]" not in person.shown[-1]
    assert not person.shown[-1].startswith("Error")


# ----- the person's commands ---------------------------------------------------------


def test_commands_never_reach_the_model(workspace: Workspace) -> None:
    model = ScriptedProvider([])
    person = Person()
    chat = start_chat(workspace, model, person)

    assert chat.handle("/help")
    assert chat.handle("/cost")
    assert chat.handle("/dance")

    assert model.sent == []
    assert "/accept ID" in person.screen
    assert "Tokens so far: 0 in" in person.screen
    assert "Not a command I know: /dance. Type /help." in person.screen
    assert chat.handle("/quit") is False


def test_the_assistant_can_say_what_the_chat_has_cost_so_far(workspace: Workspace) -> None:
    # The model's first reply calls the tool. That reply itself took tokens.
    # (`replace` makes a copy of the reply with its count of tokens set.)
    asks = replace(
        calls(("show_cost", {})),
        usage=Usage(input_tokens=1200, output_tokens=80, cached_tokens=300),
    )
    model = ScriptedProvider([asks, says("About 1,300 tokens so far.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("How much has this chat used?")

    # The tool counted the reply that asked, though the turn is not over:
    # the chat's record is kept up to date before a tool is run.
    answer = model.sent[1].answers[0]
    assert answer.ok
    assert answer.text == (
        "Tokens so far: 1200 in (300 of them cached), 80 out. "
        "The conversation is now about 1200 tokens long."
    )

    # The person's /cost says the same of the same moment, in the same words.
    record_then = RunStore(workspace.runs_dir).get(chat.record.id)
    assert len(record_then.steps) == 2
    chat.handle("/cost")
    assert person.shown[-1].startswith("Tokens so far: 1200 in (300 of them cached), 80 out. ")
    assert person.shown[-1].endswith(" tokens long; /clear starts afresh.")


# ----- any terminal command, typed after "/" ------------------------------------------


def typed_at_the_terminal(workspace: Workspace, *words: str) -> str:
    """Return what ``semantic-agent WORDS`` prints at the terminal for this project."""

    return runner.invoke(app, [*words, "--project", str(workspace.root)]).output


def test_a_terminal_command_typed_after_a_slash_is_run_for_the_chat_s_project(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([])
    person = Person()
    chat = start_chat(workspace, model, person)

    assert chat.handle("/inspect library")

    # The chat shows what the command prints at the terminal, line for line.
    assert person.screen + "\n" == typed_at_the_terminal(workspace, "inspect", "library")
    assert "library: 2 classes, 0 properties, 0 individuals" in person.shown
    # Nothing went to the model.
    assert model.sent == []


def test_the_words_after_a_slash_are_read_as_a_terminal_reads_them(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    # Quotes hold several words together, as they do in a terminal.
    chat.handle("""/tool run search_entities --args '{"ontology": "library", "text": "novel"}'""")
    chat.handle("/tool run search_entities ontology=library text=book")

    assert person.shown == [
        "1.00  class  Novel  <http://example.org/lib#Novel>",
        "1.00  class  Book  <http://example.org/lib#Book>",
    ]


def test_a_command_that_fails_shows_its_error_and_the_chat_goes_on(workspace: Workspace) -> None:
    model = ScriptedProvider([says("Hello.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    assert chat.handle("/inspect papers")

    (error,) = person.shown
    assert error.startswith("Error: no ontology named 'papers' in ")
    # The chat goes on: the next message reaches the model, with no note about the command.
    chat.handle("Hello?")
    assert "papers" not in model.sent[-1].text


def test_a_word_that_is_no_command_anywhere_is_still_answered_so(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/dance")
    chat.handle("/block dance")
    chat.handle("/inspect 'library")

    assert person.shown[0] == "Not a command I know: /dance. Type /help."
    # A group of commands with a word that is none of its commands: the
    # group says which commands it has.
    assert "No such command 'dance'" in person.screen
    # Quotes that do not close cannot be read as words.
    assert person.shown[-1].startswith("Error: /inspect 'library cannot be read as a command: ")


def test_the_chat_s_own_word_wins_over_a_terminal_command_of_the_same_name(
    workspace: Workspace,
) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/config")

    # The chat's /config, which begins with the model in use; the terminal's
    # `config` begins with "Settings files".
    assert "Settings files" not in person.screen


@pytest.mark.parametrize("command", ["/chat", "/mcp", "/init", "/init --force", "/-p Look."])
def test_three_commands_cannot_be_run_inside_a_chat(workspace: Workspace, command: str) -> None:
    manifest_before = workspace.manifest.read_text(encoding="utf-8")
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    assert chat.handle(command)

    (error,) = person.shown
    name = command.split()[0]  # "/init --force" is the command /init
    assert error.startswith(f"Error: {name} cannot be run inside a chat: ")
    assert workspace.manifest.read_text(encoding="utf-8") == manifest_before


@pytest.mark.parametrize("command", ["/inspect library --project .", "/inspect --project=. x"])
def test_a_command_in_a_chat_is_for_the_chat_s_project(workspace: Workspace, command: str) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle(command)

    assert person.shown == [
        "Error: a command typed in a chat is for the chat's project; leave --project out"
    ]


def test_after_a_command_the_chat_knows_what_the_command_changed(
    workspace: Workspace, tmp_path: Path
) -> None:
    (tmp_path / "films.ttl").write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://example.org/films#Film> a owl:Class .\n",
        encoding="utf-8",
    )
    model = ScriptedProvider([calls(("list_ontologies", {})), says("Two ontologies.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle(f"/add {tmp_path / 'films.ttl'}")
    chat.handle("Which ontologies are there?")

    assert person.shown[0] == "Added ontology 'films': 1 classes, 0 properties, 0 individuals."
    # The assistant's tool sees the new ontology: the chat read the project again.
    listed = model.sent[1].answers[0].text
    assert "films: 1 classes" in listed
    assert "library: 2 classes" in listed
    # And the assistant was told that the person ran the command.
    assert (
        f"[Note from the program: The person ran the command 'add {tmp_path / 'films.ttl'}'. "
        "It answered: Added ontology 'films': 1 classes, 0 properties, 0 individuals.]"
    ) in model.sent[0].text


def test_a_decision_made_with_the_terminal_s_words_is_the_person_s_and_is_told(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("I proposed adding Essay."), says("Noted.")])
    person = Person(answers=["later"])
    chat = start_chat(workspace, model, person)
    chat.handle("Add a class Essay.")
    (proposal,) = ProposalStore(workspace.proposals_dir).all()

    # The terminal's words, where the chat's short form is /accept ID.
    chat.handle(f"/proposal accept {proposal.id}")

    decided = ProposalStore(workspace.proposals_dir).get(proposal.id)
    assert (decided.status, decided.decided_by) == ("accepted", "ann")
    # The assistant is told at the next message, as after /accept.
    chat.handle("Good.")
    assert model.sent[-1].text.startswith(
        f"[Note from the program: The person ran the command 'proposal accept {proposal.id}'. "
        f"It answered: Accepted {proposal.id}"
    )
    assert model.sent[-1].text.endswith("Good.")


@pytest.mark.parametrize(
    "command",
    ["/block list", "/tool list", "/agent show explorer", "/proposal accept --help", "/block"],
)
def test_a_command_that_only_looks_leaves_no_note_for_the_assistant(
    workspace: Workspace, command: str
) -> None:
    model = ScriptedProvider([says("Hello.")])
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("/cost")  # (so that something is on the screen before the command)

    chat.handle(command)
    chat.handle("Hello?")

    assert len(person.shown) > 1
    assert "The person ran the command" not in model.sent[0].text


@pytest.mark.parametrize(
    ("typed", "answer"),
    [
        ("/show", "Type /show ID (print a proposal (p-...) or a block (b-...))."),
        ("/accept", "Type /accept ID (accept a proposal: the ontology changes)."),
        ("/reject", "Type /reject ID [reason] (reject a proposal)."),
        ("/verify", "Type /verify ID (keep a block in long-term memory)."),
        ("/unverify", "Type /unverify ID (take a verified block out of long-term memory again)."),
        ("/steps", "Type /steps N (how many steps the assistant may take per turn)."),
        ("/file  ", "Type /file PATH (attach a file to your next message)."),
    ],
)
def test_a_command_typed_without_what_it_needs_says_how_it_is_typed(
    workspace: Workspace, typed: str, answer: str
) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle(typed)

    # The chat knows the command, and says so in the words of its own help.
    assert person.shown == [answer]


@pytest.mark.parametrize("word", ["/quit", "/exit", "/q"])
def test_every_word_that_ends_the_chat_is_in_the_help(workspace: Workspace, word: str) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/help")

    assert "/quit                  end the chat (/exit, /q and Ctrl-D do the same)" in person.screen
    # And the word does end the chat: ``handle`` says so by returning False.
    assert chat.handle(word) is False


def test_help_says_that_any_terminal_command_can_follow_a_slash(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/help")

    assert "Any other command of the terminal works here too" in person.screen
    assert "/block list" in person.screen
    assert "/tool list" in person.screen


def test_verify_and_show_a_block(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(("get_block_about", {"ontology": "library", "entity": "Book"})), says("Here.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("Show me Book.")
    (block,) = BlockStore(workspace.blocks_dir).all()

    chat.handle(f"/show {block.id}")
    chat.handle(f"/verify {block.id}")

    assert f"Block {block.id}@{block.latest.version}" in person.screen
    assert f"Verified {block.id}@{block.latest.version}" in person.screen
    assert BlockStore(workspace.blocks_dir).get(block.id).latest.verified_by == "ann"
    assert chat.owed.text.startswith(
        f"[Note from the program: The person verified block {block.id}"
    )


def test_unverify_takes_a_block_out_of_long_term_memory_again(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(("get_block_about", {"ontology": "library", "entity": "Book"})), says("Here.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("Show me Book.")
    (block,) = BlockStore(workspace.blocks_dir).all()
    chat.handle(f"/verify {block.id}")

    chat.handle(f"/unverify {block.id}")

    # The mark is gone, the block is still there, and the model will be told.
    assert f"No longer verified: {block.id}@{block.latest.version}" in person.screen
    assert not BlockStore(workspace.blocks_dir).get(block.id).latest.verified
    assert chat.owed.text.endswith(
        f"[Note from the program: The person took block {block.id}@{block.latest.version} "
        "out of long-term memory; it is no longer verified.]"
    )


def test_unverify_says_when_a_block_is_not_verified(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(("get_block_about", {"ontology": "library", "entity": "Book"})), says("Here.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("Show me Book.")
    (block,) = BlockStore(workspace.blocks_dir).all()

    chat.handle(f"/unverify {block.id}")

    assert f"Error: block {block.id}@{block.latest.version} is not verified" in person.screen
    assert chat.owed.text == ""


def test_problems_with_commands_are_explained(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/accept p-0000000000")
    chat.handle("/show b-0000000000")
    chat.handle("/verify b-0000000000")

    assert "Error: no proposal 'p-0000000000'" in person.screen
    assert "Error: no block 'b-0000000000'" in person.screen


def test_clear_starts_a_fresh_conversation(workspace: Workspace) -> None:
    model = ScriptedProvider([says("One."), says("Two.")])
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("First.")
    first = chat.record.id

    chat.handle("/clear")
    chat.handle("Second.")

    assert chat.record.id != first
    assert RunStore(workspace.runs_dir).get(first).outcome == "closed"
    # The fresh conversation gets the briefing again.
    assert "Ontology library" in model.sent[-1].text


# ----- when a turn does not end normally -------------------------------------------------


class SlowArguments(Arguments):
    text: str = Field(description="Anything.")


def _pressed_ctrl_c(_context: ToolContext, _arguments: SlowArguments) -> str:
    raise KeyboardInterrupt


def test_ctrl_c_stops_the_turn_and_the_chat_goes_on(workspace: Workspace) -> None:
    # A registry whose search tool is interrupted while it runs.
    interrupted = Tool(
        name="search_entities",
        group="test",
        effect="read",
        description="Stands in for a tool that is running when Ctrl-C is pressed.",
        parameters=SlowArguments,
        handler=_pressed_ctrl_c,
    )
    model = ScriptedProvider([calls(("search_entities", {"text": "x"})), says("Sure.")])
    person = Person()
    chat = start_chat(workspace, model, person, registry=ToolRegistry([interrupted]))

    chat.handle("Look for x.")
    assert "(Stopped. Type your next message.)" in person.shown

    chat.handle("Never mind.")
    # The unanswered call is answered first, so that the conversation can go on.
    (answer,) = model.sent[-1].answers
    assert (answer.call_id, answer.ok) == ("call-1", False)
    assert "Interrupted by the person" in answer.text
    assert model.sent[-1].text == "Never mind."


def _has_a_bug(_context: ToolContext, _arguments: SlowArguments) -> str:
    """Stands in for a tool with a fault nobody foresaw: not an error meant for the user."""

    raise ZeroDivisionError("a bug nobody foresaw")


def test_a_fault_of_the_program_in_a_tool_is_shown_and_the_chat_goes_on(
    workspace: Workspace,
) -> None:
    faulty = Tool(
        name="search_entities",
        group="test",
        effect="read",
        description="Stands in for a tool with a bug.",
        parameters=SlowArguments,
        handler=_has_a_bug,
    )
    model = ScriptedProvider(
        [calls(("search_entities", {"text": "x"})), says("The search failed."), says("Sure.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person, registry=ToolRegistry([faulty]))

    chat.handle("Look for x.")

    # The person sees the traceback, and where it is kept.
    assert "A tool failed through a fault of the program (a bug)." in person.screen
    assert "Traceback (most recent call last):" in person.screen
    assert "ZeroDivisionError: a bug nobody foresaw" in person.screen
    assert f"semantic-agent run show {chat.record.id} --full" in person.screen
    # The turn went on: the model was told, and answered.
    assert person.shown[-1] == "The search failed."
    assert chat.record.steps[0].calls[0].fault.startswith("Traceback")

    # And so does the chat.
    chat.handle("Never mind.")
    assert person.shown[-1] == "Sure."


def test_a_long_turn_stops_and_can_go_on(workspace: Workspace) -> None:
    search = calls(("search_entities", {"ontology": "library", "text": "book"}))
    model = ScriptedProvider([search, search, says("Done.")])
    person = Person()
    chat = start_chat(workspace, model, person, limits=Limits(max_steps=2))

    chat.handle("Search a lot.")
    assert "used all 2 steps of this turn. Type 'continue'" in person.screen

    chat.handle("continue")
    # The answers it was owed go with the next message.
    assert model.sent[-1].answers[0].call_id == "call-1"
    assert "Done." in person.shown


def test_a_model_that_cannot_be_reached_is_reported(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    assert chat.handle("Hello?")
    assert "Error: the scripted model has no reply left" in person.shown


def test_nothing_is_lost_when_the_model_cannot_be_reached(workspace: Workspace) -> None:
    def unreachable() -> Reply:
        msg = "cannot reach the model"
        raise ProviderError(msg)

    model = ScriptedProvider(
        [
            unreachable,  # the very first message fails
            calls(("search_entities", {"ontology": "library", "text": "novel"})),
            unreachable,  # sending the tool's answer fails
            says("Novel is a kind of Book."),
        ]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Is there a class for novels?")
    assert "Error: cannot reach the model" in person.shown
    # The briefing was not delivered, so it goes with the next message.
    chat.handle("Is there a class for novels?")
    assert "Ontology library" in model.sent[1].text
    assert "Error: cannot reach the model" in person.shown[-1]

    # The answer to the tool call was not delivered either; it goes with the next message.
    chat.handle("Please go on.")
    (answer,) = model.sent[-1].answers
    assert answer.call_id == "call-1"
    assert "class  Novel" in answer.text
    assert person.shown[-1] == "Novel is a kind of Book."
    assert chat.record.problem == "cannot reach the model"  # the record keeps the last error


def test_a_chat_in_which_the_model_never_replied_leaves_no_record(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("Hello?")  # fails: the model has nothing to say
    chat.handle("/clear")
    kept = chat.close()

    assert kept is None
    assert RunStore(workspace.runs_dir).all() == []


def test_a_conversation_too_long_for_the_model_is_told_apart_from_a_long_reply(
    workspace: Workspace,
) -> None:
    # The reply broke off in the middle of a tool call, because the whole
    # conversation is longer than the model can read.
    half_a_call = replace(calls(("list_ontologies", {}), text="Let me"), stop="too_long")
    model = ScriptedProvider([half_a_call, says("Hello.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Go through everything once more.")

    # The chat says what helps: not a shorter question, a fresh conversation.
    assert person.shown[-1] == (
        "(The conversation has grown longer than this model can read. /clear starts a fresh one.)"
    )
    # The call was not run, and has its answer all the same.
    assert chat.record.steps[0].calls == []
    chat.handle("Hi")
    (answer,) = model.sent[1].answers
    assert (answer.ok, answer.text) == (False, "Not run: your reply was cut off.")


def test_a_refusal_leaves_the_chat_usable(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [Reply(text="", calls=(), stop="refused", model="scripted"), says("Hello.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Something the filter declines.")
    chat.handle("Hi")

    assert "(The model declined to answer this." in person.screen
    assert person.shown[-1] == "Hello."


@pytest.mark.parametrize("nothing", ["", " \n"])
def test_an_empty_reply_is_said_to_be_empty(workspace: Workspace, nothing: str) -> None:
    model = ScriptedProvider([says(nothing), says("Hello.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Hi")
    # The person is not left with a new prompt and no word of what happened.
    assert person.shown[-1:] == ["(The model answered nothing. Ask again, or put it another way.)"]

    chat.handle("Hi")
    assert person.shown[-1] == "Hello."
    # The first message did arrive: the briefing is not sent a second time.
    assert model.sent[1].text == "Hi"


def test_an_empty_reply_after_a_tool_is_said_to_be_empty(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(("search_entities", {"ontology": "library", "text": "novel"})), says("")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Is there a class for novels?")

    assert person.shown[-2:] == [
        "  · search_entities ontology='library' text='novel'  ok",
        "(The model answered nothing. Ask again, or put it another way.)",
    ]


# ----- the command ----------------------------------------------------------------------


def test_a_chat_says_at_its_start_which_tools_are_switched_off(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.switches_file.write_text('[tools]\nwrite_block = "off"\n', encoding="utf-8")
    model = ScriptedProvider([says("Hello.")])
    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", lambda _config, *, report: model)
    built = [name for name in AGENTS["assistant"].tools if default_registry().find(name)]

    result = runner.invoke(
        app, ["chat", "--by", "ann", "--project", str(workspace.root)], input="Hi\n/quit\n"
    )

    assert (
        f"Switches: the project's switches.toml; {len(built) - 1} of the assistant's "
        f"{len(built)} tools are on; off: write_block."
    ) in result.output.splitlines()


def test_a_chat_can_be_started_with_an_effort(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_with: list[object] = []

    def make(config: object, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return ScriptedProvider([says("Hello.")])

    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", make)
    start = ["chat", "--by", "ann", "--project", str(workspace.root)]

    with_a_level = runner.invoke(app, [*start, "--effort", "high"], input="Hi\n/quit\n")
    not_a_level = runner.invoke(app, [*start, "--effort", "minimal"], input="/quit\n")

    # The first line names the level, and the model is made with it.
    assert (
        "Semantic Agent chat · model 'claude' (claude-opus-5-5, at Anthropic), effort high"
        in with_a_level.output
    )
    assert made_with[0].effort == "high"  # type: ignore[attr-defined]
    # A level the model does not take is refused before the chat starts.
    assert not_a_level.exit_code == 1
    assert "--effort is one of: " in not_a_level.output
    assert "'minimal' is not a level of 'claude'" in not_a_level.output
    assert len(made_with) == 1


def test_the_chat_command(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedProvider([says("Hello, I can help with the library ontology.")])
    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", lambda _config, *, report: model)

    result = runner.invoke(
        app, ["chat", "--by", "ann", "--project", str(workspace.root)], input="Hi\n/quit\n"
    )

    assert result.exit_code == 0
    assert "Semantic Agent chat · model 'claude' (claude-opus-5-5, at Anthropic)" in result.output
    assert "Hello, I can help with the library ontology." in result.output
    assert "Chat kept as r-" in result.output


def test_the_chat_takes_your_name_from_the_system_settings(
    workspace: Workspace, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    model = ScriptedProvider([])
    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", lambda _config, *, report: model)

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(workspace.root)], input="/config\n/quit\n"
    )

    assert "you:        Ann" in result.output


def test_the_chat_does_not_start_with_notes_it_cannot_read(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An editor saved the notes as Latin-1: the "é" is one byte that is not UTF-8.
    (workspace.root / "AGENTS.md").write_bytes("Réponds en français.\n".encode("latin-1"))
    model = ScriptedProvider([])
    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", lambda _config, *, report: model)

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(workspace.root)], input="/quit\n"
    )

    # A message, and not a UnicodeDecodeError.
    assert result.exit_code == 1
    assert "AGENTS.md: it is not text in UTF-8" in result.output


def test_the_assistant_is_only_for_chat(workspace: Workspace) -> None:
    result = runner.invoke(
        app, ["agent", "run", "assistant", "Hi.", "--project", str(workspace.root)]
    )

    assert result.exit_code == 1
    assert "start it with 'semantic-agent chat'" in result.output


# ----- settings: the model, effort, steps ---------------------------------------------

# A project's models file with two models, and the manifest that names the usual one.
TWO_MODELS = (
    "# my models\n"
    '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n\n'
    '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
    'base_url = "http://localhost:8000/v1"\n'
)
MANIFEST_OF_TWO_MODELS = (
    '[ontologies.library]\nsource = "library.ttl"\n\n# my settings\n[agents]\nmodel = "claude"\n'
)


@pytest.fixture
def two_models(workspace: Workspace) -> Workspace:
    """The library workspace, with two models declared: claude (the usual one) and local."""

    write_manifest(workspace.root, MANIFEST_OF_TWO_MODELS)
    write_models_file(workspace.root, TWO_MODELS)
    return Workspace.load(workspace.root)


class Models:
    """Stands in for the real providers: one scripted model per model name."""

    def __init__(self, **scripted: ScriptedProvider) -> None:
        self.scripted = scripted
        self.configs: list[ModelConfig] = []  # every model that was asked for

    def make(self, config: ModelConfig) -> ScriptedProvider:
        self.configs.append(config)
        name = "claude" if config.provider == "anthropic" else "local"
        return self.scripted[name]


def chat_with(workspace: Workspace, models: Models, person: Person, **more: Any) -> ChatSession:
    return ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=models.make,
        **more,
    )


def test_what_the_person_typed_is_kept_with_its_step(workspace: Workspace) -> None:
    chat = start_chat(workspace, ScriptedProvider([says("Hello.")]), Person())

    chat.handle("Hi there")

    # Without the briefing that the program put in front of it.
    assert chat.record.steps[0].person == "Hi there"
    assert chat.record.steps[0].sent.endswith("Hi there")
    assert chat.record.steps[0].sent != "Hi there"


def test_another_model_is_given_the_conversation_so_far(two_models: Workspace) -> None:
    claude = ScriptedProvider([says("Novel is a kind of Book.")])
    local = ScriptedProvider([says("Yes, I agree.")])
    person = Person()
    chat = chat_with(two_models, Models(claude=claude, local=local), person)

    chat.handle("Is there a class for novels?")
    chat.handle("/model local")
    chat.handle("Do you agree?")

    assert "Now using 'local': qwen, at http://localhost:8000/v1." in person.screen
    # The second model was handed the first exchange, and then got the question.
    (earlier,) = local.history
    assert earlier.text.endswith("Is there a class for novels?")
    assert earlier.reply == "Novel is a kind of Book."
    # A note tells it that it is another model than the one that spoke before.
    assert local.sent[0].text.startswith(
        "[Note from the program: The person changed the model. What was said and done so far "
        "is handed to you as it was recorded; go on from there.]"
    )
    assert local.sent[0].text.endswith("Do you agree?")
    assert person.shown[-1] == "Yes, I agree."
    # It is one conversation, in one record, which says who answered each step.
    assert len(chat.record.steps) == 2
    assert chat.record.model == "qwen"


def test_a_model_chosen_before_anything_was_said_gets_no_note(two_models: Workspace) -> None:
    local = ScriptedProvider([says("Hello.")])
    chat = chat_with(two_models, Models(claude=ScriptedProvider([]), local=local), Person())

    chat.handle("/model local")
    chat.handle("Hi there")

    # Nothing was said before, so there is no change to tell the model about.
    assert "The person changed the model" not in local.sent[0].text
    assert local.sent[0].text.endswith("Hi there")


def test_the_models_are_listed_with_the_one_in_use_marked(two_models: Workspace) -> None:
    person = Person()
    chat = chat_with(two_models, Models(claude=ScriptedProvider([])), person)

    chat.handle("/model")

    # Each model says where it is declared.
    assert "  * claude     claude-opus-5-5, at Anthropic  [project]" in person.shown
    assert "    local      qwen, at http://localhost:8000/v1  [project]" in person.shown
    assert "Go on with another one: /model NAME." in person.shown
    # It says where models are declared, with full paths.
    models_file = two_models.models_file.resolve()
    assert person.shown[-2] == f"Models for all your work:     {system_models_path()}"
    assert person.shown[-1] == f"Models for this workspace:    {models_file}"


def test_with_one_model_the_chat_says_how_to_add_another(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/model")

    assert "  * claude     claude-opus-5-5, at Anthropic, effort medium  [built in]" in person.shown
    # The models of the two programs are there by themselves, to be named.
    assert (
        "    codex      its usual model, at the codex program on this machine  [built in]"
        in person.shown
    )
    assert "To add a model, for example a vLLM server, put these lines" in person.shown
    assert "  [models.local]" in person.shown
    assert person.shown[-2] == f"Models for all your work:     {system_models_path()}"


def test_a_model_that_cannot_be_used_leaves_the_chat_as_it_was(two_models: Workspace) -> None:
    def unusable(config: ModelConfig) -> ScriptedProvider:
        if config.provider == "openai-compatible":
            msg = "the openai library is not installed"
            raise ProviderError(msg)
        return claude

    claude = ScriptedProvider([says("Still here.")])
    person = Person()
    chat = ChatSession(
        two_models,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=unusable,
    )

    chat.handle("/model local")
    chat.handle("/model gpt")
    chat.handle("Hello?")

    assert "Error: the openai library is not installed" in person.shown
    assert any("no model named 'gpt'" in line for line in person.shown)
    assert chat.model_name == "claude"
    assert person.shown[-1] == "Still here."


def test_effort_is_changed_for_the_rest_of_the_chat(two_models: Workspace) -> None:
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)

    chat.handle("/effort high")
    chat.handle("/effort enormous")

    assert models.configs[-1].effort == "high"
    assert "Effort is now high. /save keeps it for next time." in person.shown
    assert "Effort is one of: low, medium, high, xhigh, max." in person.shown

    # A server of one's own takes the levels OpenAI has.
    chat.handle("/model local")
    chat.handle("/effort minimal")
    on_the_server = models.configs[-1]  # the model the chat asked for last
    assert (on_the_server.provider, on_the_server.effort) == ("openai-compatible", "minimal")
    assert person.shown[-1] == "Effort is now minimal. /save keeps it for next time."

    # A model reached through a program takes the levels of its program:
    # the codex program has one that no other has, and not the lowest two.
    chat.handle("/model codex")
    chat.handle("/effort ultra")
    through_codex = models.configs[-1]
    assert (through_codex.provider, through_codex.effort) == ("codex", "ultra")
    assert person.shown[-1] == "Effort is now ultra. /save keeps it for next time."
    chat.handle("/effort minimal")
    assert person.shown[-1] == "Effort is one of: low, medium, high, xhigh, max, ultra."
    chat.handle("/model claude-code")
    chat.handle("/effort ultra")
    assert person.shown[-1] == "Effort is one of: low, medium, high, xhigh, max."


def test_effort_off_takes_the_level_off_again_and_save_takes_it_out_of_the_table(
    two_models: Workspace,
) -> None:
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)
    took_off = (
        "Effort is no longer set: the model's own default holds. /save keeps it for next time."
    )

    # A level is set and kept: the model's table holds it.
    chat.handle("/effort high")
    chat.handle("/save project")
    assert 'effort = "high"' in two_models.models_file.read_text(encoding="utf-8")

    # It is taken off: the model is asked for without any level ...
    chat.handle("/effort off")
    assert person.shown[-1] == took_off
    assert models.configs[-1].effort is None
    # ... and /save takes the line out of the table. The rest of it stays.
    chat.handle("/save project")
    text = two_models.models_file.read_text(encoding="utf-8")
    assert "effort" not in text
    assert Workspace.load(two_models.root).model()[1].model == "claude-opus-5-5"

    # Typed again, there is nothing to take off: the same words, and the
    # model is not asked for anew.
    asked_for = len(models.configs)
    chat.handle("/effort off")
    assert person.shown[-1] == took_off
    assert len(models.configs) == asked_for


def test_effort_off_is_not_the_level_none(workspace: Workspace) -> None:
    # A model at OpenAI has a level called "none", which is sent. "off"
    # sends nothing.
    write_models_file(
        workspace.root,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\neffort = "high"\n',
    )
    models = Models(local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(Workspace.load(workspace.root), models, person)

    chat.handle("/effort none")
    assert models.configs[-1].effort == "none"
    chat.handle("/effort off")
    assert models.configs[-1].effort is None


def test_effort_typed_alone_shows_the_model_its_effort_and_the_levels(
    two_models: Workspace,
) -> None:
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)

    # No level is set for the model.
    chat.handle("/effort")
    assert person.shown == [
        "  model:      claude: claude-opus-5-5, at Anthropic",
        "  provider:   anthropic",
        "  effort:     not set (the model's own default holds)",
        "  levels:     low, medium, high, xhigh, max (not every model takes every level)",
        "Type /effort LEVEL to set one, or /effort off to take it off.",
    ]

    # With a level, and for another kind of model, which has other levels.
    chat.handle("/model local")
    chat.handle("/effort minimal")
    person.shown.clear()
    chat.handle("/effort")
    assert person.shown == [
        "  model:      local: qwen, at http://localhost:8000/v1",
        "  provider:   openai-compatible",
        "  effort:     minimal",
        "  levels:     none, minimal, low, medium, high, xhigh, max "
        "(not every model takes every level)",
        "Type /effort LEVEL to set one, or /effort off to take it off.",
    ]
    # /config says the same three lines, in the same words.
    person.shown.clear()
    chat.handle("/config")
    assert person.shown[:3] == [
        "  model:      local: qwen, at http://localhost:8000/v1",
        "  provider:   openai-compatible",
        "  effort:     minimal",
    ]


def test_effort_typed_alone_without_a_model_says_how_to_choose_one(
    no_usual_model: Workspace,
) -> None:
    person = Person()
    chat = chat_with(no_usual_model, Models(local=ScriptedProvider([])), person)

    chat.handle("/effort")

    assert person.shown == ["  model:      none chosen yet; choose one with /model NAME"]


def test_effort_cannot_be_set_for_a_model_of_a_chatgpt_plan(workspace: Workspace) -> None:
    write_models_file(workspace.root, '[models.plan]\nprovider = "chatgpt"\nmodel = "gpt-plan"\n')
    models = Models(local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(Workspace.load(workspace.root), models, person)

    chat.handle("/effort high")

    assert person.shown[-1] == "Effort cannot be set for a model of a ChatGPT plan."
    assert models.configs[-1].effort is None
    # Taking a level off is answered as for any model: there is none.
    chat.handle("/effort off")
    assert person.shown[-1].startswith("Effort is no longer set: ")
    # Typed alone, it says so for this model, and lists no levels.
    person.shown.clear()
    chat.handle("/effort")
    assert person.shown == [
        "  model:      plan: gpt-plan, at OpenAI (ChatGPT plan)",
        "  provider:   chatgpt",
        "  effort:     cannot be set for a model of a ChatGPT plan",
    ]


def test_effort_is_changed_for_a_model_at_openai_with_its_own_levels(
    workspace: Workspace,
) -> None:
    # A model at OpenAI itself: its table names no base_url.
    write_models_file(
        workspace.root, '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n'
    )
    write_manifest(
        workspace.root,
        workspace.manifest.read_text(encoding="utf-8") + '\n[agents]\nmodel = "thinker"\n',
    )
    models = Models(local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(Workspace.load(workspace.root), models, person)

    chat.handle("/effort none")  # a level Claude does not have
    chat.handle("/effort enormous")

    assert models.configs[-1].effort == "none"
    assert "Effort is now none. /save keeps it for next time." in person.shown
    assert "Effort is one of: none, minimal, low, medium, high, xhigh, max." in person.shown


def test_every_effort_the_chat_offers_is_one_the_manifest_allows() -> None:
    for level in CLAUDE_EFFORTS:
        ModelConfig(provider="anthropic", model="claude-opus-5-5", effort=level)
    for level in OPENAI_EFFORTS:
        ModelConfig(provider="openai", model="gpt-thinker", effort=level)
        ModelConfig(
            provider="openai-compatible", model="qwen", base_url="http://x/v1", effort=level
        )


def test_a_turn_stopped_by_the_limit_on_its_time_says_so(workspace: Workspace) -> None:
    search = calls(("search_entities", {"ontology": "library", "text": "book"}))
    model = ScriptedProvider([search, says("Done.")])
    person = Person()
    # No time at all: it has run out when the model's first reply is there.
    chat = start_chat(workspace, model, person, limits=Limits(max_steps=16, max_seconds=0))

    chat.handle("Search a lot.")

    # It was the time, not the steps, and /steps would not help.
    assert person.shown[-1] == (
        "(The assistant worked for the 0 seconds a turn may take. Type 'continue' to let it "
        "go on. The limit is max_seconds in [agents] of your settings.)"
    )


def test_the_steps_per_turn_can_be_changed(workspace: Workspace) -> None:
    search = calls(("search_entities", {"ontology": "library", "text": "book"}))
    model = ScriptedProvider([search, search, says("Done.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("/steps 1")
    chat.handle("Search a lot.")
    chat.handle("/steps many")

    assert "The assistant may now take 1 steps per turn." in person.shown
    assert "used all 1 steps of this turn" in person.screen
    assert person.shown[-1] == "Give a number of steps between 1 and 500, such as /steps 40."


def test_steps_with_a_character_that_only_looks_like_a_number_is_answered(
    workspace: Workspace,
) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    # Python calls "²" a digit, and cannot make a number of it.
    chat.handle("/steps ²")

    assert person.shown[-1] == "Give a number of steps between 1 and 500, such as /steps 40."
    assert chat.limits.max_steps == 16  # as it was


def test_config_shows_the_settings_in_use(two_models: Workspace) -> None:
    person = Person()
    chat = chat_with(two_models, Models(claude=ScriptedProvider([])), person)

    chat.handle("/config")

    # The model, its provider and its effort, each on a line of its own:
    # the lines that /effort shows as well.
    assert person.shown[:3] == [
        "  model:      claude: claude-opus-5-5, at Anthropic",
        "  provider:   anthropic",
        "  effort:     not set (the model's own default holds)",
    ]
    assert "  limits:     16 steps and 300 seconds per turn" in person.shown
    assert "  you:        ann (written into what you accept and verify)" in person.shown
    assert "  this chat:  not kept yet" in person.shown


def test_save_keeps_the_settings_for_all_your_work(
    workspace: Workspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # This workspace declares no model, so agents use the built-in one.
    manifest_before = manifest_path(workspace.root).read_text(encoding="utf-8")
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/effort low")
    chat.handle("/steps 40")
    chat.handle("/save")

    # The system settings file was made, and holds what the chat used.
    assert person.shown[-1] == (
        f"Saved to {system_config_path()}: model 'claude', 40 steps per turn, auto memory off."
    )
    system = load_system_config()
    assert system.models["claude"].effort == "low"
    assert (system.agents.model, system.agents.max_steps) == ("claude", 40)
    assert "# [you]" in system_config_path().read_text(encoding="utf-8")  # with its explanations
    # The model's own table is in the models file, and nowhere else.
    assert "[models.claude]" in system_models_path().read_text(encoding="utf-8")
    assert "[models." not in system_config_path().read_text(encoding="utf-8")
    # The manifest was not touched, and another workspace gets the same settings.
    assert manifest_path(workspace.root).read_text(encoding="utf-8") == manifest_before
    elsewhere = tmp_path_factory.mktemp("elsewhere")  # another, empty workspace
    write_manifest(elsewhere, "")
    other = Workspace.load(elsewhere)
    assert other.model()[1].effort == "low"
    assert other.settings.agents.max_steps == 40


def test_save_makes_a_model_of_the_workspace_known_everywhere(two_models: Workspace) -> None:
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)

    chat.handle("/model local")
    chat.handle("/save")

    # The model was declared in the manifest only; the system file now has its table.
    saved = load_system_config().models["local"]
    assert (saved.provider, saved.model) == ("openai-compatible", "qwen")
    assert saved.base_url == "http://localhost:8000/v1"


def test_save_says_when_the_manifest_still_wins(two_models: Workspace) -> None:
    # The manifest of this workspace names claude as the model agents use.
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)

    chat.handle("/model local")
    chat.handle("/save")

    assert person.shown[-1] == (
        "This workspace's manifest sets the model itself, and that is what counts here. "
        "/save project changes it."
    )
    assert Workspace.load(two_models.root).model()[0] == "claude"


def test_save_stays_in_a_project_that_does_not_use_the_system_workspace(
    workspace: Workspace,
) -> None:
    with manifest_path(workspace.root).open("a", encoding="utf-8") as manifest:
        manifest.write("\n[system]\nsystem_workspace = false\n")
    person = Person()
    chat = start_chat(Workspace.load(workspace.root), ScriptedProvider([]), person)

    chat.handle("/steps 40")
    chat.handle("/save")  # not "/save project": there is nowhere else to save to

    manifest_file = manifest_path(workspace.root).resolve()
    assert (
        person.shown[-1]
        == f"Saved to {manifest_file}: model 'claude', 40 steps per turn, auto memory off."
    )
    assert not system_config_path().exists()  # nothing was written for all your work
    assert Workspace.load(workspace.root).settings.agents.max_steps == 40

    chat.handle("/model")
    assert "Models for all your work:     not used (system_workspace = false)" in person.shown


def test_save_takes_only_project_as_a_word(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/save everywhere")

    assert person.shown[-1].startswith("Type /save to keep the settings for all your work")
    assert not system_config_path().exists()


def test_save_project_keeps_the_settings_in_the_manifest(two_models: Workspace) -> None:
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)

    chat.handle("/model local")
    chat.handle("/steps 40")
    chat.handle("/save project")

    manifest = manifest_path(two_models.root).resolve()
    assert (
        person.shown[-1]
        == f"Saved to {manifest}: model 'local', 40 steps per turn, auto memory off."
    )
    assert not system_config_path().exists()  # nothing was written for all your work
    saved = Workspace.load(two_models.root)
    assert saved.model()[0] == "local"
    assert saved.config.agents.max_steps == 40
    # The rest of both files is as it was, comments included.
    assert "# my settings" in manifest_path(two_models.root).read_text(encoding="utf-8")
    text = two_models.models_file.read_text(encoding="utf-8")
    assert "# my models" in text
    assert 'base_url = "http://localhost:8000/v1"' in text


def test_save_project_writes_a_table_for_the_built_in_model(workspace: Workspace) -> None:
    # This workspace declares no model, so agents use the built-in one.
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/effort low")
    chat.handle("/save project")

    name, config = Workspace.load(workspace.root).model()
    assert (name, config.model, config.effort) == ("claude", "claude-opus-5-5", "low")
    assert Workspace.load(workspace.root).settings.origins["models.claude"] == "project"


def test_save_keeps_the_permissions_of_the_systems_two_files(
    workspace: Workspace, system_home: Path
) -> None:
    # Two files that only their owner may read and write, as somebody sets
    # them who has written a password into a base_url.
    settings_file, models = system_home / "config.toml", system_home / "models.toml"
    settings_file.write_text("[agents]\nmax_steps = 30\n", encoding="utf-8")
    models.write_text(
        '[models.other]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n', encoding="utf-8"
    )
    settings_file.chmod(0o600)
    models.chmod(0o600)
    person = Person()
    chat = start_chat(Workspace.load(workspace.root), ScriptedProvider([]), person)

    chat.handle("/effort low")  # so that /save has something to write into the models file
    chat.handle("/steps 40")
    chat.handle("/save")

    # Both were written anew ...
    assert person.shown[-1].startswith(f"Saved to {settings_file}: ")
    assert "max_steps = 40" in settings_file.read_text(encoding="utf-8")
    assert 'effort = "low"' in models.read_text(encoding="utf-8")
    # ... and nobody else can read either of them now.
    assert stat.S_IMODE(settings_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(models.stat().st_mode) == 0o600


def test_save_writes_the_files_that_the_systems_two_links_lead_to(
    workspace: Workspace, system_home: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # As somebody has it who keeps the settings of all programs in one
    # folder, with a link where each program looks for its own.
    dotfiles = tmp_path_factory.mktemp("dotfiles")
    (dotfiles / "config.toml").write_text("[agents]\nmax_steps = 30\n", encoding="utf-8")
    settings_file, models = system_home / "config.toml", system_home / "models.toml"
    settings_file.symlink_to(dotfiles / "config.toml")
    models.symlink_to(dotfiles / "models.toml")  # a models file is not there yet
    person = Person()
    chat = start_chat(Workspace.load(workspace.root), ScriptedProvider([]), person)

    chat.handle("/effort low")  # so that /save has a table to write into the models file
    chat.handle("/steps 40")
    chat.handle("/save")

    assert person.shown[-1].startswith(f"Saved to {settings_file}: ")
    # The links are links as before, and the files in the folder hold the
    # new settings. (Before, each link became an ordinary file, and the
    # folder kept the old text.)
    assert settings_file.is_symlink()
    assert models.is_symlink()
    assert "max_steps = 40" in (dotfiles / "config.toml").read_text(encoding="utf-8")
    assert "[models.claude]" in (dotfiles / "models.toml").read_text(encoding="utf-8")
    assert sorted(path.name for path in dotfiles.iterdir()) == ["config.toml", "models.toml"]


def refuse_to_write(monkeypatch: pytest.MonkeyPatch, settings_file: Path) -> None:
    """Make the write of ``settings_file`` fail, as a full disk would; every other write works.

    ``/save`` writes two files, the models file first (``save_with_settings``
    in ``models_file.py``). This lets the second write fail after the first.
    """

    def write(target: Path, content: bytes) -> None:
        if target.resolve() == settings_file.resolve():
            raise OSError(28, "No space left on device")
        write_safely(target, content)

    monkeypatch.setattr("semantic_agent.models_file.write_safely", write)


def test_a_save_that_fails_half_way_leaves_both_of_the_systems_files_as_they_were(
    two_models: Workspace,
    system_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent.models_file")
    settings_file, models = system_home / "config.toml", system_home / "models.toml"
    settings_file.write_text("# my settings\n[agents]\nmax_steps = 30\n", encoding="utf-8")
    models.write_text(
        '# my models\n[models.other]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n',
        encoding="utf-8",
    )
    before = (settings_file.read_bytes(), models.read_bytes())
    person = Person()
    chat = chat_with(Workspace.load(two_models.root), Models(claude=ScriptedProvider([])), person)
    refuse_to_write(monkeypatch, settings_file)

    chat.handle("/save")

    assert person.shown[-1] == (
        f"Error: cannot edit {settings_file}: [Errno 28] No space left on device"
    )
    # The models file was written first, with the model's table; it is put back.
    assert (settings_file.read_bytes(), models.read_bytes()) == before
    # The debug log says what was done about it, with the two paths and nothing
    # of what the files hold. (A failed write cannot be had by running a
    # command, so the line is read where it is written.)
    assert (
        f"the settings file {settings_file} could not be written: the models file "
        f"{models} is put back as it was"
    ) in [record.getMessage() for record in caplog.records]


def test_a_save_that_fails_half_way_takes_a_new_models_file_away_again(
    two_models: Workspace, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Neither of the system's files is there yet.
    settings_file, models = system_home / "config.toml", system_home / "models.toml"
    person = Person()
    chat = chat_with(two_models, Models(claude=ScriptedProvider([])), person)
    refuse_to_write(monkeypatch, settings_file)

    chat.handle("/save")

    assert person.shown[-1].startswith(f"Error: cannot edit {settings_file}: ")
    assert not models.exists()
    assert not settings_file.exists()


@pytest.mark.parametrize("the_models_file", ["is there already", "is not there yet"])
def test_a_save_that_fails_half_way_leaves_a_link_and_what_it_leads_to_as_they_were(
    two_models: Workspace,
    system_home: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    the_models_file: str,
) -> None:
    # The system's models file is a link into another folder.
    dotfiles = tmp_path_factory.mktemp("dotfiles")
    kept = dotfiles / "models.toml"
    earlier = '# my models\n[models.other]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    if the_models_file == "is there already":
        kept.write_text(earlier, encoding="utf-8")
    settings_file, models = system_home / "config.toml", system_home / "models.toml"
    models.symlink_to(kept)
    person = Person()
    chat = chat_with(Workspace.load(two_models.root), Models(claude=ScriptedProvider([])), person)
    refuse_to_write(monkeypatch, settings_file)

    chat.handle("/save")

    assert person.shown[-1].startswith(f"Error: cannot edit {settings_file}: ")
    # The models file was written first, through the link. It is put back
    # as it was, and the link is a link as before.
    assert models.is_symlink()
    if the_models_file == "is there already":
        assert kept.read_text(encoding="utf-8") == earlier
    else:
        assert not kept.exists()
    assert [path.name for path in dotfiles.iterdir() if path.name.endswith(".part")] == []


def test_a_save_project_that_fails_half_way_leaves_both_of_the_projects_files_as_they_were(
    two_models: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, models = two_models.manifest, two_models.models_file
    before = (manifest.read_bytes(), models.read_bytes())
    person = Person()
    chat = chat_with(two_models, Models(claude=ScriptedProvider([])), person)
    chat.handle("/effort high")  # so that /save has a table to change
    refuse_to_write(monkeypatch, manifest)

    chat.handle("/save project")

    assert person.shown[-1] == f"Error: cannot write {manifest}: No space left on device"
    assert (manifest.read_bytes(), models.read_bytes()) == before


def test_a_save_says_so_when_the_models_file_cannot_be_put_back_either(
    two_models: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, models = two_models.manifest, two_models.models_file
    person = Person()
    chat = chat_with(two_models, Models(claude=ScriptedProvider([])), person)
    chat.handle("/effort high")
    refuse_to_write(monkeypatch, manifest)

    def cannot_put_back(_path: Path, _contents: bytes | None) -> None:
        raise OSError(13, "Permission denied")

    monkeypatch.setattr("semantic_agent.models_file.put_back", cannot_put_back)

    chat.handle("/save project")

    # The error names the file that is left changed.
    assert person.shown[-1] == (
        f"Error: cannot write {manifest}: [Errno 28] No space left on device. And {models}, "
        "which was written first, could not be put back as it was: [Errno 13] Permission "
        "denied. It is left changed: look at the table of the model in it"
    )
    assert 'effort = "high"' in models.read_text(encoding="utf-8")


def test_save_project_does_not_copy_a_model_of_the_system(
    workspace: Workspace, system_home: Path
) -> None:
    (system_home / "models.toml").write_text(
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n', encoding="utf-8"
    )
    person = Person()
    chat = start_chat(Workspace.load(workspace.root), ScriptedProvider([]), person)

    chat.handle("/save project")

    # The manifest names the model; its table stays in the system's models
    # file alone, and the project gets no models file for it.
    manifest = manifest_path(workspace.root).read_text(encoding="utf-8")
    assert 'model = "local"' in manifest
    assert not workspace.models_file.exists()
    assert Workspace.load(workspace.root).settings.origins["models.local"] == "system"


def test_save_writes_the_whole_model_over_another_of_the_same_name(
    two_models: Workspace, system_home: Path
) -> None:
    # The system's models file has a model called "local" too, but another one: a Claude model.
    (system_home / "models.toml").write_text(
        '[models.local]\nprovider = "anthropic"\nmodel = "claude-a"\neffort = "high"\n',
        encoding="utf-8",
    )
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    chat = chat_with(Workspace.load(two_models.root), models, Person())

    chat.handle("/model local")  # the manifest's "local", which wins here
    chat.handle("/save")

    # The system file now holds the model in use, and nothing of the other one.
    saved = load_system_config()
    assert saved.agents.model == "local"
    assert saved.models["local"] == chat.config
    assert saved.models["local"].provider == "openai-compatible"
    assert saved.models["local"].base_url == "http://localhost:8000/v1"


def test_save_says_which_model_of_the_same_name_it_replaced(
    two_models: Workspace, system_home: Path
) -> None:
    # The system's models file has a model called "local" too, but another one: a Claude model.
    (system_home / "models.toml").write_text(
        '[models.local]\nprovider = "anthropic"\nmodel = "claude-a"\neffort = "high"\n',
        encoding="utf-8",
    )
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(Workspace.load(two_models.root), models, person)

    chat.handle("/model local")  # the manifest's "local", which wins here
    chat.handle("/save")

    # The line after "Saved to ..." names what the file declared before.
    saved_line = (
        f"Saved to {system_config_path()}: model 'local', 16 steps per turn, auto memory off."
    )
    assert person.shown[person.shown.index(saved_line) + 1] == (
        "This replaced the model 'local' that the file declared before: "
        "anthropic, claude-a, at Anthropic."
    )


def test_save_shows_no_password_of_the_model_it_replaced(
    two_models: Workspace, system_home: Path
) -> None:
    (system_home / "models.toml").write_text(
        '[models.local]\nprovider = "openai-compatible"\nmodel = "other"\n'
        'base_url = "https://ann:secret@gateway.example.org/v1"\n',
        encoding="utf-8",
    )
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(Workspace.load(two_models.root), models, person)

    chat.handle("/model local")
    chat.handle("/save")

    assert (
        "This replaced the model 'local' that the file declared before: "
        "openai-compatible, other, at https://ann:***@gateway.example.org/v1."
    ) in person.shown
    assert "secret" not in "\n".join(person.shown)


def test_save_says_nothing_more_when_the_model_is_the_same(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/effort low")
    chat.handle("/save")
    chat.handle("/effort high")
    chat.handle("/save")  # the same model again, with another effort

    assert load_system_config().models["claude"].effort == "high"
    assert not [line for line in person.shown if line.startswith("This replaced")]


def test_save_project_says_which_model_of_the_same_name_it_replaced(
    two_models: Workspace,
) -> None:
    models = Models(claude=ScriptedProvider([]), local=ScriptedProvider([]))
    person = Person()
    chat = chat_with(two_models, models, person)
    chat.handle("/model local")
    # While the chat is open, the models file is changed: "local" is now another model.
    write_models_file(two_models.root, TWO_MODELS.replace('model = "qwen"', 'model = "qwen-3"'))

    chat.handle("/save project")

    assert person.shown[-1] == (
        "This replaced the model 'local' that the file declared before: "
        "openai-compatible, qwen-3, at http://localhost:8000/v1."
    )
    assert Workspace.load(two_models.root).model()[1].model == "qwen"


def test_save_project_reads_the_system_file_afresh(workspace: Workspace, system_home: Path) -> None:
    (system_home / "models.toml").write_text(
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n', encoding="utf-8"
    )
    person = Person()
    chat = start_chat(Workspace.load(workspace.root), ScriptedProvider([]), person)
    in_use = chat.config
    # While the chat is open, another program takes the model out of the system's file.
    (system_home / "models.toml").write_text("", encoding="utf-8")

    chat.handle("/save project")

    # The project's models file now declares the model, and the project opens with it.
    assert person.shown[-1].startswith("Saved to ")
    assert Workspace.load(workspace.root).model() == ("local", in_use)


# ----- a chat that starts without a model ------------------------------------------------


@pytest.fixture
def no_usual_model(workspace: Workspace) -> Workspace:
    """The library workspace, with two models declared and none named as the usual one."""

    write_manifest(
        workspace.root, MANIFEST_OF_TWO_MODELS.replace('[agents]\nmodel = "claude"\n', "")
    )
    write_models_file(workspace.root, TWO_MODELS)
    return Workspace.load(workspace.root)


def test_a_chat_starts_without_a_model_and_the_person_chooses_one(
    no_usual_model: Workspace,
) -> None:
    local = ScriptedProvider([says("Novel is a kind of Book.")])
    models = Models(local=local)
    person = Person()
    chat = chat_with(no_usual_model, models, person)

    # The chat has started, and no model was reached for.
    assert chat.model_name is None
    assert models.configs == []

    # Commands work without a model.
    chat.handle("/proposals")
    assert person.shown[-1] == "No proposals are waiting."

    # A message is not sent anywhere; the chat says how to choose a model.
    chat.handle("Is there a class for novels?")
    assert person.shown[-1] == (
        "Your message was not sent. No model is chosen yet. "
        "Choose one with /model NAME: claude, claude-code, codex, local."
    )
    assert local.sent == []

    # The person chooses a model, and the chat goes on as any other.
    chat.handle("/model local")
    assert person.shown[-1] == (
        "Now using 'local': qwen, at http://localhost:8000/v1. "
        "/save keeps it as your model for next time."
    )
    chat.handle("Is there a class for novels?")
    assert person.shown[-1] == "Novel is a kind of Book."
    # Only the chosen model was reached for, and its first message carries the briefing.
    assert [config.model for config in models.configs] == ["qwen"]
    assert "Ontology library" in local.sent[0].text
    assert local.sent[0].text.endswith("Is there a class for novels?")
    assert chat.record.model == "qwen"


def test_without_a_model_the_settings_say_that_none_is_chosen(no_usual_model: Workspace) -> None:
    person = Person()
    chat = chat_with(no_usual_model, Models(), person)

    chat.handle("/model")
    assert "Models (none is chosen yet):" in person.shown
    assert "    claude     claude-opus-5-5, at Anthropic  [project]" in person.shown
    assert "    local      qwen, at http://localhost:8000/v1  [project]" in person.shown
    assert "Choose one: /model NAME." in person.shown

    chat.handle("/config")
    assert "  model:      none chosen yet; choose one with /model NAME" in person.shown

    how_to_choose = (
        "No model is chosen yet. Choose one with /model NAME: claude, claude-code, codex, local."
    )
    chat.handle("/effort high")
    assert person.shown[-1] == how_to_choose
    chat.handle("/save")
    assert person.shown[-1] == f"There is no model to keep yet. {how_to_choose}"
    assert not system_config_path().exists()  # nothing was written


def test_a_chat_reopened_without_a_model_is_handed_over_once_one_is_chosen(
    no_usual_model: Workspace,
) -> None:
    # An earlier chat, held with the local model and closed.
    first = Models(local=ScriptedProvider([says("Novel is a kind of Book.")]))
    earlier = chat_with(no_usual_model, first, Person(), model_name="local")
    earlier.handle("Is there a class for novels?")
    record = earlier.close()
    assert record is not None

    # It is reopened without naming a model.
    claude = ScriptedProvider([says("Yes, I agree.")])
    person = Person()
    chat = chat_with(
        no_usual_model,
        Models(claude=claude),
        person,
        resume=RunStore(no_usual_model.runs_dir).get(record.id),
    )
    assert chat.record.model == "qwen"  # still the model it was held with

    chat.handle("/model claude")
    chat.handle("Do you agree?")

    # The model that was chosen was handed the earlier exchange.
    (exchange,) = claude.history
    assert exchange.reply == "Novel is a kind of Book."
    assert person.shown[-1] == "Yes, I agree."
    assert chat.record.model == "claude-opus-5-5"


def test_the_chat_command_starts_without_a_model(no_usual_model: Workspace) -> None:
    # No provider is put in place of the real ones: none may be reached for.
    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(no_usual_model.root)], input="Hi\n/quit\n"
    )

    assert result.exit_code == 0
    assert (
        "Semantic Agent chat · No model is chosen yet. "
        "Choose one with /model NAME: claude, claude-code, codex, local."
    ) in result.output
    assert "Your message was not sent." in result.output


# ----- attaching a file ------------------------------------------------------------------


def test_a_file_is_attached_to_the_next_message(workspace: Workspace, tmp_path: Path) -> None:
    record = tmp_path / "coin.txt"
    record.write_text("Title\tModern coin\nMaterial\tsilver\n", encoding="utf-8")
    model = ScriptedProvider([says("Hello."), says("A silver coin.")])
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("Hi")

    chat.handle(f"/file {record}")
    chat.handle("What is this?")

    assert "Attached coin.txt (34 characters). It goes with your next message." in person.shown
    sent = model.sent[-1].text
    assert "[The person attached the file 'coin.txt'. Its content:]" in sent
    assert "Title\tModern coin\nMaterial\tsilver" in sent
    assert sent.endswith("What is this?")
    assert str(tmp_path) not in sent  # only the file's name is passed on
    assert chat.record.steps[-1].person == "What is this?"


@pytest.mark.parametrize("ending", ["\n", ""], ids=["with a last line break", "without one"])
def test_an_attached_file_keeps_the_tab_at_its_end(
    workspace: Workspace, tmp_path: Path, ending: str
) -> None:
    # A table of three columns. The last row's third column is empty, which
    # only the tab at its end says.
    table = tmp_path / "coins.tsv"
    table.write_text("Title\tMaterial\tYear\nModern coin\tsilver\t" + ending, encoding="utf-8")
    model = ScriptedProvider([says("Two columns are filled.")])
    chat = start_chat(workspace, model, Person())

    chat.handle(f"/file {table}")
    chat.handle("What is this?")

    # The file is sent as it is, and the line about its end stands on its own.
    assert (
        "[The person attached the file 'coins.tsv'. Its content:]\n"
        "Title\tMaterial\tYear\n"
        "Modern coin\tsilver\t\n"
        "[End of the file 'coins.tsv'.]"
    ) in model.sent[0].text


def test_a_file_that_cannot_be_attached_is_explained(workspace: Workspace, tmp_path: Path) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)
    (tmp_path / "picture.bin").write_bytes(b"\xff\xfe\x00\x01")

    chat.handle(f"/file {tmp_path / 'nothing.txt'}")
    chat.handle(f"/file {tmp_path / 'picture.bin'}")

    assert person.shown[0].startswith("Error: cannot read")
    assert person.shown[1].endswith("is not a text file.")
    assert chat.owed.text.count("attached") == 0


# ----- reopening a chat ---------------------------------------------------------------------


def test_a_closed_chat_can_be_reopened(workspace: Workspace) -> None:
    first = start_chat(workspace, ScriptedProvider([says("Novel is a kind of Book.")]), Person())
    first.handle("Is there a class for novels?")
    record = first.close()
    assert record is not None

    model = ScriptedProvider([says("Book has no parent.")])
    person = Person()
    reopened = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,
        resume=RunStore(workspace.runs_dir).get(record.id),
    )
    reopened.show_recent()
    reopened.handle("And what is Book a kind of?")

    # The model was handed the earlier conversation.
    (earlier,) = model.history
    assert earlier.reply == "Novel is a kind of Book."
    # It was told that time has passed, in front of the new message.
    sent = model.sent[0].text
    assert sent.startswith("[Note from the program: this conversation was reopened on ")
    assert "The ontologies now have these fingerprints: library " in sent
    assert sent.endswith("And what is Book a kind of?")
    # The person was shown where they were.
    assert "you> Is there a class for novels?" in person.shown
    assert "Novel is a kind of Book." in person.shown
    # New steps are added to the same record.
    kept = reopened.close()
    assert kept is not None
    assert kept.id == record.id
    assert [step.person for step in kept.steps] == [
        "Is there a class for novels?",
        "And what is Book a kind of?",
    ]


def test_earlier_chats_are_listed_and_reopened_from_inside_a_chat(workspace: Workspace) -> None:
    first = start_chat(workspace, ScriptedProvider([says("One.")]), Person())
    first.handle("The first chat")
    earlier = first.close()
    assert earlier is not None
    assert latest_chat(workspace) == earlier

    model = ScriptedProvider([says("Two."), says("Three.")])
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("The second chat")

    chat.handle("/resume")
    assert any(earlier.id in line and "The first chat" in line for line in person.shown)
    assert any("(this chat)" in line for line in person.shown)

    chat.handle(f"/resume {earlier.id}")
    assert f"Reopened {earlier.id}. The chat you were in is kept as " in person.screen
    assert chat.record.id == earlier.id
    assert model.history[0].reply == "One."

    chat.handle("/resume r-0000000000")
    assert "Error: no run 'r-0000000000'" in person.shown[-1]


def a_closed_chat(workspace: Workspace, words: str, *, started: int, closed: int | None) -> Run:
    """Make a chat that was started, and closed, on these days of December 2026.

    ``closed=None`` is a chat that was never closed: its program was killed.
    """

    chat = start_chat(workspace, ScriptedProvider([says("Yes.")]), Person())
    chat.handle(words)
    record = chat.close()
    assert record is not None
    record.started_at = datetime(2026, 12, started, 10, 0, tzinfo=UTC)
    record.ended_at = None if closed is None else datetime(2026, 12, closed, 10, 0, tzinfo=UTC)
    RunStore(workspace.runs_dir).save(record)
    return record


def test_the_most_recent_chat_is_the_one_that_was_used_last(workspace: Workspace) -> None:
    # The older chat was reopened and closed again after the newer one.
    older = a_closed_chat(workspace, "About books", started=1, closed=3)
    newer = a_closed_chat(workspace, "About novels", started=2, closed=2)

    # --continue goes on with the one that was used last, not started last.
    assert latest_chat(workspace) == older

    # /resume lists them in the same order, each with the day it was closed.
    person = Person()
    start_chat(workspace, ScriptedProvider([]), person).handle("/resume")
    assert person.shown[:2] == [
        f"  {older.id}  2026-12-03 10:00    1 steps  About books",
        f"  {newer.id}  2026-12-02 10:00    1 steps  About novels",
    ]


def test_a_chat_that_was_never_closed_counts_by_when_it_was_started(workspace: Workspace) -> None:
    closed = a_closed_chat(workspace, "About books", started=1, closed=3)
    killed = a_closed_chat(workspace, "About novels", started=4, closed=None)
    assert latest_chat(workspace) == killed

    # Closed later than the other was started, the first is the most recent again.
    closed.ended_at = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
    RunStore(workspace.runs_dir).save(closed)
    assert latest_chat(workspace) == closed


def test_a_run_of_an_agent_is_not_a_chat_to_reopen(workspace: Workspace) -> None:
    finish = calls((FINISH, {"answer": "Novel.", "terms": [NS + "Novel"]}))
    run = run_agent(
        AGENTS["explorer"], "Which?", ScriptedProvider([finish]), default_registry(), workspace
    )
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle(f"/resume {run.id}")

    assert person.shown[-1] == f"{run.id} is a run of the agent 'explorer', not a chat."
    assert latest_chat(workspace) is None


# ----- the command: continuing ---------------------------------------------------------------


def test_the_chat_command_continues_the_most_recent_chat(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedProvider([says("Hello, I can help."), says("We were talking about Book.")])
    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", lambda _config, *, report: model)
    command = ["chat", "--by", "ann", "--plain", "--project", str(workspace.root)]

    first = runner.invoke(app, command, input="Tell me about Book\n/quit\n")
    second = runner.invoke(app, [*command, "--continue"], input="Where were we?\n/quit\n")

    assert first.exit_code == 0
    assert "To go on with it later: semantic-agent chat --resume r-" in first.output
    assert second.exit_code == 0
    assert "Reopened chat r-" in second.output
    assert "you> Tell me about Book" in second.output  # where the conversation stood
    assert "We were talking about Book." in second.output
    assert len(RunStore(workspace.runs_dir).all()) == 1  # one conversation, one record


def test_the_chat_command_explains_what_cannot_be_reopened(workspace: Workspace) -> None:
    def run_chat(*options: str) -> tuple[int, str]:
        result = runner.invoke(app, ["chat", *options, "--project", str(workspace.root)])
        return result.exit_code, result.output

    assert run_chat("--continue") == (
        1,
        "Error: there is no earlier chat in this workspace to go on with\n",
    )
    code, output = run_chat("--resume", "r-0000000000")
    assert code == 1
    assert "no run 'r-0000000000'" in output
    code, output = run_chat("--continue", "--resume", "r-0000000000")
    assert code == 1
    assert "either --continue or --resume" in output


def test_the_chat_command_renders_markdown_unless_told_not_to(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = "**Novel** is a kind of `Book`.\n\n| Class | Parent |\n|---|---|\n| Novel | Book |\n"
    command = ["chat", "--project", str(workspace.root)]

    monkeypatch.setattr(
        "semantic_agent.agents.chat.provider_for",
        lambda _config, *, report: ScriptedProvider([says(answer)]),
    )
    rendered = runner.invoke(app, command, input="Hi\n/quit\n").output
    monkeypatch.setattr(
        "semantic_agent.agents.chat.provider_for",
        lambda _config, *, report: ScriptedProvider([says(answer)]),
    )
    plain = runner.invoke(app, [*command, "--plain"], input="Hi\n/quit\n").output

    # Rendered: the marks of Markdown are gone, and the table is drawn.
    assert "**Novel**" not in rendered
    assert "Novel is a kind of Book." in rendered
    assert "|---|" not in rendered
    # Plain: the text is printed as the model wrote it.
    assert "**Novel** is a kind of `Book`." in plain


# ----- watching a turn while it happens ---------------------------------------------------


class Watcher(Person):
    """A person whose terminal can show words while they are written.

    ``events`` holds, in order, what reached the terminal: a piece of the
    words ("piece ..."), the end of the words ("written"), and everything
    else that was shown ("shown ...").
    """

    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def show(self, text: str) -> None:
        super().show(text)
        self.events.append(f"shown {text}")

    def writing(self, piece: str) -> None:
        self.events.append(f"piece {piece}")

    def written(self) -> None:
        self.events.append("written")


def watch_chat(workspace: Workspace, model: ScriptedProvider, watcher: Watcher) -> ChatSession:
    """Start a chat whose output can show words while they are written."""

    return ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(
            show=watcher.show, ask=watcher.ask, writing=watcher.writing, written=watcher.written
        ),
        person="ann",
        make_provider=lambda _config: model,
    )


def test_words_and_tool_calls_appear_as_they_happen(workspace: Workspace) -> None:
    # The model says what it will do and calls a tool; then it answers.
    model = ScriptedProvider(
        [
            calls(
                ("search_entities", {"ontology": "library", "text": "novel"}), text="Let me look."
            ),
            says("Novel is a Book."),
        ]
    )
    watcher = Watcher()
    chat = watch_chat(workspace, model, watcher)

    chat.handle("Is there a class for novels?")

    assert watcher.events == [
        # The first step: its words, piece by piece; then the tool, once it has run.
        "piece Let ",
        "piece me ",
        "piece look.",
        "written",
        "shown   · search_entities ontology='library' text='novel'  ok",
        # The second step: the answer.
        "piece Novel ",
        "piece is ",
        "piece a ",
        "piece Book.",
        "written",
    ]


def test_words_cut_short_by_an_error_are_closed(workspace: Workspace) -> None:
    def breaks_off() -> Reply:
        raise ProviderError("the connection was interrupted")

    watcher = Watcher()
    chat = watch_chat(workspace, ScriptedProvider([breaks_off, says("Here I am.")]), watcher)

    chat.handle("Hello")
    chat.handle("Hello again")

    assert watcher.events == [
        "shown Error: the connection was interrupted",
        "piece Here ",
        "piece I ",
        "piece am.",
        "written",
    ]


def test_an_output_that_cannot_show_words_being_written_prints_them_whole(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider(
        [
            calls(
                ("search_entities", {"ontology": "library", "text": "novel"}), text="Let me look."
            ),
            says("Novel is a Book."),
        ]
    )
    person = Person()
    chat = start_chat(workspace, model, person)  # no `writing` in its output

    chat.handle("Is there a class for novels?")

    assert person.shown == [
        "  · search_entities ontology='library' text='novel'  ok",
        "Let me look.",
        "Novel is a Book.",
    ]


def test_plain_chat_prints_the_words_as_they_arrive_then_the_tool(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedProvider(
        [
            calls(
                ("search_entities", {"ontology": "library", "text": "novel"}), text="Let me look."
            ),
            says("Novel is a Book."),
        ]
    )
    monkeypatch.setattr("semantic_agent.agents.chat.provider_for", lambda _config, *, report: model)

    result = runner.invoke(
        app,
        ["chat", "--plain", "--by", "ann", "--project", str(workspace.root)],
        input="Is there a class for novels?\n/quit\n",
    )

    assert result.exit_code == 0
    output = result.output
    words = output.index("Let me look.")
    tool = output.index("· search_entities")
    answer = output.index("Novel is a Book.")
    assert words < tool < answer


def test_the_terminal_shows_words_while_written_and_prints_them_once_complete() -> None:
    # A terminal ten lines high, written to a text we can read afterwards.
    screen = io.StringIO()
    console = Console(file=screen, force_terminal=True, width=60, height=10, highlight=False)
    display = _TurnDisplay(console)

    with display:
        for number in range(30):  # more lines than fit on the screen
            display.writing(f"- point {number}\n")
        display.written()
        assert display.live is None and display.spinner is not None  # back to the spinner

    assert display.spinner is None
    # The complete text is there, every line of it.
    assert "point 0" in screen.getvalue() and "point 29" in screen.getvalue()


def test_the_display_prints_only_the_complete_words_when_not_on_a_terminal() -> None:
    screen = io.StringIO()
    console = Console(file=screen, force_terminal=False, width=60, highlight=False)
    display = _TurnDisplay(console)

    with display:
        display.writing("Novel is ")
        display.writing("a **Book**.")
        display.written()

    assert screen.getvalue().count("Novel is a Book.") == 1


def test_words_cut_short_stay_on_the_screen() -> None:
    screen = io.StringIO()
    console = Console(file=screen, force_terminal=False, width=60, highlight=False)
    display = _TurnDisplay(console)

    with pytest.raises(KeyboardInterrupt), display:
        display.writing("Novel is ")
        raise KeyboardInterrupt  # the person presses Ctrl-C while the model writes

    assert "Novel is" in screen.getvalue()
    assert display.live is None and display.spinner is None


# ----- the assistant asks to accept or reject a proposal ----------------------------------------
#
# The assistant has two tools that decide, accept_proposal and
# reject_proposal. In a chat each is run only after the user's yes.


def the_proposal(workspace: Workspace) -> Proposal:
    """Return the one proposal of the workspace."""

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    return proposal


def asks_to(tool: str, workspace: Workspace, **more: object) -> Callable[[], Reply]:
    """A reply of the scripted model that calls ``tool`` for the one proposal there is.

    The proposal is made in the step before, so its id is known only when
    the reply is asked for.
    """

    return lambda: calls((tool, {"proposal": the_proposal(workspace).id, **more}))


def test_the_assistant_asks_to_accept_and_the_user_says_yes(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), asks_to("accept_proposal", workspace), says("It is accepted.")]
    )
    person = Person(answers=["yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    # The user was shown the proposal, and asked once.
    as_it_was = proposal.model_copy(update={"status": "proposed"})
    assert proposal_as_text(workspace, as_it_was) in person.shown
    assert person.questions == [
        f"The assistant asks to accept {proposal.id}. [y]es / [n]o, or type what you want instead: "
    ]
    # It is accepted, and the record says who decided, who asked, and in which mode.
    assert proposal.status == "accepted"
    assert proposal.decided_by == "ann"
    assert proposal.asked_by == chat.record.caller
    assert proposal.mode == "manual"
    assert NS + "Essay" in workspace.load_snapshot("library").ontology.classes
    # The assistant was told, as the answer to its call.
    told = model.sent[2].answers[0].text
    assert told == (
        f"Accepted {proposal.id}. Ontology 'library' has changed: "
        "take the blocks you need again before you rely on them."
    )


def test_the_user_says_no_to_the_assistant(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), asks_to("accept_proposal", workspace), says("Then it stays open.")]
    )
    person = Person(answers=["n"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    assert proposal.status == "proposed"
    assert model.sent[2].answers[0].text == (
        f"The user said no: {proposal.id} was not accepted, and is still open."
    )
    # The proposal was asked about during the turn: it is not put to the
    # user a second time when the turn is over.
    assert len(person.questions) == 1


def test_what_the_user_types_instead_of_yes_goes_to_the_assistant(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), asks_to("accept_proposal", workspace), says("I will rename it.")]
    )
    person = Person(answers=["call it Article first"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    assert proposal.status == "proposed"
    assert model.sent[2].answers[0].text == (
        'The user did not say yes, and wrote: "call it Article first". '
        f"{proposal.id} was not accepted, and is still open."
    )


def test_enter_alone_at_the_assistants_question_decides_nothing(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), asks_to("accept_proposal", workspace), says("Ok.")])
    chat = start_chat(workspace, model, Person(answers=[""]))

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    assert proposal.status == "proposed"
    assert model.sent[2].answers[0].text == (
        f"The user did not decide: {proposal.id} is still open."
    )


def test_the_assistant_asks_to_reject_with_its_reason(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY),
            asks_to("reject_proposal", workspace, reason="it was a mistake of mine"),
            says("It is rejected."),
        ]
    )
    person = Person(answers=["y"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay. No, take that back.")

    proposal = the_proposal(workspace)
    # Below the proposal, the assistant's reason.
    assert any(shown.endswith("\nIts reason: it was a mistake of mine") for shown in person.shown)
    assert person.questions == [
        f"The assistant asks to reject {proposal.id}. [y]es / [n]o, or type what you want instead: "
    ]
    assert proposal.status == "rejected"
    assert proposal.reason == "it was a mistake of mine"
    assert proposal.decided_by == "ann"
    assert proposal.asked_by == chat.record.caller
    assert model.sent[2].answers[0].text == f"Rejected {proposal.id}. Nothing has changed."


def test_a_decision_the_assistant_asked_for_says_so_when_shown(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), asks_to("accept_proposal", workspace), says("Done.")]
    )
    chat = start_chat(workspace, model, Person(answers=["yes"]))
    chat.handle("Add a class Essay, and carry it out.")
    proposal = the_proposal(workspace)
    assert proposal.decided_at is not None

    shown = run_tool_for_a_person(workspace, "show_proposal", proposal=proposal.id)

    decided = proposal.decided_at.strftime("%Y-%m-%d %H:%M")
    assert f"\nAccepted by ann, {decided}, asked for by the assistant\n" in shown


def test_a_proposal_the_user_accepts_themselves_names_nobody_who_asked(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed.")])
    chat = start_chat(workspace, model, Person(answers=["yes"]))

    chat.handle("Add a class Essay.")

    proposal = the_proposal(workspace)
    assert proposal.status == "accepted"
    assert proposal.asked_by == ""
    assert proposal.mode == ""


def run_tool_for_a_person(workspace: Workspace, name: str, **arguments: object) -> str:
    """Run a tool as a terminal command does, and return its text."""

    context = ToolContext(workspace=Workspace.load(workspace.root))
    result = default_registry().run_for_a_person(context, name, arguments)
    assert result.ok, result.text
    return result.text


# ----- the assistant asks to verify a block, or to take it out of the memory again -------------


def a_note_about_books(workspace: Workspace) -> Block:
    """Write a block that says "Books are bound." and return it."""

    return write_block(BlockStore(workspace.blocks_dir), text="Books are bound.")


def test_the_assistant_asks_to_verify_a_block_and_the_user_says_yes(workspace: Workspace) -> None:
    note = a_note_about_books(workspace)
    as_named = f"{note.id}@{note.latest.version}"
    model = ScriptedProvider([calls(("verify_block", {"block": note.id})), says("It is kept.")])
    person = Person(answers=["yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("Keep the note about books.")

    # The user was shown the block whole, and asked once.
    assert block_as_text(note, note.latest) in person.shown
    assert person.questions == [
        f"The assistant asks to verify {as_named}, which keeps it in long-term memory. "
        "[y]es / [n]o, or type what you want instead: "
    ]
    # It is verified, and the record says who verified, who asked, and in which mode.
    version = BlockStore(workspace.blocks_dir).get(note.id).latest
    assert version.verified
    assert version.verified_by == "ann"
    assert version.asked_by == chat.record.caller
    assert version.mode == "manual"
    assert model.sent[1].answers[0].text == (
        f"Verified {as_named}: it is kept in long-term memory."
    )


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: {block} was not verified, and is still working material."),
        ("", "The user did not decide: {block} is still working material."),
        (
            "let me read it tomorrow",
            'The user did not say yes, and wrote: "let me read it tomorrow". '
            "{block} was not verified, and is still working material.",
        ),
    ],
)
def test_without_a_yes_the_block_stays_working_material(
    workspace: Workspace, answer: str, told: str
) -> None:
    note = a_note_about_books(workspace)
    model = ScriptedProvider([calls(("verify_block", {"block": note.id})), says("Ok.")])
    chat = start_chat(workspace, model, Person(answers=[answer]))

    chat.handle("Keep the note about books.")

    assert not BlockStore(workspace.blocks_dir).get(note.id).latest.verified
    as_named = f"{note.id}@{note.latest.version}"
    assert model.sent[1].answers[0].text == told.format(block=as_named)


def test_an_ontology_the_assistant_added_is_known_to_its_other_tools_at_once(
    workspace: Workspace,
) -> None:
    (workspace.root / "papers.ttl").write_text(
        "@prefix : <http://example.org/papers#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Paper a owl:Class .\n",
        encoding="utf-8",
    )
    # In one turn: the assistant asks to add the file, and then looks at
    # the new ontology with another tool.
    model = ScriptedProvider(
        [
            calls(("add_ontology", {"file": "papers.ttl"})),
            calls(("search_entities", {"ontology": "papers", "text": "paper"})),
            says("It has one class, Paper."),
        ]
    )
    person = Person(answers=["yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add papers.ttl and tell me what is in it.")

    assert person.questions == [
        f"The assistant asks to add the file {workspace.root / 'papers.ttl'} to the project, "
        "as the ontology 'papers'. [y]es / [n]o, or type what you want instead: "
    ]
    # The chat read the project again after the add, so the second tool
    # found the ontology that had just been added.
    (found,) = model.sent[2].answers
    assert found.ok, found.text
    assert "Paper" in found.text
    assert "papers" in chat.workspace.config.ontologies


def test_the_assistant_asks_to_start_the_endpoint_and_the_user_says_no(tmp_path: Path) -> None:
    # A project with an endpoint, which is stopped. (No server is started in
    # this test: the user says no.)
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n'
        '[endpoints.main]\nkind = "managed"\nport = 9003\n',
    )
    model = ScriptedProvider([calls(("start_endpoint", {})), says("Then I will not ask it.")])
    person = Person(answers=["no"])
    chat = start_chat(Workspace.load(tmp_path), model, person)

    chat.handle("What does the memory hold?")

    # The question stands alone: an empty line, and nothing to read above it.
    assert person.questions == [
        "The assistant asks to start the endpoint 'main', a SPARQL server on this machine. "
        "[y]es / [n]o, or type what you want instead: "
    ]
    assert person.shown[0] == ""
    assert "start_endpoint" in person.shown[1]  # the line about the call, after the answer
    # The assistant is told, and goes on.
    (answer,) = model.sent[1].answers
    assert (answer.ok, answer.text) == (
        False,
        "The user said no: the endpoint 'main' was not started.",
    )
    assert person.shown[-1] == "Then I will not ask it."


def test_the_assistant_asks_to_take_a_block_out_of_the_memory(workspace: Workspace) -> None:
    note = a_note_about_books(workspace)
    verify_block(BlockStore(workspace.blocks_dir), note.id, by="ann")
    as_named = f"{note.id}@{note.latest.version}"
    model = ScriptedProvider(
        [
            calls(("unverify_block", {"block": note.id})),
            calls(("unverify_block", {"block": note.id})),
            says("It is working material again."),
        ]
    )
    person = Person(answers=["n", "y"])
    chat = start_chat(workspace, model, person)

    chat.handle("That note about books is wrong; take it out of the memory.")

    # Asked twice: a no, then a yes. Each answer holds for its own call.
    assert (
        person.questions
        == [
            f"The assistant asks to take {as_named} out of long-term memory. "
            "[y]es / [n]o, or type what you want instead: "
        ]
        * 2
    )
    assert model.sent[1].answers[0].text == (
        f"The user said no: {as_named} was not taken out, and is still verified."
    )
    assert model.sent[2].answers[0].text == (
        f"No longer verified: {as_named} is working material again."
    )
    version = BlockStore(workspace.blocks_dir).get(note.id).latest
    assert not version.verified
    # Nothing is kept of a verification that was taken back.
    assert (version.verified_by, version.asked_by, version.mode) == ("", "", "")


class RevisesWhileAsked(Person):
    """A person who answers yes, while another program gives the block a new version.

    The question of a tool is open for as long as the person thinks. This
    stands in for a second chat, or a command in another terminal, that
    changes the same block in that time.
    """

    def __init__(self, workspace: Workspace, block_id: str) -> None:
        super().__init__(answers=["yes"])
        self._store = BlockStore(workspace.blocks_dir)
        self._block_id = block_id

    def ask(self, question: str) -> str:
        revise_block(self._store, self._block_id, text="Books are bound, and some are sewn.")
        return super().ask(question)


def test_a_yes_verifies_the_version_that_was_shown_and_no_newer_one(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent.tools.registry")
    note = a_note_about_books(workspace)
    shown = note.latest.version
    # The assistant names the block alone, which means its latest version.
    model = ScriptedProvider([calls(("verify_block", {"block": note.id})), says("It is kept.")])
    person = RevisesWhileAsked(workspace, note.id)
    chat = start_chat(workspace, model, person)

    chat.handle("Keep the note about books.")

    # The person read "Books are bound." and said yes to that.
    assert block_as_text(note, note.latest) in person.shown
    earlier, newer = BlockStore(workspace.blocks_dir).get(note.id).versions
    assert (earlier.version, earlier.verified_by) == (shown, "ann")
    # The version that came while they were asked was never shown to them.
    assert newer.version != shown
    assert not newer.verified
    assert model.sent[1].answers[0].text == (
        f"Verified {note.id}@{shown}: it is kept in long-term memory."
    )
    # The debug log says which version the yes held for.
    assert (f"the user's yes to verify_block holds for what was shown: {note.id}@{shown}") in [
        record.getMessage() for record in caplog.records
    ]


def test_a_yes_takes_the_mark_off_the_version_that_was_shown(workspace: Workspace) -> None:
    note = a_note_about_books(workspace)
    shown = note.latest.version
    verify_block(BlockStore(workspace.blocks_dir), note.id, by="ann")
    model = ScriptedProvider([calls(("unverify_block", {"block": note.id})), says("Done.")])
    chat = start_chat(workspace, model, RevisesWhileAsked(workspace, note.id))

    chat.handle("Take the note about books out of the memory.")

    earlier, newer = BlockStore(workspace.blocks_dir).get(note.id).versions
    assert earlier.version == shown
    assert not earlier.verified  # the one that was shown
    assert not newer.verified  # and the newer one was never verified
    assert model.sent[1].answers[0].text == (
        f"No longer verified: {note.id}@{shown} is working material again."
    )


def test_a_verification_the_assistant_asked_for_says_so_when_shown(workspace: Workspace) -> None:
    note = a_note_about_books(workspace)
    model = ScriptedProvider([calls(("verify_block", {"block": note.id})), says("Kept.")])
    chat = start_chat(workspace, model, Person(answers=["y"]))
    chat.handle("Keep the note about books.")

    shown = run_tool_for_a_person(workspace, "show_block", block=note.id)

    version = BlockStore(workspace.blocks_dir).get(note.id).latest
    assert version.verified_at is not None
    day = version.verified_at.strftime("%Y-%m-%d")
    assert (
        f"\n  verified: by ann on {day}, asked for by the assistant; kept in long-term memory\n"
    ) in shown


def test_asking_to_verify_what_is_verified_already_puts_no_question(workspace: Workspace) -> None:
    note = a_note_about_books(workspace)
    verify_block(BlockStore(workspace.blocks_dir), note.id, by="ann")
    model = ScriptedProvider([calls(("verify_block", {"block": note.id})), says("It is kept.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Keep the note about books.")

    # The assistant is told that there is nothing to decide; the user is not asked.
    assert person.questions == []
    as_named = f"{note.id}@{note.latest.version}"
    assert model.sent[1].answers[0].text == f"block {as_named} is already verified (by ann)"


# ----- auto memory: may the assistant ask to verify a block by itself? ----------------------------
#
# A switch of the user's. Off, the assistant asks to verify a block only when
# the user has said so. On, it may ask whenever it finds a block worth it.
# Either way the user is asked, and nothing is verified without a yes.

AUTO_MEMORY_IS_OFF = (
    "Auto memory is off: ask to verify a block only when the user has said that they want "
    "it verified. Otherwise you may say that a block seems worth verifying, and leave it at that."
)
AUTO_MEMORY_IS_ON = (
    "Auto memory is on: when you have written or found a block that is worth verifying, ask "
    "the user to verify it with verify_block, in the same turn. Do not tell them to type "
    "/verify: the tool asks them, and they may say no."
)


def test_auto_memory_is_off_unless_it_is_set_and_the_assistant_is_told(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([says("Hello.")])
    chat = start_chat(workspace, model, Person())

    chat.handle("Hello.")

    assert not chat.auto_memory
    # It stands in front of the first message, after the briefing on the project.
    assert AUTO_MEMORY_IS_OFF in model.sent[0].text
    assert model.sent[0].text.endswith("Hello.")


def test_auto_memory_can_be_set_in_the_settings(workspace: Workspace) -> None:
    write_manifest(
        workspace.root,
        workspace.manifest.read_text(encoding="utf-8") + "\n[agents]\nauto_memory = true\n",
    )
    model = ScriptedProvider([says("Hello.")])
    chat = start_chat(Workspace.load(workspace.root), model, Person())

    chat.handle("Hello.")

    assert chat.auto_memory
    assert AUTO_MEMORY_IS_ON in model.sent[0].text


def test_the_user_switches_auto_memory_in_a_chat_and_the_assistant_is_told(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([says("Hello."), says("Understood."), says("Understood.")])
    person = Person()
    chat = start_chat(workspace, model, person)
    chat.handle("Hello.")

    chat.handle("/auto-memory")
    chat.handle("/auto-memory on")
    chat.handle("Go on.")
    chat.handle("/auto-memory off")
    chat.handle("Go on.")

    assert person.shown[1:] == [
        # /auto-memory alone says how it stands.
        "Auto memory is off: the assistant asks to verify a block only when you have said so. "
        "/auto-memory on lets it ask whenever it finds a block worth it.",
        "Auto memory is now on: the assistant may ask to verify a block whenever it finds one "
        "worth it. You are asked each time. /save keeps it for next time.",
        "Understood.",
        "Auto memory is now off: the assistant asks to verify a block only when you have said "
        "so. /save keeps it for next time.",
        "Understood.",
    ]
    # The assistant was told with the next message, each time, as a note from the program.
    assert model.sent[1].text == (
        f"[Note from the program: The user switched auto memory on. {AUTO_MEMORY_IS_ON}]\n\nGo on."
    )
    assert model.sent[2].text == (
        f"[Note from the program: The user switched auto memory off. {AUTO_MEMORY_IS_OFF}]"
        "\n\nGo on."
    )
    assert not chat.auto_memory


def test_auto_memory_takes_on_or_off_and_nothing_else(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/auto-memory maybe")
    chat.handle("/auto-memory off")

    assert person.shown == [
        "Type /auto-memory on, or /auto-memory off.",
        # It was off already: said so, and the assistant is told nothing.
        "Auto memory is off already.",
    ]
    assert not chat.auto_memory


def test_save_keeps_auto_memory_for_next_time(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/auto-memory on")
    chat.handle("/save project")

    assert Workspace.load(workspace.root).settings.agents.auto_memory is True
    assert "auto memory on" in person.shown[-1]
    # A new chat in the project begins with it switched on.
    assert start_chat(Workspace.load(workspace.root), ScriptedProvider([]), Person()).auto_memory


def test_the_settings_of_a_chat_say_how_auto_memory_stands(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/config")
    chat.handle("/help")

    assert "  auto memory: off (the assistant asks to verify a block only when you say so)" in (
        person.shown
    )
    assert "/auto-memory on" in person.shown[-1]


# What the assistant reads at the end of a note it has just written.
STAYS_WORKING_MATERIAL = (
    "This is working material. It is kept in long-term memory only if a person verifies it."
)
ASK_NOW = "Auto memory is on: if this is worth verifying, ask the user now with verify_block."


def test_with_auto_memory_on_a_note_just_written_reminds_the_assistant_to_ask(
    workspace: Workspace,
) -> None:
    write_a_note = calls(("write_block", {"text": "Books are bound."}))
    model = ScriptedProvider([write_a_note, says("Noted."), write_a_note, says("Noted.")])
    chat = start_chat(workspace, model, Person())

    chat.handle("Note that books are bound.")
    chat.handle("/auto-memory on")
    chat.handle("Note it once more.")

    # Off: the note is working material, and that is all the assistant reads.
    off = model.sent[1].answers[0].text
    assert off.endswith(f"\n\n{STAYS_WORKING_MATERIAL}")
    assert "Auto memory" not in off
    # On: the reminder stands where the assistant decides what to do next.
    on = model.sent[3].answers[0].text
    assert on.endswith(f"\n\n{ASK_NOW}")
    assert STAYS_WORKING_MATERIAL not in on


def test_the_reminder_follows_a_revised_note_as_well(workspace: Workspace) -> None:
    note = a_note_about_books(workspace)
    model = ScriptedProvider(
        [calls(("revise_block", {"block": note.id, "text": "Books are bound works."})), says("Ok.")]
    )
    chat = start_chat(workspace, model, Person())

    chat.handle("/auto-memory on")
    chat.handle("Make the note about books more exact.")

    assert model.sent[1].answers[0].text.endswith(f"\n\n{ASK_NOW}")


# ----- what the model is still owed -----------------------------------------------------------
#
# A conversation can only go on if the model receives everything it is
# owed: the answer to every tool call it made, and whatever stands in front
# of the person's next message (the briefing, notes about decisions). The
# tests below look at the moments at which that could come apart, each by
# the exact messages of the next request.


def a_chat_in_which_ctrl_c_is_pressed_at_the_first_tool_line(
    workspace: Workspace, model: ScriptedProvider, person: Person
) -> ChatSession:
    """A chat whose person presses Ctrl-C while the first line about a tool is printed."""

    pressed: list[str] = []

    def quiet(line: str) -> None:
        if not pressed:
            pressed.append(line)
            raise KeyboardInterrupt
        person.show(line)

    return ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask, quiet=quiet),
        person="ann",
        make_provider=lambda _config: model,
    )


def typed(chat: ChatSession, line: str) -> None:
    """Hand the chat a line as the terminal does: a Ctrl-C that gets out of the turn is caught.

    (``cli_chat.py`` catches it around every line, and the chat goes on.
    Uncaught here, it would end the whole run of the tests.)
    """

    try:
        chat.handle(line)
    except KeyboardInterrupt:
        pass


def test_ctrl_c_while_a_tool_line_is_printed_leaves_no_call_unanswered(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(("list_ontologies", {})), says("One ontology.")])
    person = Person()
    chat = a_chat_in_which_ctrl_c_is_pressed_at_the_first_tool_line(workspace, model, person)

    typed(chat, "Which ontologies are there?")
    typed(chat, "Go on.")

    # The tool had run. Its answer reaches the model with the next message:
    # a call without an answer is refused by a real server ever after.
    (answer,) = model.sent[1].answers
    assert (answer.call_id, answer.ok) == ("call-1", True)
    # The briefing is not sent a second time.
    assert model.sent[1].text == "Go on."
    # The record kept what the person typed.
    assert RunStore(workspace.runs_dir).get(chat.record.id).steps[0].person == (
        "Which ontologies are there?"
    )


def test_a_tool_that_wrote_something_is_in_the_record_even_if_ctrl_c_follows(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(("write_block", {"text": "Books are bound."}))])
    chat = a_chat_in_which_ctrl_c_is_pressed_at_the_first_tool_line(workspace, model, Person())

    typed(chat, "Note that books are bound.")

    # The block is there, and the record in the file knows of the call that wrote it.
    assert len(BlockStore(workspace.blocks_dir).all()) == 1
    (call,) = RunStore(workspace.runs_dir).get(chat.record.id).steps[0].calls
    assert (call.name, call.ok) == ("write_block", True)


def test_the_record_in_the_file_knows_of_a_call_before_its_line_is_shown(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(("write_block", {"text": "Books are bound."})), says("Noted.")])
    person = Person()
    in_the_file: list[object] = []
    chat: ChatSession

    def quiet(line: str) -> None:
        # The line about the tool is about to be printed: what does the
        # record in the file hold at this moment?
        if "write_block" in line:
            (step,) = RunStore(workspace.runs_dir).get(chat.record.id).steps
            in_the_file.append(step.person)
            in_the_file.extend((call.name, call.ok) for call in step.calls)
        person.show(line)

    chat = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask, quiet=quiet),
        person="ann",
        make_provider=lambda _config: model,
    )

    chat.handle("Note that books are bound.")

    # The call that wrote the block, and what the person typed, were there
    # already: nothing that happens to the chat after this can lose them.
    assert in_the_file == ["Note that books are bound.", ("write_block", True)]


def test_ctrl_c_while_the_answer_is_shown_ends_the_turn_as_stopped(workspace: Workspace) -> None:
    model = ScriptedProvider([says("A long answer."), says("Here I am.")])
    person = Person()
    pressed: list[str] = []

    def reply(words: str) -> None:
        if not pressed:
            pressed.append(words)
            raise KeyboardInterrupt
        person.show(words)

    chat = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask, reply=reply),
        person="ann",
        make_provider=lambda _config: model,
    )

    chat.handle("Tell me everything.")
    chat.handle("Are you there?")

    # The chat says that it stopped, and goes on. The answer had arrived,
    # so the briefing is not sent a second time.
    assert "(Stopped. Type your next message.)" in person.shown
    assert model.sent[1].text == "Are you there?"


# A reply with which a model declines to go on.
DECLINED = Reply(text="", calls=(), stop="refused", model="scripted")


def test_a_declined_message_does_not_lose_the_briefing(workspace: Workspace) -> None:
    model = ScriptedProvider([DECLINED, says("Two classes.")])
    chat = start_chat(workspace, model, Person())

    chat.handle("Something the model declines.")
    chat.handle("Which classes are there?")

    # The declined exchange was not kept, so the briefing never reached the
    # model. It goes with the next message; the declined words do not.
    assert "Ontology library" in model.sent[1].text
    assert model.sent[1].text.endswith("Which classes are there?")
    assert "Something the model declines." not in model.sent[1].text


def test_a_declined_message_does_not_lose_a_note_about_a_decision(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("Proposed."), DECLINED, says("Good.")])
    chat = start_chat(workspace, model, Person(answers=["later"]))
    chat.handle("Add a class Essay.")
    proposal = the_proposal(workspace)

    chat.handle(f"/accept {proposal.id}")
    chat.handle("Something the model declines.")
    chat.handle("Go on.")

    # The note about the decision reaches the model with the next message.
    assert f"The person accepted proposal {proposal.id}" in model.sent[3].text
    assert model.sent[3].text.endswith("Go on.")


def what_a_new_model_knows_of_the_last_call(
    model: ScriptedProvider,
) -> tuple[list[str], list[bool]]:
    """Return the calls a model was told it made, and the answers it was given to them.

    The answers may have come with the history or with the first message.
    """

    told_calls = [call.name for exchange in model.history for call in exchange.calls]
    answers = [answer for exchange in model.history for answer in exchange.answers]
    answers += list(model.sent[0].answers)
    return told_calls, [answer.ok for answer in answers]


def test_after_a_switch_the_new_model_is_not_told_to_redo_what_was_done(
    two_models: Workspace,
) -> None:
    # One step is allowed: the turn ends when the proposal is made, with
    # the answer to that call still owed.
    first = ScriptedProvider([calls(ADD_ESSAY)])
    second = ScriptedProvider([says("It is there.")])
    chat = chat_with(
        two_models, Models(claude=first, local=second), Person(), limits=Limits(max_steps=1)
    )
    chat.handle("Add a class Essay.")

    chat.handle("/model local")
    chat.handle("Is the proposal there?")

    # The call was carried out. The new model knows that it was made, has
    # its answer, and is not told to make it again.
    assert "make them again" not in second.sent[0].text
    assert what_a_new_model_knows_of_the_last_call(second) == (["propose_add"], [True])
    assert len(ProposalStore(two_models.proposals_dir).all()) == 1


def test_a_reopened_chat_knows_the_call_whose_answer_was_never_sent(workspace: Workspace) -> None:
    # The same, for a chat that is closed and opened again: one step, the
    # proposal is made, and the chat ends with the answer still owed.
    first = ScriptedProvider([calls(ADD_ESSAY)])
    chat = start_chat(workspace, first, Person(), limits=Limits(max_steps=1))
    chat.handle("Add a class Essay.")
    record = chat.close()
    assert record is not None
    second = ScriptedProvider([says("It waits for you.")])

    reopened = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=lambda _text: None, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: second,
        resume=record,
    )
    reopened.handle("continue")

    assert what_a_new_model_knows_of_the_last_call(second) == (["propose_add"], [True])
