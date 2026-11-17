"""Tests for the chat: a person and the assistant, turn by turn.

The model is scripted (``agents/scripted.py``) and so is the person: what
they type at a question comes from a list, and everything the session
prints is kept. So a whole conversation runs without a terminal and
without a real model.
"""

from pathlib import Path

import pytest
from pydantic import Field
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, Limits, ProviderError, Reply, RunStore
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.blocks import BlockStore
from semantic_agent.cli import app
from semantic_agent.proposals import ProposalStore
from semantic_agent.tools import Arguments, Tool, ToolContext, ToolRegistry, default_registry
from semantic_agent.workspace import MANIFEST_NAME, Workspace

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
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.library]\nsource = "library.ttl"\n', encoding="utf-8"
    )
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
        model,
        registry or default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        limits=limits,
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
    assert chat.pending_text.startswith(
        f"[Note from the program: The person verified block {block.id}"
    )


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


# ----- the command ----------------------------------------------------------------------


def test_the_chat_command(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedProvider([says("Hello, I can help with the library ontology.")])
    monkeypatch.setattr("semantic_agent.cli_chat.provider_for", lambda _config: model)

    result = runner.invoke(
        app, ["chat", "--by", "ann", "--workspace", str(workspace.root)], input="Hi\n/quit\n"
    )

    assert result.exit_code == 0
    assert "Semantic Agent chat · model 'claude' (claude-opus-5-5, at Anthropic)" in result.output
    assert "Hello, I can help with the library ontology." in result.output
    assert "Chat kept as r-" in result.output


def test_the_assistant_is_only_for_chat(workspace: Workspace) -> None:
    result = runner.invoke(
        app, ["agent", "run", "assistant", "Hi.", "--workspace", str(workspace.root)]
    )

    assert result.exit_code == 1
    assert "start it with 'semantic-agent chat'" in result.output
