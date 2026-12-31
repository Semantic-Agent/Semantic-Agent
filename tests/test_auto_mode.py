"""Tests for auto mode: a chat in which the assistant decides some things at its own judgement.

In manual mode the user is asked before the assistant runs a tool that
decides, or reaches outside the project. In auto mode, which only the user
can switch on (``chat --mode auto``, or ``/mode auto`` in the chat), the
assistant runs most of those tools by itself. It gives its judgement with
the call: ``judgement``, "safe" or "ask", and ``judgement_reason``. What it
decides is written down as its own, with the reason.

What the program holds, whatever the assistant judges: a proposal that was
not made in the chat is put to the user; four tools that take a path
outside the project ask in every mode; a call without a judgement is not
run; and nothing of this exists where nobody chose it (the -p mode, a
specialist's run, the MCP server).

No test here asks a real model: the model is a scripted one.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import Field
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.provider import Reply
from semantic_agent.agents.record import run_as_text
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.blocks import BlockStore, block_as_text, write_block
from semantic_agent.cli import app
from semantic_agent.proposals import (
    Proposal,
    ProposalStore,
    history_as_text,
    proposal_as_text,
    propose_add,
    read_change_log,
)
from semantic_agent.tools import (
    Arguments,
    Question,
    Tool,
    ToolContext,
    ToolRegistry,
    default_registry,
)
from semantic_agent.tools.levels import MODES, is_judged, level_of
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

ADD_ESSAY = ("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."})
ADD_STORY = ("propose_add", {"ontology": "library", "turtle": ":Story a owl:Class ."})

# The assistant's judgement, as it gives it with a call in auto mode.
REASON = "The user asked for the class Essay to be added and carried out."
SAFE = {"judgement": "safe", "judgement_reason": REASON}
UNSURE = {"judgement": "ask", "judgement_reason": "The user did not say to carry it out."}

# The tools the assistant runs at its own judgement in auto mode, and the
# four that ask there too, each in the order the assistant has them.
JUDGED = (
    "accept_proposal, reject_proposal, verify_block, unverify_block, start_endpoint, "
    "stop_endpoint, run_agent, edit_file"
)
ASKED = ("export_ontology", "add_ontology", "export_alignment", "read_outside_file")


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


# In a list of answers: at that question the person presses Ctrl-C, and types nothing.
CTRL_C = "(Ctrl-C)"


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
        answer = self.answers.pop(0) if self.answers else ""
        if answer == CTRL_C:
            raise KeyboardInterrupt
        return answer


def start_chat(
    workspace: Workspace, model: ScriptedProvider, person: Person, *, auto: bool = True
) -> ChatSession:
    """Start a chat with the scripted model, and switch it to auto mode as its user would."""

    chat = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
    )
    if auto:
        chat.handle("/mode auto")
    return chat


def the_proposal(workspace: Workspace) -> Proposal:
    """Return the one proposal of the workspace."""

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    return proposal


def then(tool: str, workspace: Workspace, **more: object) -> Callable[[], Reply]:
    """A reply of the scripted model that calls ``tool`` for the one proposal there is.

    The proposal is made in the step before, so its id is known only when
    the reply is asked for.
    """

    return lambda: calls((tool, {"proposal": the_proposal(workspace).id, **more}))


def schema_of(model: ScriptedProvider, tool: str) -> dict[str, object]:
    """Return the schema of a tool's arguments, as the model was shown it last."""

    (spec,) = [spec for spec in model.tools if spec.name == tool]
    return spec.schema


def description_of(model: ScriptedProvider, tool: str) -> str:
    """Return the description of a tool, as the model was shown it last."""

    (spec,) = [spec for spec in model.tools if spec.name == tool]
    return spec.description


# ----- choosing the mode ----------------------------------------------------------


def test_a_chat_is_in_manual_mode_until_its_user_says_otherwise(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person, auto=False)

    chat.handle("/mode")

    assert chat.mode == "manual"
    assert person.shown[-1] == (
        "The chat is in manual mode: you are asked before the assistant accepts or rejects a "
        "proposal, verifies a block, changes a file, or does anything else that decides or "
        "reaches outside the project. /mode auto lets it do most of that at its own judgement."
    )
    assert chat.record.mode_changes == []


def test_the_user_switches_auto_mode_on_and_is_told_what_it_means(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person, auto=False)

    chat.handle("/mode auto")

    assert chat.mode == "auto"
    assert person.shown[-1] == (
        "The chat is now in auto mode. The assistant runs these at its own judgement, "
        f"without asking you: {JUDGED}. Each is shown with its reason as it happens, and "
        "recorded as done by the assistant in auto mode. You are still asked about a proposal "
        "that was not made in this chat, about anything you were asked before in it and did "
        "not say yes to, and before each of: export_ontology, add_ontology, export_alignment, "
        "read_outside_file. /mode manual ends it. Auto mode is not kept: the next chat starts "
        "in manual mode."
    )
    # The record of the chat says who chose it.
    (change,) = chat.record.mode_changes
    assert (change.mode, change.by) == ("auto", "ann")


def test_the_assistant_is_told_how_to_judge_with_the_next_message(workspace: Workspace) -> None:
    model = ScriptedProvider([says("Understood.")])
    chat = start_chat(workspace, model, Person())

    chat.handle("Hello.")

    told = model.sent[0].text
    assert "[Note from the program: The user switched auto mode on. Auto mode is on: " in told
    assert f"without asking them: {JUDGED}. Each takes two more arguments now" in told
    # The five measures of a judgement.
    assert (
        'Say "safe" only if all of this holds: the user asked for the action in this '
        "conversation, or it follows plainly from what they asked; it stays inside the "
        "project; it can be undone; it is no larger than what they asked for; and, before a "
        "change to an ontology, the project's check finds nothing wrong."
    ) in told
    assert "A proposal that was not made in this conversation is put to the user" in told
    assert (
        "Whatever the user was asked about in this conversation and did not say yes to is put "
        "to them again, whatever you say."
    ) in told
    assert "The user is still asked every time before: " + ", ".join(ASKED) + "." in told


def test_a_judged_tool_is_shown_to_the_model_with_the_two_arguments_of_a_judgement(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([])
    chat = start_chat(workspace, model, Person(), auto=False)
    assert "judgement" not in schema_of(model, "accept_proposal")["properties"]  # type: ignore[operator]

    chat.handle("/mode auto")

    accept = schema_of(model, "accept_proposal")
    assert accept["required"] == ["proposal", "judgement", "judgement_reason"]
    assert accept["properties"]["judgement"]["enum"] == ["safe", "ask"]  # type: ignore[index]
    # A tool that is free, and one that asks in auto mode too, take none.
    assert "judgement" not in schema_of(model, "search_entities")["properties"]  # type: ignore[operator]
    assert "judgement" not in schema_of(model, "export_ontology")["properties"]  # type: ignore[operator]

    # Its description says "Ask the user ...": in auto mode it ends with what holds there.
    in_auto_mode = (
        " The chat is in auto mode: this tool is run at your own judgement, without a "
        'question, unless your judgement is "ask".'
    )
    assert description_of(model, "accept_proposal").endswith(in_auto_mode)
    assert "auto mode" not in description_of(model, "export_ontology")

    chat.handle("/mode manual")

    assert "judgement" not in schema_of(model, "accept_proposal")["properties"]  # type: ignore[operator]
    assert "auto mode" not in description_of(model, "accept_proposal")
    assert [change.mode for change in chat.record.mode_changes] == ["auto", "manual"]


def test_mode_takes_only_its_two_words_and_says_when_nothing_changes(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/mode fast")
    chat.handle("/mode auto")

    assert person.shown[-2:] == [
        "Type /mode auto, or /mode manual.",
        "The chat is in auto mode already.",
    ]


def test_a_fresh_conversation_is_in_manual_mode_again(workspace: Workspace) -> None:
    person = Person()
    chat = start_chat(workspace, ScriptedProvider([]), person)

    chat.handle("/clear")

    assert chat.mode == "manual"
    assert person.shown[-1] == (
        "Started a fresh conversation. It is in manual mode, as every conversation is at its "
        "start; /mode auto switches."
    )


def test_a_reopened_chat_is_in_manual_mode(workspace: Workspace) -> None:
    model = ScriptedProvider([says("Hello.")])
    chat = start_chat(workspace, model, Person())
    chat.handle("Hello.")
    record = chat.close()
    assert record is not None

    again = ScriptedProvider([says("Hello again.")])
    reopened = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=lambda _text: None, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: again,
        resume=record,
    )

    assert reopened.mode == "manual"
    # The record says that auto mode ended with the reopening...
    assert [change.mode for change in reopened.record.mode_changes] == ["auto", "manual"]
    # ...and the model, which reads in the earlier conversation that auto
    # mode is on, is told that it no longer is.
    reopened.handle("Are you there?")
    assert (
        "Auto mode is off: the chat is in manual mode again. The user is asked before each "
        "of those tools is run, and they take no judgement any more."
    ) in again.sent[0].text


def test_a_chat_reopened_with_the_option_is_in_auto_mode_and_says_who_chose_it(
    workspace: Workspace,
) -> None:
    chat = start_chat(workspace, ScriptedProvider([says("Hello.")]), Person())
    chat.handle("Hello.")
    record = chat.close()
    assert record is not None

    reopened = ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=lambda _text: None, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([]),
        resume=record,
        mode="auto",  # as 'chat --mode auto --continue' gives it
    )

    assert reopened.mode == "auto"
    assert [change.mode for change in reopened.record.mode_changes] == ["auto", "auto"]


def test_the_assistant_has_no_way_to_change_the_mode(workspace: Workspace) -> None:
    # A line that starts with "/" is the person's. Words of the model are words.
    model = ScriptedProvider([says("/mode auto")])
    chat = start_chat(workspace, model, Person(), auto=False)

    chat.handle("Hello.")

    assert chat.mode == "manual"
    # And no tool takes a mode.
    for tool in default_registry().all():
        assert "mode" not in tool.parameters.model_fields, tool.name


def test_the_command_starts_a_chat_in_auto_mode_and_refuses_another_word(tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    here = ["--project", str(tmp_path)]

    started = runner.invoke(app, ["chat", "--plain", "--mode", "auto", *here], input="/quit\n")
    refused = runner.invoke(app, ["chat", "--plain", "--mode", "fast", *here], input="/quit\n")

    assert started.exit_code == 0
    assert "The chat is in auto mode. The assistant runs these at its own judgement" in (
        started.output.replace("\n", " ")
    )
    assert refused.exit_code == 1
    assert "--mode is manual or auto, not 'fast'" in refused.stderr


# ----- a judgement "safe" -------------------------------------------------------------


def test_the_assistant_accepts_a_proposal_of_the_chat_at_its_own_judgement(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **SAFE), says("It is accepted.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    # Nobody was asked, and the person saw the action with its reason.
    assert person.questions == []
    assert (
        f"  auto mode: accept_proposal {proposal.id} is run at the assistant's own judgement. "
        f"Its reason: {REASON}"
    ) in person.shown
    # It is accepted, and the record says that the assistant decided, and why.
    assert proposal.status == "accepted"
    assert proposal.decided_by == chat.record.caller
    assert (proposal.asked_by, proposal.mode) == (chat.record.caller, "auto")
    assert proposal.judgement == REASON
    assert NS + "Essay" in workspace.load_snapshot("library").ontology.classes
    # The change log says the same.
    (decision,) = read_change_log(workspace.change_log)
    assert (decision.by, decision.mode, decision.judgement) == (
        chat.record.caller,
        "auto",
        REASON,
    )
    # The assistant was told, as the answer to its call.
    assert model.sent[2].answers[0].text.startswith(f"Accepted {proposal.id}.")


def test_the_records_show_a_decision_of_the_assistant_as_such(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **SAFE), says("It is accepted.")]
    )
    chat = start_chat(workspace, model, Person())

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    # 'history': the assistant in place of a name, and its reason.
    (line,) = history_as_text(read_change_log(workspace.change_log)).splitlines()
    assert f"{proposal.id}  accepted  library  by the assistant in auto mode  " in line
    assert line.endswith(f"(judged: {REASON})")
    # 'proposal show': the same, with the chat it was.
    shown = default_registry().run_for_a_person(
        ToolContext(workspace=workspace), "show_proposal", {"proposal": proposal.id}
    )
    assert f"Accepted by the assistant in auto mode ({chat.record.caller}), " in shown.text
    assert f"  judgement: {REASON}" in shown.text
    # 'run show': who chose auto mode in that chat.
    assert "  mode:    auto, chosen by ann at " in run_as_text(chat.record)


def test_a_block_is_verified_at_the_assistants_judgement(workspace: Workspace) -> None:
    note = write_block(BlockStore(workspace.blocks_dir), text="Books are bound.")
    worth_it = {"judgement": "safe", "judgement_reason": "The user asked to keep this note."}
    model = ScriptedProvider(
        [calls(("verify_block", {"block": note.id, **worth_it})), says("It is kept.")]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Keep the note about books.")

    assert person.questions == []
    block = BlockStore(workspace.blocks_dir).get(note.id)
    version = block.latest
    assert version.verified_by == chat.record.caller
    assert (version.mode, version.judgement) == ("auto", "The user asked to keep this note.")
    as_shown = block_as_text(block, version)
    assert f"  verified: by the assistant in auto mode ({chat.record.caller}) on " in as_shown
    assert "  judged:   The user asked to keep this note." in as_shown


def test_a_file_is_changed_at_the_assistants_judgement(workspace: Workspace) -> None:
    notes = workspace.root / "notes.md"
    notes.write_text("The meeting is on Monday.\n", encoding="utf-8")
    change = {"file": "notes.md", "edits": [{"old": "Monday", "new": "Friday"}]}
    as_asked = {"judgement": "safe", "judgement_reason": "The user asked for Friday."}
    model = ScriptedProvider([calls(("edit_file", {**change, **as_asked})), says("Changed.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("The meeting is on Friday now: put that right in notes.md.")

    assert person.questions == []
    assert notes.read_text(encoding="utf-8") == "The meeting is on Friday.\n"
    assert (
        "  auto mode: edit_file notes.md is run at the assistant's own judgement. Its reason: "
        "The user asked for Friday."
    ) in person.shown


# ----- when the user is asked all the same ----------------------------------------------


def test_a_judgement_to_ask_puts_the_question_to_the_user(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **UNSURE), says("It is accepted.")]
    )
    person = Person(answers=["yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")

    proposal = the_proposal(workspace)
    assert person.questions == [
        f"The assistant asks to accept {proposal.id}. [y]es / [n]o, or type what you want instead: "
    ]
    # Under the proposal the person read why they are asked.
    (shown,) = [text for text in person.shown if "the assistant asks you about this one" in text]
    assert shown.endswith(
        "The chat is in auto mode, and the assistant asks you about this one.\n"
        "Its reason: The user did not say to carry it out."
    )
    # The person decided: their name, and no judgement.
    assert (proposal.status, proposal.decided_by) == ("accepted", "ann")
    assert (proposal.asked_by, proposal.mode, proposal.judgement) == (
        chat.record.caller,
        "auto",
        "",
    )


def test_a_proposal_from_elsewhere_is_put_to_the_user_whatever_the_judgement(
    workspace: Workspace,
) -> None:
    # Made at the terminal, not in this chat.
    elsewhere = propose_add(workspace, "library", ":Essay a owl:Class .")
    model = ScriptedProvider(
        [calls(("accept_proposal", {"proposal": elsewhere.id, **SAFE})), says("Then not.")]
    )
    person = Person(answers=["no"])
    chat = start_chat(workspace, model, person)

    chat.handle("Accept the proposal that is waiting.")

    assert person.questions == [
        f"The assistant asks to accept {elsewhere.id}. "
        "[y]es / [n]o, or type what you want instead: "
    ]
    (shown,) = [text for text in person.shown if "You are asked all the same" in text]
    assert shown.endswith(
        f"The chat is in auto mode. You are asked all the same: {elsewhere.id} was not made in "
        f"this chat.\nThe assistant's judgement: safe. {REASON}"
    )
    assert the_proposal(workspace).status == "proposed"
    assert model.sent[1].answers[0].text == (
        f"The user said no: {elsewhere.id} was not accepted, and is still open."
    )


def test_what_the_user_said_no_to_is_put_to_them_again_whatever_the_judgement(
    workspace: Workspace,
) -> None:
    # The assistant asks, the person says no; then it judges the same call safe.
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY),
            then("accept_proposal", workspace, **UNSURE),
            then("accept_proposal", workspace, **SAFE),
            says("Then it stays open."),
        ]
    )
    person = Person(answers=["no", "no"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")

    proposal = the_proposal(workspace)
    assert len(person.questions) == 2
    (shown,) = [text for text in person.shown if "You are asked all the same" in text]
    assert shown.endswith(
        f"The chat is in auto mode. You are asked all the same: you were asked about "
        f"{proposal.id} before in this chat, and did not say yes.\n"
        f"The assistant's judgement: safe. {REASON}"
    )
    assert proposal.status == "proposed"
    # The record of the chat keeps it, so that it holds when the chat is reopened.
    assert chat.record.not_agreed_to == [proposal.id]


def test_a_proposal_left_for_later_in_manual_mode_is_not_accepted_by_judgement_afterwards(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY),
            says("It is proposed."),
            then("accept_proposal", workspace, **SAFE),
            says("Then it stays open."),
        ]
    )
    # Asked when the turn is over: later. Then, in auto mode, asked again: no.
    person = Person(answers=["later", "no"])
    chat = start_chat(workspace, model, person, auto=False)

    chat.handle("Add a class Essay.")
    chat.handle("/mode auto")
    chat.handle("Carry it out.")

    proposal = the_proposal(workspace)
    assert person.questions == [
        f"Accept {proposal.id}? [y]es / [n]o / [l]ater: ",
        f"The assistant asks to accept {proposal.id}. "
        "[y]es / [n]o, or type what you want instead: ",
    ]
    assert proposal.status == "proposed"


def test_a_question_left_with_ctrl_c_is_no_yes(workspace: Workspace) -> None:
    # The assistant asks, and the person presses Ctrl-C at the question.
    # Then the assistant judges the same call safe: the person is asked again.
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY),
            then("accept_proposal", workspace, **UNSURE),
            then("accept_proposal", workspace, **SAFE),
            says("Then it stays open."),
        ]
    )
    person = Person(answers=[CTRL_C, "no"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay.")
    chat.handle("Carry it out.")

    proposal = the_proposal(workspace)
    assert len(person.questions) == 2
    (shown,) = [text for text in person.shown if "You are asked all the same" in text]
    assert f"you were asked about {proposal.id} before in this chat, and did not say yes" in shown
    assert proposal.status == "proposed"
    assert chat.record.not_agreed_to == [proposal.id]


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param([CTRL_C], id="Ctrl-C at the question"),
        pytest.param(["n", CTRL_C], id="no, then Ctrl-C at the question why"),
    ],
)
def test_ctrl_c_at_the_question_after_a_turn_leaves_the_proposal_open_and_not_agreed_to(
    workspace: Workspace, caplog: pytest.LogCaptureFixture, answers: list[str]
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY),
            says("It is proposed."),
            then("accept_proposal", workspace, **SAFE),
            says("Then it stays open."),
        ]
    )
    # Asked when the turn is over: Ctrl-C. Then, in auto mode, asked again: no.
    person = Person(answers=[*answers, "no"])
    chat = start_chat(workspace, model, person, auto=False)

    # The Ctrl-C leaves the chat's own code: the terminal's loop takes it (cli_chat.py).
    with pytest.raises(KeyboardInterrupt):
        chat.handle("Add a class Essay.")
    chat.handle("/mode auto")
    chat.handle("Carry it out.")

    proposal = the_proposal(workspace)
    assert person.questions[-1] == (
        f"The assistant asks to accept {proposal.id}. [y]es / [n]o, or type what you want instead: "
    )
    assert len(person.questions) == len(answers) + 1
    # Not accepted, and not rejected either: the question was left.
    assert proposal.status == "proposed"
    assert chat.record.not_agreed_to == [proposal.id]
    # The debug log says once why it is held back from then on.
    lines = [record.getMessage() for record in caplog.records if record.levelno == logging.DEBUG]
    assert lines.count(the_line_about_ctrl_c(proposal.id)) == 1


def the_line_about_ctrl_c(subject: str) -> str:
    """Return the line of the debug log for a question about ``subject`` left with Ctrl-C."""

    return (
        f"the question about {subject} was left with Ctrl-C: no yes was given, "
        "so it stays written down as not agreed to"
    )


def test_the_file_of_the_record_has_it_before_the_question_is_read(workspace: Workspace) -> None:
    # A chat that ends while a question is on the screen (a closed terminal)
    # is reopened from its file: the file must know of the question by then.
    in_the_file: list[list[str]] = []

    class PersonWhoLooksAtTheFile(Person):
        def ask(self, question: str) -> str:
            in_the_file.append(chat.store.get(chat.record.id).not_agreed_to)
            return super().ask(question)

    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **UNSURE), says("Accepted.")]
    )
    chat = start_chat(workspace, model, PersonWhoLooksAtTheFile(answers=["yes"]))

    chat.handle("Add a class Essay.")

    proposal = the_proposal(workspace)
    assert in_the_file == [[proposal.id]]
    # The yes took it out again, in the file too.
    assert proposal.status == "accepted"
    assert chat.store.get(chat.record.id).not_agreed_to == []


def test_a_proposal_rejected_at_a_no_stays_written_down_as_not_agreed_to(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(ADD_ESSAY), says("It is proposed.")])
    person = Person(answers=["n", "It is no class of ours."])
    chat = start_chat(workspace, model, person, auto=False)

    chat.handle("Add a class Essay.")

    proposal = the_proposal(workspace)
    assert proposal.status == "rejected"
    assert chat.record.not_agreed_to == [proposal.id]


def test_what_the_user_said_yes_to_before_is_not_held_back(workspace: Workspace) -> None:
    # A file the person agreed to change once: the next change is the assistant's to judge.
    notes = workspace.root / "notes.md"
    notes.write_text("Monday, at ten.\n", encoding="utf-8")
    first = {"file": "notes.md", "edits": [{"old": "Monday", "new": "Friday"}], **UNSURE}
    second = {"file": "notes.md", "edits": [{"old": "ten", "new": "nine"}], **SAFE}
    model = ScriptedProvider(
        [calls(("edit_file", first)), calls(("edit_file", second)), says("Changed.")]
    )
    person = Person(answers=["yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("The meeting is on Friday at nine now.")

    assert len(person.questions) == 1
    assert notes.read_text(encoding="utf-8") == "Friday, at nine.\n"
    assert chat.record.not_agreed_to == []


def test_a_no_to_an_earlier_question_holds_on_after_a_later_yes(workspace: Workspace) -> None:
    # A file the person would not have changed at first: after that every
    # change of it is put to them, also once they have said yes to one.
    notes = workspace.root / "notes.md"
    notes.write_text("Monday, at ten.\n", encoding="utf-8")
    to_tuesday = {"file": "notes.md", "edits": [{"old": "Monday", "new": "Tuesday"}], **UNSURE}
    to_friday = {"file": "notes.md", "edits": [{"old": "Monday", "new": "Friday"}], **SAFE}
    to_nine = {"file": "notes.md", "edits": [{"old": "ten", "new": "nine"}], **SAFE}
    model = ScriptedProvider(
        [
            calls(("edit_file", to_tuesday)),
            calls(("edit_file", to_friday)),
            calls(("edit_file", to_nine)),
            says("Changed."),
        ]
    )
    person = Person(answers=["no", "yes", "yes"])
    chat = start_chat(workspace, model, person)

    chat.handle("The meeting is on Friday at nine now.")

    assert len(person.questions) == 3
    assert notes.read_text(encoding="utf-8") == "Friday, at nine.\n"
    assert len(chat.record.not_agreed_to) == 1


@pytest.fixture
def two_endpoints(tmp_path: Path) -> Workspace:
    """A workspace with two endpoints, neither started: their ports are only written down."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n'
        '[endpoints.zeta]\nkind = "managed"\nport = 9001\n'
        '[endpoints.alpha]\nkind = "managed"\nport = 9002\n',
    )
    return Workspace.load(tmp_path)


def test_a_no_to_two_endpoints_at_once_holds_for_each_of_them(two_endpoints: Workspace) -> None:
    # Asked about both, the person says no. Then the assistant judges it safe
    # to start one of them alone: the person is asked again.
    # (No server is started in this test: every answer is no.)
    model = ScriptedProvider(
        [
            calls(("start_endpoint", UNSURE)),
            calls(("start_endpoint", {"endpoint": "alpha", **SAFE})),
            says("Then they stay stopped."),
        ]
    )
    person = Person(answers=["no", "no"])
    chat = start_chat(two_endpoints, model, person)

    chat.handle("What does the memory hold?")

    choices = " [y]es / [n]o, or type what you want instead: "
    assert person.questions == [
        "The assistant asks to start the endpoints 'alpha' and 'zeta', "
        "SPARQL servers on this machine." + choices,
        "The assistant asks to start the endpoint 'alpha', a SPARQL server on this machine."
        + choices,
    ]
    (shown,) = [text for text in person.shown if "You are asked all the same" in text]
    assert "you were asked about alpha before in this chat, and did not say yes." in shown
    # Each endpoint is written down by its own name.
    assert chat.record.not_agreed_to == ["alpha", "zeta"]


def test_a_call_for_two_endpoints_is_put_to_the_user_if_one_of_them_was_refused(
    two_endpoints: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    # A no to one endpoint. Then the assistant judges it safe to start both.
    model = ScriptedProvider(
        [
            calls(("start_endpoint", {"endpoint": "zeta", **UNSURE})),
            calls(("start_endpoint", SAFE)),
            says("Then they stay stopped."),
        ]
    )
    person = Person(answers=["no", "no"])
    chat = start_chat(two_endpoints, model, person)

    chat.handle("What does the memory hold?")

    # The whole call is put to the person, in one question.
    assert len(person.questions) == 2
    assert person.questions[1].startswith(
        "The assistant asks to start the endpoints 'alpha' and 'zeta', "
    )
    # What they read above it names the endpoint they said no to, and not the other.
    held = "you were asked about zeta before in this chat, and did not say yes"
    (shown,) = [text for text in person.shown if "You are asked all the same" in text]
    assert f"You are asked all the same: {held}.\n" in shown
    assert chat.record.not_agreed_to == ["zeta", "alpha"]
    # The debug log names the rule that held the call back, in the same words.
    lines = [record.getMessage() for record in caplog.records if record.levelno == logging.DEBUG]
    assert f"start_endpoint is put to the user whatever the judgement: {held}" in lines


def test_a_yes_to_a_question_about_two_things_takes_out_only_what_it_wrote_down(
    workspace: Workspace,
) -> None:
    # The two questions are put as a tool would put them, but without a
    # tool: a yes to two endpoints would start two servers.
    person = Person(answers=["no", "yes"])
    chat = start_chat(workspace, ScriptedProvider([]), person)
    ask = chat.context.ask
    assert ask is not None
    about_one = Question(shown="", line="Start a?", not_done="", undecided="", subject="a")
    about_both = Question(
        shown="",
        line="Start a and b?",
        not_done="",
        undecided="",
        subject="a, b",
        subjects=("a", "b"),
    )

    ask(about_one)
    ask(about_both)

    # The yes takes out b, which its question wrote down. The no to a holds on.
    assert chat.record.not_agreed_to == ["a"]


def test_a_judged_action_shows_what_it_is_about_before_the_line_with_the_reason(
    workspace: Workspace,
) -> None:
    notes = workspace.root / "notes.md"
    notes.write_text("The meeting is on Monday.\n", encoding="utf-8")
    change = {"file": "notes.md", "edits": [{"old": "Monday", "new": "Friday"}], **SAFE}
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY),
            then("accept_proposal", workspace, **SAFE),
            calls(("edit_file", change)),
            says("Both are done."),
        ]
    )
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, carry it out, and move the meeting to Friday.")

    proposal = the_proposal(workspace)
    # The proposal, as a question would have shown it, and then the line.
    as_it_was = proposal_as_text(workspace, proposal.model_copy(update={"status": "proposed"}))
    accepted = person.shown.index(
        f"  auto mode: accept_proposal {proposal.id} is run at the assistant's own judgement. "
        f"Its reason: {REASON}"
    )
    assert person.shown[accepted - 1] == as_it_was
    # The lines of the file that change, and then the line.
    changed = person.shown.index(
        "  auto mode: edit_file notes.md is run at the assistant's own judgement. "
        f"Its reason: {REASON}"
    )
    assert person.shown[changed - 1] == (
        "line 1:\n- The meeting is on Monday.\n+ The meeting is on Friday."
    )
    assert person.questions == []


def test_a_call_without_a_judgement_is_not_run(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace), says("I left it open.")]
    )
    # The proposal is still open when the turn is over, so the program puts
    # it to the person, as in manual mode: they leave it for later.
    person = Person(answers=["later"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    assert proposal.status == "proposed"
    assert model.sent[2].answers[0].text == (
        "accept_proposal is run at your own judgement, as the chat is in auto mode: give "
        "'judgement', \"safe\" or \"ask\", and 'judgement_reason', one sentence that says why."
    )
    assert person.questions == [f"Accept {proposal.id}? [y]es / [n]o / [l]ater: "]


def test_a_reason_that_says_nothing_is_no_judgement(workspace: Workspace) -> None:
    empty = {"judgement": "safe", "judgement_reason": "  "}
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **empty), says("I left it open.")]
    )
    chat = start_chat(workspace, model, Person(answers=["later"]))

    chat.handle("Add a class Essay, and carry it out.")

    assert the_proposal(workspace).status == "proposed"
    assert model.sent[2].answers[0].text.startswith("accept_proposal is run at your own judgement")


def test_the_four_tools_that_take_a_path_outside_the_project_ask_in_auto_mode_too(
    workspace: Workspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    registry = default_registry()
    for name in ASKED:
        tool = registry.find(name)
        assert tool is not None
        assert [level_of(tool, mode) for mode in MODES] == ["ask", "ask", "never"]
        assert not is_judged(tool, "auto", None)

    # In a chat: the assistant gives a judgement, and the user is asked all the same.
    target = tmp_path_factory.mktemp("elsewhere") / "library.ttl"
    export = {"ontology": "library", "to": str(target), **SAFE}
    model = ScriptedProvider([calls(("export_ontology", export)), says("Then not.")])
    person = Person(answers=["no"])
    chat = start_chat(workspace, model, person)

    chat.handle("Write the library to a file.")

    assert len(person.questions) == 1
    assert not target.exists()


def test_a_tool_the_project_makes_ask_is_not_left_to_the_assistants_judgement(
    tmp_path: Path,
) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n[levels]\naccept_proposal = "ask"\n',
    )
    workspace = Workspace.load(tmp_path)
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **SAFE), says("Then not.")]
    )
    person = Person(answers=["no"])
    chat = start_chat(workspace, model, person)

    chat.handle("Add a class Essay, and carry it out.")

    # It is not among the judged tools, is shown without a judgement, and asks.
    assert "accept_proposal" not in person.shown[0].split("You are still asked")[0]
    assert "judgement" not in schema_of(model, "accept_proposal")["properties"]  # type: ignore[operator]
    assert len(person.questions) == 1
    assert the_proposal(workspace).status == "proposed"


def test_in_manual_mode_a_judgement_decides_nothing(workspace: Workspace) -> None:
    # A model that was in auto mode a moment ago may still send one.
    model = ScriptedProvider(
        [calls(ADD_ESSAY), then("accept_proposal", workspace, **SAFE), says("Then not.")]
    )
    person = Person(answers=["no"])
    chat = start_chat(workspace, model, person, auto=False)

    chat.handle("Add a class Essay, and carry it out.")

    proposal = the_proposal(workspace)
    assert person.questions == [
        f"The assistant asks to accept {proposal.id}. [y]es / [n]o, or type what you want instead: "
    ]
    assert proposal.status == "proposed"


# ----- where nobody chose auto mode ---------------------------------------------------


def test_where_nobody_can_be_asked_a_judgement_runs_nothing(workspace: Workspace) -> None:
    elsewhere = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept = {"proposal": elsewhere.id, **SAFE}
    registry = default_registry()

    in_p_mode = registry.run(ToolContext(workspace=workspace, mode="-p"), "accept_proposal", accept)
    in_a_run = registry.run(
        ToolContext(workspace=workspace, mode="-p", treated_like_p=True), "accept_proposal", accept
    )

    assert in_p_mode.text.startswith("accept_proposal is not run in -p mode: nobody is there")
    assert in_a_run.text.startswith("accept_proposal is not run here: user is not in the loop")
    assert the_proposal(workspace).status == "proposed"


def test_a_person_at_the_terminal_gives_no_judgement(workspace: Workspace) -> None:
    elsewhere = propose_add(workspace, "library", ":Essay a owl:Class .")

    result = default_registry().run_for_a_person(
        ToolContext(workspace=workspace, person="ann"),
        "accept_proposal",
        {"proposal": elsewhere.id},
    )

    assert result.ok
    proposal = the_proposal(workspace)
    assert (proposal.decided_by, proposal.mode, proposal.judgement) == ("ann", "", "")


# ----- the registry's part --------------------------------------------------------------


class NameArguments(Arguments):
    name: str = Field(description="A name.")


class JudgedArguments(Arguments):
    judgement: str = Field(description="An argument that takes the registry's own name.")


def a_tool(name: str, parameters: type[Arguments]) -> Tool:
    return Tool(
        name=name,
        group="test",
        effect="decide",
        description="A tool for the tests.",
        parameters=parameters,
        handler=lambda _context, _arguments: "done",
    )


def test_a_schema_gets_the_two_arguments_only_when_asked_for() -> None:
    tool = a_tool("decide_something", NameArguments)

    plain = tool.schema()
    judged = tool.schema(with_judgement=True)

    assert list(plain["properties"]) == ["name"]
    assert list(judged["properties"]) == ["name", "judgement", "judgement_reason"]
    assert judged["required"] == ["name", "judgement", "judgement_reason"]
    # The tool's own schema is not changed by it.
    assert list(tool.schema()["properties"]) == ["name"]


def test_no_tool_may_have_an_argument_of_the_registrys_two_names() -> None:
    with pytest.raises(ValueError, match="has an argument called 'judgement'"):
        ToolRegistry([a_tool("decide_something", JudgedArguments)])


# ----- the debug log --------------------------------------------------------------------


def lines_about_auto_mode(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the lines of the less detailed log that speak of the mode or a judgement."""

    words = ("auto mode", "manual mode", "judgement")
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and any(word in record.getMessage() for word in words)
        # (The registry's line of each call holds the call's arguments, the
        # judgement among them: that line is every tool's, not auto mode's.)
        and not record.getMessage().startswith(("accept_proposal {", "propose_add {"))
    ]


def test_the_debug_log_follows_the_mode_and_each_judgement(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    elsewhere = propose_add(workspace, "library", ":Poem a owl:Class .")
    # The chat makes two proposals. Then one reply with five calls: no
    # judgement; to ask, which the person answers with no; a proposal from
    # elsewhere; the one the person said no to, now judged safe; and the
    # other proposal of the chat, judged safe.
    model = ScriptedProvider(
        [
            calls(ADD_ESSAY, ADD_STORY),
            lambda: calls(
                ("accept_proposal", {"proposal": adding(workspace, "Essay").id}),
                ("accept_proposal", {"proposal": adding(workspace, "Essay").id, **UNSURE}),
                ("accept_proposal", {"proposal": elsewhere.id, **SAFE}),
                ("accept_proposal", {"proposal": adding(workspace, "Essay").id, **SAFE}),
                ("accept_proposal", {"proposal": adding(workspace, "Story").id, **SAFE}),
            ),
            says("Done."),
        ]
    )
    chat = start_chat(workspace, model, Person(answers=["no", "no", "no"]))

    chat.handle("Add the classes Essay and Story, and carry them out.")
    chat.handle("/mode manual")

    essay, story = adding(workspace, "Essay"), adding(workspace, "Story")
    assert lines_about_auto_mode(caplog) == [
        f"chat {chat.record.id} is now in auto mode, chosen with /mode",
        "accept_proposal was not run: called in auto mode without a judgement",
        "accept_proposal: the assistant's judgement is to ask the user",
        f"accept_proposal is put to the user whatever the judgement: {elsewhere.id} was not "
        "made in this chat",
        f"accept_proposal is put to the user whatever the judgement: you were asked about "
        f"{essay.id} before in this chat, and did not say yes",
        f"accept_proposal {story.id} is run at the assistant's own judgement, in auto mode; "
        f"its reason has {len(REASON)} character(s)",
        f"chat {chat.record.id} is now in manual mode, chosen with /mode",
    ]
    assert (essay.status, story.status) == ("proposed", "accepted")
    # A reason is a sentence of the conversation: the less detailed log has
    # its length, also in the line that shows a call's arguments.
    every_line = "\n".join(
        record.getMessage() for record in caplog.records if record.levelno == logging.DEBUG
    )
    assert REASON not in every_line
    assert f'"judgement": "safe", "judgement_reason": "({len(REASON)} characters)"' in every_line


def adding(workspace: Workspace, name: str) -> Proposal:
    """Return the one proposal that adds the class ``name``."""

    (proposal,) = [
        one
        for one in ProposalStore(workspace.proposals_dir).all()
        if f":{name} " in one.additions or f"#{name}>" in one.additions
    ]
    return proposal


def test_words_sent_in_a_wrong_shape_stay_out_of_the_less_detailed_log_too(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    elsewhere = propose_add(workspace, "library", ":Poem a owl:Class .")
    words = "The user asked for this in so many words."
    as_a_list = {"judgement": "safe", "judgement_reason": [words]}
    in_the_wrong_place = {"judgement": words, "judgement_reason": "x"}
    model = ScriptedProvider(
        [
            calls(
                ("accept_proposal", {"proposal": elsewhere.id, **as_a_list}),
                ("accept_proposal", {"proposal": elsewhere.id, **in_the_wrong_place}),
            ),
            says("I gave it wrongly."),
        ]
    )
    chat = start_chat(workspace, model, Person(answers=["later"]))

    chat.handle("Accept the proposal that is waiting.")

    # Neither call was run, and neither left its words in the log.
    assert the_proposal(workspace).status == "proposed"
    every_line = "\n".join(
        record.getMessage() for record in caplog.records if record.levelno == logging.DEBUG
    )
    assert words not in every_line
    assert '"judgement_reason": "(not a text)"' in every_line
    assert '"judgement": "(neither safe nor ask)"' in every_line


def test_a_block_writer_is_told_to_verify_only_where_verifying_is_left_to_it(
    tmp_path: Path,
) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    note = {"text": "Books are bound."}
    last_line = {}
    for name, levels in (("as built", ""), ("stricter", '\n[levels]\nverify_block = "ask"\n')):
        folder = tmp_path / name.replace(" ", "-")
        folder.mkdir()
        (folder / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
        write_manifest(folder, '[ontologies.library]\nsource = "library.ttl"\n' + levels)
        workspace = Workspace.load(folder)
        model = ScriptedProvider([calls(("write_block", note)), says("Written.")])
        chat = start_chat(workspace, model, Person(answers=["later"]))
        chat.handle("/auto-memory on")

        chat.handle("Write down that books are bound.")

        last_line[name] = model.sent[1].answers[0].text.splitlines()[-1]

    assert last_line["as built"] == (
        "Auto memory is on: if this is worth verifying, verify it now with verify_block."
    )
    # The project makes verify_block ask: "verify it now" would be untrue there.
    assert last_line["stricter"] == (
        "Auto memory is on: if this is worth verifying, ask the user now with verify_block."
    )


def test_auto_memory_says_that_in_auto_mode_a_block_is_verified_without_a_question(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([says("Understood.")])
    person = Person()
    chat = start_chat(workspace, model, person)

    chat.handle("/auto-memory on")
    chat.handle("Hello.")

    assert person.shown[-2] == (
        "Auto memory is now on, and the chat is in auto mode: the assistant verifies a block "
        "itself, without asking you, whenever it finds one worth it. /save keeps it for next "
        "time."
    )
    # The assistant reads what holds in auto mode last.
    note = model.sent[0].text.split("[Note from the program: The user switched auto memory on.")[1]
    assert note.split("]")[0].endswith(
        "A block is verified without a question now: with auto memory on, verify one that is "
        "worth keeping; with auto memory off, only one the user has asked you to verify."
    )
