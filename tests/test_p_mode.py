"""Tests for the -p mode: one task, the assistant works by itself, one result.

The first part gives the run a scripted model (``run_p_mode`` in
``agents/p_mode.py``). The second runs the real command, ``semantic-agent
-p "..."``, against the stand-in server.
"""

import json
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.agents.chat import ChatError, ChatIO
from semantic_agent.agents.p_mode import PModeError, Result, run_p_mode
from semantic_agent.agents.provider import Reply
from semantic_agent.agents.record import RunStore
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.blocks import BlockStore
from semantic_agent.cli import app
from semantic_agent.proposals import ProposalStore
from semantic_agent.state import add_ontology
from semantic_agent.workspace import Workspace, create_manifest, write_manifest
from standin import StandIn, openai_answer

runner = CliRunner()

# What running the real program, as a program of its own, gives back.
Ran = subprocess.CompletedProcess[str]

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project with the library ontology added."""

    create_manifest(tmp_path)
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    project, _name = add_ontology(Workspace.load(tmp_path), tmp_path / "library.ttl")
    return project


class Screen:
    """Stands in for whatever shows the run: keeps the lines, and fails if asked a question."""

    def __init__(self) -> None:
        self.shown: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, question: str) -> str:
        # Nobody is there in -p mode: no question may be put.
        raise AssertionError(f"a question was asked in -p mode: {question}")


def run(
    workspace: Workspace, model: ScriptedProvider, task: str, **options: object
) -> tuple[Result, Screen]:
    """Run one task in -p mode with the scripted model, and return the result and what was shown."""

    screen = Screen()
    result = run_p_mode(
        workspace,
        task,
        io=ChatIO(show=screen.show, ask=screen.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
        **options,  # type: ignore[arg-type]
    )
    return result, screen


# ----- the run, with a scripted model -------------------------------------------------------


def test_the_assistant_works_by_itself_and_gives_one_result(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "novel"})),
            calls(("describe_entity", {"ontology": "library", "entity": "Novel"})),
            says("Novel is a kind of Book."),
        ]
    )

    result, screen = run(workspace, model, "Is there a class for novels?")

    assert result.ok
    assert result.answer == "Novel is a kind of Book."
    assert result.error == ""
    # The model's id, as the settings have it (the scripted model stands in for it).
    assert result.model == workspace.model()[1].model
    # Two steps of work, then the answer: each tool that was called, in order.
    assert result.tools == [
        {"name": "search_entities", "ok": True},
        {"name": "describe_entity", "ok": True},
    ]
    assert result.proposals == []
    assert result.blocks == []
    # The task went to the model behind the briefing on the project.
    assert "Ontology library" in model.sent[0].text
    assert model.sent[0].text.endswith("Is there a class for novels?")
    # Before anything was sent, the run said where it would be sent.
    assert screen.shown[0].startswith("Semantic Agent -p · model '")


def test_the_assistant_is_told_how_such_a_run_works(workspace: Workspace) -> None:
    model = ScriptedProvider([says("Done.")])

    run(workspace, model, "Count the classes.")

    assert "How this run works" in model.instructions
    assert "nobody is at the keyboard while you work" in model.instructions
    assert "The run ends with the first message in which you call no tool" in model.instructions
    # It is not told that it is in a conversation.
    assert "How this conversation works" not in model.instructions
    # Nor about auto memory: in such a run no block can be verified at all.
    assert "Auto memory" not in model.sent[0].text
    assert "You are talking with a person in a terminal" not in model.instructions


def test_a_run_is_kept_as_a_chat_is_and_its_answer_in_a_file_of_its_own(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([says("There are two classes.")])

    result, _screen = run(workspace, model, "Count the classes.")

    record = RunStore(workspace.runs_dir).get(result.run)
    assert record.kind == "chat"
    assert record.agent == "assistant"
    assert record.outcome == "closed"
    assert record.steps[0].person == "Count the classes."
    assert result.answer_file == workspace.runs_dir / f"{result.run}.answer.md"
    assert result.answer_file.read_text(encoding="utf-8") == "There are two classes.\n"
    # The second file is not taken for a run.
    assert [each.id for each in RunStore(workspace.runs_dir).all()] == [result.run]


def test_a_proposal_made_in_a_run_waits_and_is_named(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."})),
            says("I proposed to add the class Essay."),
        ]
    )

    # (The screen fails the test if a question is asked.)
    result, _screen = run(workspace, model, "Add a class for essays.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert result.proposals == [proposal.id]
    assert proposal.status == "proposed"
    assert result.ok


def test_in_a_run_the_assistant_cannot_accept_its_own_proposal(workspace: Workspace) -> None:
    def accept_it() -> Reply:
        (proposal,) = ProposalStore(workspace.proposals_dir).all()
        return calls(("accept_proposal", {"proposal": proposal.id}))

    model = ScriptedProvider(
        [
            calls(("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."})),
            accept_it,
            says("I proposed the class Essay; it waits for you."),
        ]
    )

    result, _screen = run(workspace, model, "Add a class for essays, and accept it.")

    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    # Nobody is there to ask: the tool is not run, and the model is told so.
    assert proposal.status == "proposed"
    assert result.tools == [
        {"name": "propose_add", "ok": True},
        {"name": "accept_proposal", "ok": False},
    ]
    assert model.sent[2].answers[0].text == (
        "accept_proposal is not run in -p mode: nobody is there to ask. "
        "A person can do it with 'semantic-agent proposal accept'"
    )


def test_in_a_run_a_note_is_not_followed_by_a_reminder_to_ask(workspace: Workspace) -> None:
    # Auto memory is switched on in the settings. In a run nobody can be
    # asked, so the assistant is not told to ask.
    write_manifest(
        workspace.root,
        workspace.manifest.read_text(encoding="utf-8") + "\n[agents]\nauto_memory = true\n",
    )
    model = ScriptedProvider([calls(("write_block", {"text": "Books are bound."})), says("Ok.")])

    run(Workspace.load(workspace.root), model, "Note that books are bound.")

    told = model.sent[1].answers[0].text
    assert told.endswith("It is kept in long-term memory only if a person verifies it.")
    assert "Auto memory" not in told


def test_in_a_run_the_assistant_cannot_verify_what_it_wrote(workspace: Workspace) -> None:
    def verify_it() -> Reply:
        (block,) = BlockStore(workspace.blocks_dir).all()
        return calls(("verify_block", {"block": block.id}))

    model = ScriptedProvider(
        [calls(("write_block", {"text": "Books are bound."})), verify_it, says("Noted.")]
    )

    run(workspace, model, "Note that books are bound, and keep it.")

    (block,) = BlockStore(workspace.blocks_dir).all()
    assert not block.latest.verified
    assert model.sent[2].answers[0].text == (
        "verify_block is not run in -p mode: nobody is there to ask. "
        "A person can do it with 'semantic-agent block verify'"
    )


def test_a_block_written_in_a_run_is_named(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("get_block_about", {"ontology": "library", "entity": "Book"})),
            calls(("write_block", {"text": "Books are bound.", "ontology": "library"})),
            says("Noted."),
        ]
    )

    result, _screen = run(workspace, model, "Note that books are bound.")

    written = [
        block.id
        for block in BlockStore(workspace.blocks_dir).all()
        if block.selector.kind == "written"
    ]
    # The block that was only taken is not among them.
    assert result.blocks == written
    assert len(written) == 1


def test_a_run_that_uses_all_its_steps_says_how_to_go_on(workspace: Workspace) -> None:
    look = calls(("list_ontologies", {}), text="Still looking.")
    model = ScriptedProvider([look, look, look])

    result, _screen = run(workspace, model, "Look around.", steps=2, project_words=" --project x")

    assert not result.ok
    # What the assistant wrote last is the answer.
    assert result.answer == "Still looking."
    assert result.error == (
        "The assistant used all 2 steps and had not ended. "
        'To let it go on: semantic-agent -p "continue" --continue --project x. '
        "To give it more: --steps N, or [agents] max_steps in the settings"
    )
    assert len(result.tools) == 2
    # The record is kept, so nothing is lost.
    assert RunStore(workspace.runs_dir).get(result.run).steps


def test_a_run_goes_on_with_an_earlier_one(workspace: Workspace) -> None:
    first, _screen = run(workspace, ScriptedProvider([says("Two classes.")]), "Count the classes.")
    earlier = RunStore(workspace.runs_dir).get(first.run)
    model = ScriptedProvider([says("Book and Novel.")])

    second, _screen = run(workspace, model, "Name them.", resume=earlier)

    assert second.run == first.run
    assert second.answer == "Book and Novel."
    # The model was handed the earlier exchange, and the record holds both.
    assert model.history
    assert len(RunStore(workspace.runs_dir).get(first.run).steps) == 2
    # The tokens and the tools are those of this run alone.
    assert second.tools == []
    # The file holds the answer of the last run.
    assert second.answer_file is not None
    assert second.answer_file.read_text(encoding="utf-8") == "Book and Novel.\n"


def test_a_conversation_too_long_for_the_model_is_the_error_of_the_run(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([Reply(text="So far", calls=(), stop="too_long", model="scripted")])

    result, _screen = run(workspace, model, "Go through everything.")

    assert not result.ok
    assert result.error == "The conversation grew longer than the model can read"


def test_the_steps_and_seconds_of_the_settings_hold_unless_the_run_is_told_otherwise(
    workspace: Workspace,
) -> None:
    # The settings allow 24 steps. One step is not enough for this script ...
    look = calls(("list_ontologies", {}))
    told, _screen = run(workspace, ScriptedProvider([look, says("Done.")]), "Look.", steps=1)
    # ... and without the option the run ends as it should.
    untold, _screen = run(workspace, ScriptedProvider([look, says("Done.")]), "Look.")

    assert not told.ok
    assert "used all 1 steps" in told.error
    assert untold.ok


def test_a_file_is_attached_to_the_task(workspace: Workspace, tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("A book has pages.\n", encoding="utf-8")
    model = ScriptedProvider([says("Read.")])

    run(workspace, model, "Read my notes.", files=[notes])

    sent = model.sent[0].text
    assert "[The person attached the file 'notes.txt'. Its content:]\nA book has pages." in sent
    assert sent.endswith("Read my notes.")
    # Only the file's name is passed on, not where it is.
    assert str(tmp_path) not in sent


def test_a_file_that_cannot_be_read_stops_the_run_before_anything_is_sent(
    workspace: Workspace, tmp_path: Path
) -> None:
    model = ScriptedProvider([says("Read.")])

    with pytest.raises(ChatError, match=r"cannot read .*missing\.txt"):
        run(workspace, model, "Read my notes.", files=[tmp_path / "missing.txt"])

    assert model.sent == []


def test_effort_cannot_be_set_for_a_model_that_has_none(workspace: Workspace) -> None:
    write_models_file(
        workspace.root,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\nbase_url = "http://x/v1"\n'
        '\n[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        '\n[models.plan]\nprovider = "chatgpt"\nmodel = "gpt-plan"\n',
    )
    project = Workspace.load(workspace.root)
    model = ScriptedProvider([says("Done.")])

    with pytest.raises(
        PModeError,
        match="--effort cannot be set for a model of a ChatGPT plan; the model 'plan' is one",
    ):
        run(project, model, "Look.", model_name="plan", effort="high")
    # A program has levels of its own: codex has no "none".
    with pytest.raises(
        PModeError, match="--effort is one of: low, medium, high, xhigh, max, ultra"
    ):
        run(project, model, "Look.", model_name="codex", effort="none")
    # A level the model does not take is answered with the levels it takes.
    with pytest.raises(PModeError, match="--effort is one of: low, medium, high, xhigh, max"):
        run(project, model, "Look.", model_name="claude", effort="very")
    # Two levels are for a model at OpenAI only.
    with pytest.raises(PModeError, match="--effort is one of: low, medium, high, xhigh, max"):
        run(project, model, "Look.", model_name="claude", effort="none")

    assert model.sent == []


def test_with_several_models_and_no_usual_one_a_model_must_be_named(
    workspace: Workspace,
) -> None:
    write_models_file(
        workspace.root,
        '[models.one]\nprovider = "openai-compatible"\nmodel = "a"\nbase_url = "http://x/v1"\n'
        '\n[models.two]\nprovider = "openai-compatible"\nmodel = "b"\nbase_url = "http://x/v1"\n',
    )
    project = Workspace.load(workspace.root)
    model = ScriptedProvider([says("Done.")])

    with pytest.raises(PModeError) as refused:
        run(project, model, "Look.")
    named, _screen = run(project, model, "Look.", model_name="two")

    assert str(refused.value) == (
        "several models are declared and none is the usual one. "
        "Name one with --model NAME: claude-code, codex, one, two"
    )
    assert named.ok
    assert named.model == "b"


def test_a_model_that_answers_nothing_is_not_an_answer(workspace: Workspace) -> None:
    result, _screen = run(workspace, ScriptedProvider([says("")]), "Look.")

    assert not result.ok
    assert result.error == "The model answered nothing"
    assert result.answer_file is None


# ----- the answer in a file the person names ----------------------------------------------


def test_the_answer_is_also_written_to_the_file_that_is_named(
    workspace: Workspace, tmp_path: Path
) -> None:
    named = tmp_path / "answers" / "classes.md"
    named.parent.mkdir()
    model = ScriptedProvider([says("There are two classes.")])

    result, _screen = run(workspace, model, "Count the classes.", output=named)

    assert result.ok
    assert result.output == named
    assert named.read_text(encoding="utf-8") == "There are two classes.\n"
    # The file beside the record is written as well: the record stays whole.
    assert result.answer_file == workspace.runs_dir / f"{result.run}.answer.md"
    assert result.answer_file.read_text(encoding="utf-8") == "There are two classes.\n"


def test_a_file_that_is_there_already_is_not_written_over_unasked(
    workspace: Workspace, tmp_path: Path
) -> None:
    named = tmp_path / "classes.md"
    named.write_text("What was here before.\n", encoding="utf-8")
    model = ScriptedProvider([says("There are two classes.")])

    with pytest.raises(PModeError) as refused:
        run(workspace, model, "Count the classes.", output=named)

    assert str(refused.value) == f"{named} already exists; pass --force to replace it"
    # It was refused before anything was sent, and the file is as it was.
    assert model.sent == []
    assert named.read_text(encoding="utf-8") == "What was here before.\n"


def test_with_force_a_file_that_is_there_is_replaced(workspace: Workspace, tmp_path: Path) -> None:
    named = tmp_path / "classes.md"
    named.write_text("What was here before.\n", encoding="utf-8")
    model = ScriptedProvider([says("There are two classes.")])

    result, _screen = run(workspace, model, "Count the classes.", output=named, force=True)

    assert result.ok
    assert named.read_text(encoding="utf-8") == "There are two classes.\n"


def test_a_file_in_a_folder_that_is_not_there_stops_the_run_before_anything_is_sent(
    workspace: Workspace, tmp_path: Path
) -> None:
    named = tmp_path / "no-such-folder" / "classes.md"
    model = ScriptedProvider([says("There are two classes.")])

    with pytest.raises(PModeError) as refused:
        run(workspace, model, "Count the classes.", output=named)

    assert str(refused.value) == f"cannot write {named}: the folder {named.parent} is not there"
    assert model.sent == []


def test_the_last_words_of_a_run_that_could_not_end_are_written_to_the_file(
    workspace: Workspace, tmp_path: Path
) -> None:
    named = tmp_path / "found.md"
    look = calls(("list_ontologies", {}), text="Still looking.")

    result, _screen = run(workspace, ScriptedProvider([look, look]), "Look.", steps=1, output=named)

    assert not result.ok
    assert result.output == named
    assert named.read_text(encoding="utf-8") == "Still looking.\n"


def test_no_file_is_made_when_the_assistant_wrote_nothing(
    workspace: Workspace, tmp_path: Path
) -> None:
    named = tmp_path / "nothing.md"

    result, _screen = run(workspace, ScriptedProvider([says("")]), "Look.", output=named)

    assert not result.ok
    assert result.output is None
    assert not named.exists()


def test_the_result_as_a_program_reads_it(workspace: Workspace) -> None:
    model = ScriptedProvider([calls(("list_ontologies", {})), says("One ontology.")])

    answered, _screen = run(workspace, model, "How many ontologies?")
    stopped, _screen = run(
        workspace, ScriptedProvider([calls(("list_ontologies", {}))]), "Look.", steps=1
    )

    assert answered.as_json() == {
        "run": answered.run,
        "ok": True,
        "answer": "One ontology.",
        "model": workspace.model()[1].model,
        "tools": [{"name": "list_ontologies", "ok": True}],
        "proposals": [],
        "blocks": [],
        "tokens": {"in": 0, "out": 0},
    }
    # Only a run that did not end with an answer has the field "error".
    assert list(stopped.as_json())[-1] == "error"
    assert stopped.as_json()["ok"] is False


# ----- the command, against the stand-in server ----------------------------------------------
#
# The tests run the command as a script would: its output is not a terminal,
# so the answer alone goes to standard output and everything else to
# standard error.


@pytest.fixture
def server() -> Iterator[StandIn]:
    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


@pytest.fixture
def project(server: StandIn, tmp_path: Path) -> Path:
    """A project with one small ontology, and one model: the stand-in server."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    return tmp_path


def what_the_model_was_sent(server: StandIn, request: int = 0) -> str:
    """Return the text of the last message of a request the stand-in server got."""

    content = server.requests[request]["body"]["messages"][-1]["content"]
    assert isinstance(content, str)
    return content


def test_the_command_prints_the_answer_alone_on_standard_output(
    server: StandIn, project: Path
) -> None:
    server.answer_json(openai_answer("There are two classes."))

    typed = runner.invoke(app, ["-p", "How many classes are there?", "--project", str(project)])

    assert typed.exit_code == 0
    assert typed.stdout == "There are two classes.\n"
    # Which model the task goes to, and where the run is kept, are said beside it.
    said = typed.stderr.splitlines()
    assert said[0] == f"Semantic Agent -p · model 'local' (qwen, at {server.url}/v1)"
    assert said[-1].startswith("Kept as r-")
    assert said[-1].endswith(".answer.md")
    assert what_the_model_was_sent(server).endswith("How many classes are there?")


def test_the_task_can_be_piped_in(server: StandIn, project: Path) -> None:
    server.answer_json(openai_answer("Two."))

    typed = runner.invoke(
        app, ["-p", "--project", str(project)], input="How many classes are there?\n"
    )

    assert typed.exit_code == 0
    assert typed.stdout == "Two.\n"
    assert what_the_model_was_sent(server).endswith("How many classes are there?")


def test_a_message_and_piped_text_are_one_task(server: StandIn, project: Path) -> None:
    server.answer_json(openai_answer("A summary."))

    typed = runner.invoke(
        app,
        ["-p", "Summarise this", "--project", str(project)],
        input="A book has pages.\nA novel is a book.\n",
    )

    assert typed.exit_code == 0
    # What was typed, an empty line, then what was piped in.
    assert what_the_model_was_sent(server).endswith(
        "Summarise this\n\nA book has pages.\nA novel is a book."
    )


def run_the_program(project: Path, *words: str, stdin: int | IO[Any]) -> Ran:
    """Run the real program with the given input, and wait for it at most 60 seconds."""

    return subprocess.run(
        [sys.executable, "-m", "semantic_agent", *words, "--project", str(project)],
        stdin=stdin,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_an_input_that_is_neither_a_pipe_nor_a_file_is_not_waited_for(
    server: StandIn, project: Path
) -> None:
    # A program that starts this one may hand it an open line of its own as
    # input, and never close it. Nothing is piped in through it: a run that
    # waited for text there would wait for ever.
    server.answer_json(openai_answer("Two."))
    ours, theirs = socket.socketpair()

    with ours, theirs:
        ran = run_the_program(project, "-p", "How many classes?", stdin=theirs.fileno())

    assert ran.returncode == 0
    assert ran.stdout == "Two.\n"
    assert what_the_model_was_sent(server).endswith("How many classes?")


def test_text_is_piped_in_through_a_pipe_or_from_a_file(server: StandIn, project: Path) -> None:
    server.answer_json(openai_answer("A summary."))
    server.answer_json(openai_answer("A summary."))
    notes = project / "notes.txt"
    notes.write_text("A book has pages.\n", encoding="utf-8")

    # "... < notes.txt": the input is a file.
    with notes.open(encoding="utf-8") as from_a_file:
        run_the_program(project, "-p", "Summarise this", stdin=from_a_file)
    # "cat notes.txt | ...": the input is a pipe.
    with subprocess.Popen(["cat", str(notes)], stdout=subprocess.PIPE) as cat:
        assert cat.stdout is not None
        run_the_program(project, "-p", "Summarise this", stdin=cat.stdout)

    for request in (0, 1):
        assert what_the_model_was_sent(server, request).endswith(
            "Summarise this\n\nA book has pages."
        )


def test_without_a_task_the_command_says_how_to_give_one(server: StandIn, project: Path) -> None:
    typed = runner.invoke(app, ["-p", "--project", str(project)])

    assert typed.exit_code == 1
    assert typed.stdout == ""
    assert typed.stderr == (
        'Error: give the assistant a task: semantic-agent -p "...", or pipe one in\n'
    )
    assert server.requests == []


def test_the_options_of_the_program_stand_before_p_and_its_own_after_the_task(
    server: StandIn, project: Path
) -> None:
    server.answer_json(openai_answer("Two."))
    before_the_command = ["--debug"]
    after_the_task = ["--model", "local", "--steps", "3", "--seconds", "30"]

    typed = runner.invoke(
        app,
        [
            *before_the_command,
            "-p",
            "How many classes?",
            *after_the_task,
            "--project",
            str(project),
        ],
    )

    assert typed.exit_code == 0
    assert typed.stdout == "Two.\n"
    # The debug mode wrote its log into a file named after the command.
    logs = list((project / ".semantic-space" / "cache" / "logs").glob("*_p.log"))
    assert len(logs) == 1


def test_json_gives_a_program_the_whole_result(server: StandIn, project: Path) -> None:
    add_essay = json.dumps({"ontology": "library", "turtle": ":Essay a owl:Class ."})
    server.answer_json(openai_answer(None, calls=[("c1", "propose_add", add_essay)]))
    server.answer_json(openai_answer("I proposed the class Essay."))

    typed = runner.invoke(
        app, ["-p", "Add a class for essays.", "--json", "--project", str(project)]
    )

    assert typed.exit_code == 0
    result = json.loads(typed.stdout)
    (proposal,) = ProposalStore(Workspace.load(project).proposals_dir).all()
    assert result == {
        "run": result["run"],
        "ok": True,
        "answer": "I proposed the class Essay.",
        "model": "qwen",
        "tools": [{"name": "propose_add", "ok": True}],
        "proposals": [proposal.id],
        "blocks": [],
        # The stand-in server counts 50 tokens in and 7 out for each reply.
        "tokens": {"in": 100, "out": 14},
    }
    assert result["run"].startswith("r-")
    # The proposal waits: nobody accepted it.
    assert proposal.status == "proposed"


def test_a_proposal_that_waits_is_named_beside_the_answer(server: StandIn, project: Path) -> None:
    add_essay = json.dumps({"ontology": "library", "turtle": ":Essay a owl:Class ."})
    server.answer_json(openai_answer(None, calls=[("c1", "propose_add", add_essay)]))
    server.answer_json(openai_answer("I proposed the class Essay."))

    typed = runner.invoke(app, ["-p", "Add a class for essays.", "--project", str(project)])

    (proposal,) = ProposalStore(Workspace.load(project).proposals_dir).all()
    assert typed.exit_code == 0
    assert typed.stdout == "I proposed the class Essay.\n"
    assert (
        f"Proposal {proposal.id} waits for you: "
        f"semantic-agent proposal show {proposal.id} --project {project}\n"
    ) in typed.stderr


def test_a_run_that_could_not_end_gives_status_1_and_says_why(
    server: StandIn, project: Path
) -> None:
    look = json.dumps({})
    server.answer_json(openai_answer("Looking.", calls=[("c1", "list_ontologies", look)]))

    typed = runner.invoke(app, ["-p", "Look around.", "--steps", "1", "--project", str(project)])

    assert typed.exit_code == 1
    # What the assistant wrote last is still printed as the answer.
    assert typed.stdout == "Looking.\n"
    assert typed.stderr.splitlines()[-1] == (
        "Error: The assistant used all 1 steps and had not ended. To let it go on: "
        f'semantic-agent -p "continue" --continue --project {project}. '
        "To give it more: --steps N, or [agents] max_steps in the settings"
    )


def test_continue_goes_on_with_the_run_before(server: StandIn, project: Path) -> None:
    server.answer_json(openai_answer("Two classes."))
    server.answer_json(openai_answer("Book and Novel."))

    first = runner.invoke(app, ["-p", "Count the classes.", "--project", str(project)])
    second = runner.invoke(app, ["-p", "Name them.", "--continue", "--project", str(project)])

    assert first.exit_code == second.exit_code == 0
    assert second.stdout == "Book and Novel.\n"
    (record,) = RunStore(Workspace.load(project).runs_dir).all()
    assert len(record.steps) == 2
    # The second request carried the first exchange.
    earlier = [message["content"] for message in server.requests[1]["body"]["messages"]]
    assert "Two classes." in earlier


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--steps", "0"], "--steps must be between 1 and 500"),
        (["--steps", "501"], "--steps must be between 1 and 500"),
        (["--seconds", "0"], "--seconds must be more than 0"),
        (
            # A model reached through a program takes the levels of its program.
            ["--model", "codex", "--effort", "none"],
            "--effort is one of: low, medium, high, xhigh, max, ultra",
        ),
        # The levels of a server of one's own are those OpenAI has.
        (["--effort", "very"], "--effort is one of: none, minimal, low, medium, high, xhigh, max"),
        (["--model", "other"], "no model named 'other'"),
        (["--file", "no-such-file.txt"], "cannot read no-such-file.txt: No such file or directory"),
    ],
)
def test_an_option_that_cannot_be_used_stops_the_run_before_anything_is_sent(
    server: StandIn, project: Path, options: list[str], message: str
) -> None:
    typed = runner.invoke(app, ["-p", "Look.", *options, "--project", str(project)])

    assert typed.exit_code == 1
    assert typed.stdout == ""
    assert message in typed.stderr
    assert server.requests == []


def test_p_is_listed_among_the_commands_and_has_help_of_its_own() -> None:
    of_the_program = runner.invoke(app, ["--help"])
    of_the_command = runner.invoke(app, ["-p", "--help"])

    assert of_the_program.exit_code == of_the_command.exit_code == 0
    assert "Give the assistant one task." in of_the_program.output
    assert "Usage: semantic-agent -p [OPTIONS] [MESSAGE]" in of_the_command.output
    for option in ("--model", "--continue", "--resume", "--effort", "--steps", "--seconds"):
        assert option in of_the_command.output
    assert "--file" in of_the_command.output
    assert "--json" in of_the_command.output


def test_p_after_a_command_is_still_not_an_option_of_it(project: Path) -> None:
    typed = runner.invoke(app, ["status", "-p", str(project)])

    assert typed.exit_code == 2
    assert "No such option: -p" in typed.output


# ----- --output ------------------------------------------------------------------------------


def test_output_names_the_file_for_the_answer_and_the_last_line_says_so(
    server: StandIn, project: Path, tmp_path: Path
) -> None:
    server.answer_json(openai_answer("There are two classes."))
    named = tmp_path / "classes.md"

    typed = runner.invoke(
        app, ["-p", "How many classes?", "--output", str(named), "--project", str(project)]
    )

    assert typed.exit_code == 0
    # In a pipe the answer is on standard output as without the option ...
    assert typed.stdout == "There are two classes.\n"
    # ... and in the file.
    assert named.read_text(encoding="utf-8") == "There are two classes.\n"
    kept = typed.stderr.splitlines()[-1]
    assert kept.startswith("Kept as r-")
    assert kept.endswith(f"; the answer alone is in {named}")


def test_with_json_the_named_file_still_holds_the_answer_as_text(
    server: StandIn, project: Path, tmp_path: Path
) -> None:
    server.answer_json(openai_answer("There are two classes."))
    named = tmp_path / "classes.md"

    typed = runner.invoke(
        app,
        ["-p", "How many classes?", "--json", "--output", str(named), "--project", str(project)],
    )

    assert typed.exit_code == 0
    assert json.loads(typed.stdout)["answer"] == "There are two classes."
    assert named.read_text(encoding="utf-8") == "There are two classes.\n"


def test_output_refuses_a_file_that_is_there_unless_force_is_given(
    server: StandIn, project: Path, tmp_path: Path
) -> None:
    server.answer_json(openai_answer("There are two classes."))
    named = tmp_path / "classes.md"
    named.write_text("What was here before.\n", encoding="utf-8")
    words = ["-p", "How many classes?", "--output", str(named), "--project", str(project)]

    refused = runner.invoke(app, words)

    assert refused.exit_code == 1
    assert refused.stdout == ""
    assert refused.stderr == f"Error: {named} already exists; pass --force to replace it\n"
    assert server.requests == []
    assert named.read_text(encoding="utf-8") == "What was here before.\n"

    forced = runner.invoke(app, [*words, "--force"])

    assert forced.exit_code == 0
    assert named.read_text(encoding="utf-8") == "There are two classes.\n"


def test_the_help_of_p_names_output_and_force() -> None:
    of_the_command = runner.invoke(app, ["-p", "--help"])

    assert "--output" in of_the_command.output
    assert "--force" in of_the_command.output
