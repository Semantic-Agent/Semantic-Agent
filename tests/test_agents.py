"""Tests for the agent loop, with a scripted model.

The scripted model (``agents/scripted.py``) replies with what each test
gives it, and writes down everything it was sent. So these tests check the
loop itself, with no real model: which tools a model may use, what it is
told, how a result is checked, and how a run ends and is recorded.
"""

import re
from pathlib import Path

import pytest

from semantic_agent.agents import (
    AGENTS,
    FINISH,
    GIVE_UP,
    Limits,
    Reply,
    Run,
    RunError,
    RunStore,
    briefing,
    instructions_for,
    missing_tools,
    run_agent,
)
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.blocks import BlockStore
from semantic_agent.errors import SemanticAgentError
from semantic_agent.proposals import ProposalStore, propose_add
from semantic_agent.tools import Arguments, Tool, ToolContext, ToolRegistry, default_registry
from semantic_agent.workspace import Workspace, manifest_path, write_manifest

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class ; rdfs:label "Person"@en .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
:writes a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Book .
"""

GOAL = "Which classes are kinds of Book?"

# A correct result for the explorer.
GOOD_ANSWER = {"answer": "Novel is the only kind of Book.", "terms": [NS + "Novel", NS + "Book"]}


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


def explore(workspace: Workspace, model: ScriptedProvider, limits: Limits | None = None) -> Run:
    """Run the explorer on GOAL with a scripted model."""

    return run_agent(AGENTS["explorer"], GOAL, model, default_registry(), workspace, limits=limits)


# ----- a run from start to finish ----------------------------------------------------


def test_a_run_uses_tools_then_finishes(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "book"})),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    run = explore(workspace, model)

    assert run.outcome == "finished"
    assert run.result == GOOD_ANSWER
    assert run.problem == ""
    assert len(run.steps) == 2
    # The tool's answer was sent back to the model, with the id of its call.
    (answer,) = model.sent[1].answers
    assert answer.call_id == "call-1"
    assert answer.ok
    assert f"class  Book  <{NS}Book>" in answer.text
    # The step records the call, its arguments and what came back.
    (call,) = run.steps[0].calls
    assert (call.name, call.arguments["text"], call.ok) == ("search_entities", "book", True)
    assert "Book" in call.answer


def test_the_model_is_told_where_it_is_and_what_to_do(workspace: Workspace) -> None:
    model = ScriptedProvider([calls((FINISH, GOOD_ANSWER))])

    explore(workspace, model)

    assert model.instructions == instructions_for("explorer")
    assert "You cannot change an ontology" in model.instructions  # the base text
    assert "answer a question about the ontologies" in model.instructions  # the explorer's own
    assert "call `finish`, on its own" in model.instructions  # how a run ends
    # The first message: the briefing on the workspace, then the goal.
    first = model.sent[0].text
    assert first.startswith(briefing(workspace))
    assert first.endswith(f"Your task:\n{GOAL}")
    assert "Ontology library" in first


def test_the_model_is_given_only_the_agents_tools(workspace: Workspace) -> None:
    model = ScriptedProvider([calls((FINISH, GOOD_ANSWER))])

    explore(workspace, model)

    names = [tool.name for tool in model.tools]
    assert names == [*AGENTS["explorer"].tools, FINISH, GIVE_UP]
    assert "propose_add" not in names  # the explorer cannot propose changes
    # The arguments of `finish` are the agent's result.
    finish = next(tool for tool in model.tools if tool.name == FINISH)
    assert finish.schema["required"] == ["answer", "terms"]


def test_a_tool_the_agent_may_not_use_does_not_exist_for_it(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."})),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    run = explore(workspace, model)

    (answer,) = model.sent[1].answers
    assert not answer.ok
    assert "there is no tool called 'propose_add'" in answer.text
    assert ProposalStore(workspace.proposals_dir).all() == []  # nothing was proposed
    assert run.outcome == "finished"


def test_a_failed_tool_call_is_sent_back_and_the_run_goes_on(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("describe_entity", {"ontology": "library", "entity": "Poem"})),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    run = explore(workspace, model)

    (answer,) = model.sent[1].answers
    assert not answer.ok
    assert "nothing is called 'Poem'" in answer.text
    assert run.outcome == "finished"


def test_several_calls_in_one_reply_are_answered_together(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(
                ("describe_entity", {"ontology": "library", "entity": "Book"}),
                ("describe_entity", {"ontology": "library", "entity": "Novel"}),
            ),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    explore(workspace, model)

    answers = model.sent[1].answers
    assert [answer.call_id for answer in answers] == ["call-1", "call-2"]
    assert answers[0].text.startswith("class Book")
    assert answers[1].text.startswith("class Novel")


# ----- checking the result -----------------------------------------------------------


def test_a_result_that_fails_its_check_is_sent_back(workspace: Workspace) -> None:
    wrong = {"answer": "Poems are books.", "terms": [NS + "Poem"]}
    model = ScriptedProvider([calls((FINISH, wrong)), calls((FINISH, GOOD_ANSWER))])

    run = explore(workspace, model)

    # The model was told why, as the answer to its finish call.
    (answer,) = model.sent[1].answers
    assert not answer.ok
    assert answer.text.startswith("Your result was not accepted:")
    assert f"not in any ontology of the workspace: {NS}Poem" in answer.text
    # It corrected itself, and the corrected result is the one kept.
    assert run.outcome == "finished"
    assert run.result == GOOD_ANSWER
    assert run.steps[0].calls[0].ok is False


def test_a_result_of_the_wrong_shape_is_sent_back(workspace: Workspace) -> None:
    model = ScriptedProvider([calls((FINISH, {"answer": "Novel."})), calls((FINISH, GOOD_ANSWER))])

    run = explore(workspace, model)

    (answer,) = model.sent[1].answers
    assert "does not have the right shape (terms: Field required)" in answer.text
    assert run.outcome == "finished"


def test_finish_together_with_other_calls_is_too_early(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(
                ("search_entities", {"ontology": "library", "text": "book"}),
                (FINISH, GOOD_ANSWER),
            ),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    run = explore(workspace, model)

    search, finish = model.sent[1].answers
    assert search.ok
    assert not finish.ok
    assert "Call finish on its own" in finish.text
    assert run.outcome == "finished"
    assert len(run.steps) == 2


# ----- other ways a run ends ------------------------------------------------------------


def test_the_agent_may_give_up(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [calls((GIVE_UP, {"reason": "The ontology says nothing about prices."}))]
    )

    run = explore(workspace, model)

    assert run.outcome == "gave up"
    assert run.problem == "The ontology says nothing about prices."
    assert run.result is None


def test_giving_up_without_a_reason_is_sent_back(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls((GIVE_UP, {})),
            calls((GIVE_UP, {"reason": "The ontology says nothing about prices."})),
        ]
    )

    run = explore(workspace, model)

    # The run did not end on the call without a reason: it ended on the one with it.
    assert run.outcome == "gave up"
    assert run.problem == "The ontology says nothing about prices."
    assert len(run.steps) == 2
    # The model was told what was missing, as the answer to its first call.
    (answer,) = model.sent[1].answers
    assert not answer.ok
    assert answer.text.startswith("Your give_up call was not accepted:")
    assert "reason: Field required" in answer.text
    assert run.steps[0].calls[0].ok is False


def test_stopping_without_finish_brings_a_reminder(workspace: Workspace) -> None:
    model = ScriptedProvider([says("Novel is a kind of Book."), calls((FINISH, GOOD_ANSWER))])

    run = explore(workspace, model)

    assert "call finish with your result" in model.sent[1].text
    assert run.outcome == "finished"


def test_a_run_ends_at_its_step_limit(workspace: Workspace) -> None:
    search = calls(("search_entities", {"ontology": "library", "text": "book"}))
    model = ScriptedProvider([search] * 10)

    run = explore(workspace, model, Limits(max_steps=3))

    assert run.outcome == "step limit"
    assert len(run.steps) == 3
    assert run.problem == "the run used all 3 steps"


def test_a_model_that_never_finishes_ends_at_the_step_limit(workspace: Workspace) -> None:
    model = ScriptedProvider([says("Hmm.")] * 10)

    run = explore(workspace, model, Limits(max_steps=4))

    assert run.outcome == "step limit"
    assert len(run.steps) == 4


def test_a_run_ends_at_its_time_limit(workspace: Workspace) -> None:
    model = ScriptedProvider([calls((FINISH, GOOD_ANSWER))])

    run = explore(workspace, model, Limits(max_seconds=0))

    assert run.outcome == "time limit"


class Clock:
    """A clock that a test moves by hand, in place of the loop's own."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """The loop tells the time by this clock: it stands still until a test moves it."""

    a_clock = Clock()
    monkeypatch.setattr("semantic_agent.agents.loop.monotonic", a_clock)
    return a_clock


def test_a_tool_is_not_run_after_the_time_limit(workspace: Workspace, clock: Clock) -> None:
    def a_slow_reply() -> Reply:
        clock.now += 2  # the model took two seconds over this reply
        return calls(("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."}))

    model = ScriptedProvider([a_slow_reply])

    run = run_agent(
        AGENTS["editor"],
        "Add a class Essay.",
        model,
        default_registry(),
        workspace,
        limits=Limits(max_seconds=1),
    )

    # One second was allowed, so the call that arrived after two was not carried out.
    assert run.outcome == "time limit"
    assert ProposalStore(workspace.proposals_dir).all() == []
    (call,) = run.steps[0].calls
    assert (call.ok, call.answer) == (False, "Not run: the time allowed ran out.")


def test_the_tools_of_one_reply_stop_when_the_time_runs_out(
    workspace: Workspace, clock: Clock
) -> None:
    def search_slowly(_context: ToolContext, _arguments: Arguments) -> str:
        clock.now += 2  # the tool took two seconds
        return "nothing found"

    slow = Tool(
        name="search_entities",
        group="test",
        effect="read",
        description="Stands in for a tool that takes a long time.",
        parameters=Arguments,
        handler=search_slowly,
    )
    model = ScriptedProvider([calls(("search_entities", {}), ("search_entities", {}))])

    run = run_agent(
        AGENTS["explorer"],
        GOAL,
        model,
        ToolRegistry([slow]),
        workspace,
        limits=Limits(max_seconds=1),
    )

    # The first call began in time and was carried out; the second was not begun.
    first, second = run.steps[0].calls
    assert (first.ok, first.answer) == (True, "nothing found")
    assert (second.ok, second.answer) == (False, "Not run: the time allowed ran out.")
    assert run.outcome == "time limit"


def _has_a_bug(_context: ToolContext, _arguments: Arguments) -> str:
    """Stands in for a tool with a fault nobody foresaw: not an error meant for the user."""

    raise ZeroDivisionError("a bug nobody foresaw")


def test_a_fault_of_the_program_in_a_tool_does_not_end_the_run(workspace: Workspace) -> None:
    faulty = Tool(
        name="search_entities",
        group="test",
        effect="read",
        description="Stands in for a tool with a bug.",
        parameters=Arguments,
        handler=_has_a_bug,
    )
    model = ScriptedProvider([calls(("search_entities", {})), calls((FINISH, GOOD_ANSWER))])

    run = run_agent(AGENTS["explorer"], GOAL, model, ToolRegistry([faulty]), workspace)

    # The run went on, and the model was told that the tool failed, and that
    # it was not its mistake. It is not given the error's own words.
    assert run.outcome == "finished"
    (call,) = run.steps[0].calls
    assert call.ok is False
    assert "a fault of the program itself (ZeroDivisionError)" in call.answer
    assert "a bug nobody foresaw" not in call.answer
    assert model.sent[1].answers[0].text == call.answer
    # The bug keeps its traceback: it is recorded with the call, in the run's file.
    assert call.fault.startswith("Traceback (most recent call last):")
    assert "ZeroDivisionError: a bug nobody foresaw" in call.fault
    kept = RunStore(workspace.runs_dir).get(run.id)
    assert kept.steps[0].calls[0].fault == call.fault


def test_a_result_handed_in_after_the_time_limit_is_not_taken(
    workspace: Workspace, clock: Clock
) -> None:
    def a_slow_finish() -> Reply:
        clock.now += 2  # the model took two seconds over this reply
        return calls((FINISH, GOOD_ANSWER))

    run = explore(workspace, ScriptedProvider([a_slow_finish]), Limits(max_seconds=1))

    assert run.outcome == "time limit"
    assert run.result is None
    assert run.problem == "the run took more than 1 seconds"


def test_a_conversation_too_long_for_the_model_ends_the_run_and_says_what_helps(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([Reply(text="So far", calls=(), stop="too_long", model="scripted")])

    run = explore(workspace, model)

    # A longer reply would not help, so the run does not say "raise max_tokens".
    assert run.outcome == "too long"
    assert run.problem == (
        "the conversation grew longer than the model can read; give the agent a smaller task"
    )


def test_a_refusal_ends_the_run(workspace: Workspace) -> None:
    model = ScriptedProvider([Reply(text="", calls=(), stop="refused", model="scripted")])

    run = explore(workspace, model)

    assert run.outcome == "refused"


def test_a_model_that_cannot_be_reached_ends_the_run_with_an_error(workspace: Workspace) -> None:
    model = ScriptedProvider([])  # it has nothing to say: like a model that is down

    run = explore(workspace, model)

    assert run.outcome == "error"
    assert "no reply left" in run.problem


def test_a_model_that_fails_in_the_middle_ends_the_run_and_keeps_the_steps(
    workspace: Workspace,
) -> None:
    model = ScriptedProvider([calls(("search_entities", {"ontology": "library", "text": "book"}))])

    run = explore(workspace, model)  # the second reply never comes

    assert run.outcome == "error"
    assert len(run.steps) == 1  # what happened before the failure is kept
    assert RunStore(workspace.runs_dir).get(run.id).outcome == "error"


def test_an_ontology_that_cannot_be_read_ends_the_run_with_an_error(workspace: Workspace) -> None:
    (workspace.root / "library.ttl").write_text("this is not Turtle", encoding="utf-8")

    run = explore(workspace, ScriptedProvider([]))

    assert run.outcome == "error"
    assert "cannot parse" in run.problem


# ----- the record ----------------------------------------------------------------------


def test_a_run_is_kept_as_a_record(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("search_entities", {"ontology": "library", "text": "book"})),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    run = explore(workspace, model)

    kept = RunStore(workspace.runs_dir).get(run.id)
    assert kept == run
    assert kept.id.startswith("r-")
    assert (kept.agent, kept.goal, kept.model) == ("explorer", GOAL, "scripted")
    assert kept.instructions == instructions_for("explorer")
    assert kept.ended_at is not None
    assert RunStore(workspace.runs_dir).all() == [kept]


def test_the_run_store_looks_up_only_what_has_the_form_of_a_run_id(workspace: Workspace) -> None:
    # A file that is no run, outside the folder of the runs.
    store = RunStore(workspace.runs_dir)
    store.folder.mkdir(parents=True)
    secrets = workspace.root / "secrets.json"
    secrets.write_text('{"api_key": "sk-secret-123"}', encoding="utf-8")

    upwards = "../../secrets"  # from the folder of the runs up to that file
    full_path = str(workspace.root / "secrets")
    with_a_nul = "r-x\x00y"  # a character that no file name can hold

    # Each of them is simply not a run: the file is not opened.
    for not_an_id in (upwards, full_path, with_a_nul):
        with pytest.raises(RunError, match="no run"):
            store.get(not_an_id)


def test_a_copy_of_a_run_file_is_not_a_second_run(workspace: Workspace) -> None:
    run = explore(workspace, ScriptedProvider([calls((FINISH, GOOD_ANSWER))]))
    store = RunStore(workspace.runs_dir)

    # A program that keeps two machines the same leaves such a copy behind
    # when a file was changed on both of them.
    original = store.path_of(run.id)
    copy = original.with_name(f"{run.id}.sync-conflict-20261119-101500-ABCDEFG.json")
    copy.write_bytes(original.read_bytes())

    assert [each.id for each in store.all()] == [run.id]


def test_a_run_file_must_hold_the_run_it_is_named_after(workspace: Workspace) -> None:
    run = explore(workspace, ScriptedProvider([calls((FINISH, GOOD_ANSWER))]))
    store = RunStore(workspace.runs_dir)

    # A copy of the file, under a name that looks like the id of another run.
    misnamed = store.path_of("r-0000000000")
    misnamed.write_bytes(store.path_of(run.id).read_bytes())

    with pytest.raises(RunError, match=f"holds the run '{run.id}'"):
        store.get("r-0000000000")
    with pytest.raises(RunError, match=f"holds the run '{run.id}'"):
        store.all()


def test_a_run_file_saved_in_another_encoding_is_reported(workspace: Workspace) -> None:
    run = explore(workspace, ScriptedProvider([calls((FINISH, GOOD_ANSWER))]))
    store = RunStore(workspace.runs_dir)
    # The file is edited by hand, and the editor saves it as Latin-1: the
    # "é" is one byte that is not UTF-8.
    path = store.path_of(run.id)
    text = path.read_text(encoding="utf-8").replace(GOAL, "Quelles classes sont liées ?")
    path.write_bytes(text.encode("latin-1"))

    with pytest.raises(RunError, match=rf"{run.id}\.json: it is not text in UTF-8"):
        store.get(run.id)
    with pytest.raises(RunError, match=rf"{run.id}\.json: it is not text in UTF-8"):
        store.all()


def test_a_wrong_field_in_a_run_file_is_told_in_plain_words(workspace: Workspace) -> None:
    run = explore(workspace, ScriptedProvider([calls((FINISH, GOOD_ANSWER))]))
    store = RunStore(workspace.runs_dir)
    path = store.path_of(run.id)
    path.write_text(
        path.read_text(encoding="utf-8").replace('"kind": "run"', '"kind": "walk"'),
        encoding="utf-8",
    )

    with pytest.raises(RunError) as raised:
        store.get(run.id)

    # One line for the field, and nothing else: no link to the pages of the
    # library that checks the file, and nothing of what the file holds.
    assert str(raised.value) == (
        f"{path} is not a valid run file:\n  kind: Input should be 'run' or 'chat'"
    )


def test_records_made_by_a_run_name_the_run(workspace: Workspace) -> None:
    model = ScriptedProvider(
        [
            calls(("get_block_about", {"ontology": "library", "entity": "Book"})),
            calls((FINISH, GOOD_ANSWER)),
        ]
    )

    run = explore(workspace, model)

    (block,) = BlockStore(workspace.blocks_dir).all()
    assert block.created_by == f"agent explorer, run {run.id}"


# ----- the editor -----------------------------------------------------------------------


def test_the_editor_proposes_and_names_its_proposals(workspace: Workspace) -> None:
    def finish_with_the_real_id() -> Reply:
        # Worked out when its turn comes, after the proposal has been made.
        made = ProposalStore(workspace.proposals_dir).all()[0]
        return calls((FINISH, {"summary": "Added Essay.", "proposals": [made.id]}))

    model = ScriptedProvider(
        [
            calls(("propose_add", {"ontology": "library", "turtle": ":Essay a owl:Class ."})),
            calls((FINISH, {"summary": "Added Essay.", "proposals": ["p-0000000000"]})),
            finish_with_the_real_id,
        ]
    )

    run = run_agent(AGENTS["editor"], "Add a class Essay.", model, default_registry(), workspace)

    # A made-up id is not accepted; the real one is.
    assert "there is no proposal 'p-0000000000'" in model.sent[2].answers[0].text
    assert run.outcome == "finished"
    (proposal,) = ProposalStore(workspace.proposals_dir).all()
    assert proposal.created_by == run.caller
    assert proposal.status == "proposed"  # an agent proposes; a person decides


def test_the_editor_cannot_claim_a_proposal_it_did_not_make(workspace: Workspace) -> None:
    # A proposal made by someone else, before the run.
    earlier = propose_add(workspace, "library", ":Essay a owl:Class .")
    model = ScriptedProvider(
        [calls((FINISH, {"summary": "Added Essay.", "proposals": [earlier.id]}))]
    )

    run = run_agent(
        AGENTS["editor"],
        "Add a class Essay.",
        model,
        default_registry(),
        workspace,
        limits=Limits(max_steps=1),
    )

    assert f"proposal {earlier.id} was not made in this run" in run.steps[0].calls[0].answer
    assert run.outcome == "step limit"


# ----- the catalogue and the context ------------------------------------------------------


def test_agents_whose_tools_are_not_built_say_so() -> None:
    registry = default_registry()

    assert missing_tools(AGENTS["explorer"], registry) == []
    assert missing_tools(AGENTS["editor"], registry) == []
    assert missing_tools(AGENTS["matcher"], registry) == []
    # (The placer's tools are all built; the agent itself is not written
    # yet, and cannot be run: test_candidate_superclasses.py.)
    assert missing_tools(AGENTS["placer"], registry) == []
    assert "instantiate" in missing_tools(AGENTS["builder"], registry)
    assert "query_source" in missing_tools(AGENTS["querent"], registry)


def test_every_agent_has_instructions() -> None:
    for name in AGENTS:
        assert instructions_for(name)  # raises if prompts/<name>.md is missing
    # The agents that can run have full instructions.
    for name in ("explorer", "editor", "matcher"):
        assert len(instructions_for(name)) > 1500


def tools_named_in(text: str) -> set[str]:
    """Return the names of the tools that ``text`` mentions, as whole words."""

    every_tool = [tool.name for tool in default_registry().all()]
    return {name for name in every_tool if re.search(rf"\b{name}\b", text)}


# What an agent is told about and does not have. The text every agent reads
# (prompts/base.md) says that long-term memory "is asked with query_memory",
# and these three do not have that tool. It is known and left as it is: the
# matcher reads the same text, and what the matcher is told is not changed.
TOLD_ABOUT_AND_NOT_ITS_OWN = {
    "placer": {"query_memory"},
    "builder": {"query_memory"},
    "querent": {"query_memory"},
}


def test_an_agent_is_only_told_about_tools_it_has() -> None:
    # Every agent, as it is told in a run. The assistant has no run: it works
    # in a chat and in the -p mode, which end differently.
    told = [(name, instructions_for(name)) for name in AGENTS if name != "assistant"]
    told.append(("assistant", instructions_for("assistant", ending="chat")))
    told.append(("assistant", instructions_for("assistant", ending="p-mode")))

    for name, instructions in told:
        not_its_own = tools_named_in(instructions) - set(AGENTS[name].tools)
        known = TOLD_ABOUT_AND_NOT_ITS_OWN.get(name, set())
        # (If a known case is put right, this fails too: take it off the list.)
        assert not_its_own == known, (
            f"{name}: told about {sorted(not_its_own)}, known are {sorted(known)}"
        )


def test_what_an_agent_is_told_fits_what_it_can_do() -> None:
    # The explorer only reads: it is not told that it can write or propose.
    assert "You can make proposals" not in instructions_for("explorer")
    # It reads of a class's superclasses and subclasses, in those words.
    assert "its superclasses" in instructions_for("explorer")
    assert "parents" not in instructions_for("explorer")
    # The agents that have write_block are still told how to use it.
    assert "say which things it is about" in instructions_for("assistant", ending="chat")
    assert "say which things it is about" in instructions_for("editor")


def test_no_agent_is_told_to_begin_by_listing_the_ontologies() -> None:
    # The briefing names every ontology, so that step would be wasted.
    for name in ("assistant", "explorer", "editor", "matcher"):
        assert "Start with list_ontologies" not in instructions_for(name)


def test_the_briefing_includes_the_users_notes(workspace: Workspace) -> None:
    (workspace.root / "AGENTS.md").write_text("Answer in Chinese.\n", encoding="utf-8")

    text = briefing(workspace)

    assert text.startswith("Notes from the user, for this workspace:\nAnswer in Chinese.")


def test_the_briefing_has_the_notes_for_all_work_first(
    workspace: Workspace, system_home: Path
) -> None:
    (system_home / "AGENTS.md").write_text("Call me Ann.\n", encoding="utf-8")
    (workspace.root / "AGENTS.md").write_text("Answer in Chinese.\n", encoding="utf-8")

    text = briefing(workspace)

    assert text.startswith(
        "Notes from the user, for all their work:\nCall me Ann.\n\n"
        "Notes from the user, for this workspace:\nAnswer in Chinese."
    )


def test_a_project_without_the_system_workspace_gets_only_its_own_notes(
    workspace: Workspace, system_home: Path
) -> None:
    (system_home / "AGENTS.md").write_text("Call me Ann.\n", encoding="utf-8")
    (workspace.root / "AGENTS.md").write_text("Answer in Chinese.\n", encoding="utf-8")
    with manifest_path(workspace.root).open("a", encoding="utf-8") as manifest:
        manifest.write("\n[system]\nsystem_workspace = false\n")

    text = briefing(Workspace.load(workspace.root))

    assert text.startswith("Notes from the user, for this workspace:\nAnswer in Chinese.")
    assert "Call me Ann." not in text


def test_notes_saved_in_another_encoding_are_reported(workspace: Workspace) -> None:
    # An editor saved the notes as Latin-1: the "é" is one byte that is not UTF-8.
    (workspace.root / "AGENTS.md").write_bytes("Réponds en français.\n".encode("latin-1"))

    with pytest.raises(SemanticAgentError, match=r"AGENTS\.md: it is not text in UTF-8"):
        briefing(workspace)


def test_notes_that_cannot_be_read_end_the_run_with_an_error(workspace: Workspace) -> None:
    (workspace.root / "AGENTS.md").write_bytes("Réponds en français.\n".encode("latin-1"))

    run = explore(workspace, ScriptedProvider([]))

    assert run.outcome == "error"
    assert "AGENTS.md: it is not text in UTF-8" in run.problem
    # The record on disk says so too: it is not left at "running".
    assert RunStore(workspace.runs_dir).get(run.id).outcome == "error"


def test_notes_md_is_no_longer_read(workspace: Workspace) -> None:
    # The notes file was called NOTES.md before; only AGENTS.md counts now.
    (workspace.root / "NOTES.md").write_text("Answer in Chinese.\n", encoding="utf-8")

    assert "Notes from the user" not in briefing(workspace)


def test_the_briefing_shows_the_whole_class_hierarchy_when_it_fits(tmp_path: Path) -> None:
    # Like CIDOC-CRM: one class at the top, and many properties.
    lines = [
        "@prefix : <http://example.org/crm#> .",
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
        ":Entity a owl:Class .",
        ":Thing a owl:Class ; rdfs:subClassOf :Entity .",
        ":Object a owl:Class ; rdfs:subClassOf :Thing .",
        ":Event a owl:Class ; rdfs:subClassOf :Entity .",
    ]
    for number in range(12):
        lines.append(f":p{number} a owl:ObjectProperty ; rdfs:domain :Event ; rdfs:range :Thing .")
    (tmp_path / "crm.ttl").write_text("\n".join(lines), encoding="utf-8")
    manifest = '[ontologies.crm]\nsource = "crm.ttl"\n'
    write_manifest(tmp_path, manifest)

    text = briefing(Workspace.load(tmp_path))

    assert "  class hierarchy (complete; a class is indented under its parent):" in text
    assert "    Entity\n      Event\n      Thing\n        Object\n" in text
    assert "12 properties link classes; describe_entity on a class lists" in text

    # The manifest sets how much of the hierarchy is shown up front.
    write_manifest(tmp_path, manifest + "\n[agents]\noutline_classes = 3\n")
    cut = briefing(Workspace.load(tmp_path))
    assert "class hierarchy (the first 2 of 3 levels, 3 of 4 classes; class_tree shows" in cut
    assert "      Thing  (1 below it, not shown)" in cut

    write_manifest(tmp_path, manifest + "\n[agents]\noutline_classes = 0\n")
    assert "class hierarchy" not in briefing(Workspace.load(tmp_path))


def test_long_notes_are_cut_in_the_briefing(workspace: Workspace) -> None:
    (workspace.root / "AGENTS.md").write_text("word " * 5000, encoding="utf-8")

    text = briefing(workspace)

    assert "(The notes go on; AGENTS.md is cut here.)" in text
    assert len(text) < 6000


def test_the_briefing_outlines_each_ontology(workspace: Workspace) -> None:
    text = briefing(workspace)

    assert "Ontology library" in text
    assert "4 classes, 1 properties, 0 individuals" in text
    assert "    Book\n      Novel\n    Person\n      Author" in text
    assert "properties: writes (domain Author, range Book)" in text
    assert "Short-term memory: 0 blocks" in text


# ----- a specialist cannot ask the user ----------------------------------------------------


def _decides(context: ToolContext, arguments: Arguments) -> str:
    return "decided"


def test_a_specialist_is_not_let_run_a_tool_that_decides(workspace: Workspace) -> None:
    # A made-up tool that decides, as accepting a proposal does. Nobody can
    # be asked during a run, so the run is treated like the -p mode.
    decides = Tool(
        name="search_entities",  # under a name the explorer has
        group="test",
        effect="decide",
        description="Stands in for a tool that decides.",
        parameters=Arguments,
        handler=_decides,
        command="proposal accept",
    )
    model = ScriptedProvider([calls(("search_entities", {})), calls((FINISH, GOOD_ANSWER))])

    run = run_agent(AGENTS["explorer"], GOAL, model, ToolRegistry([decides]), workspace)

    (call,) = run.steps[0].calls
    assert call.ok is False
    assert call.answer == (
        "search_entities is not run here: user is not in the loop to authorize. "
        "User can do it with 'semantic-agent proposal accept'"
    )
