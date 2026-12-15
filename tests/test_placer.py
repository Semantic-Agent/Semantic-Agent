"""Tests for the ``placer``: the agent that finds where a new concept belongs.

It looks whether the ontology has the concept, asks for candidate
superclasses by words, reads the classes, and proposes the new class under
its superclasses. These tests go through what it is and what it is told, a
run with a scripted model, and what the program checks before it accepts a
result. The last part is the second opinion: the placer may ask a judge
what the new concept is to a class it cannot decide, a limited number of
times. ``subsumption judge NAME --new LABEL Y`` asks the same for a person.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent import prompts
from semantic_agent.agents import AGENTS, Limits, missing_tools, run_agent
from semantic_agent.agents.catalog import Agent, NotBuilt, is_built
from semantic_agent.agents.context import instructions_for
from semantic_agent.agents.describe import outcome_as_lines
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.provider import Reply
from semantic_agent.agents.record import Run
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.cli import app
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.proposals import Proposal, ProposalStore, propose_add
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

FINISH = "finish"

PERIODS = "http://example.org/periods#"
THESAURUS = "http://example.org/thesaurus/"

# A small ontology of periods, in OWL.
PERIODS_TTL = """\
@prefix : <http://example.org/periods#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Period a owl:Class .
:Copper_age a owl:Class ; rdfs:subClassOf :Period ; rdfs:label "Copper age"@en .
:Late_Copper_age a owl:Class ; rdfs:subClassOf :Copper_age .
:Bronze_age a owl:Class ; rdfs:subClassOf :Period .
:follows a owl:ObjectProperty .
"""

# The same in SKOS: concepts, and skos:broader for the hierarchy.
THESAURUS_TTL = """\
@prefix : <http://example.org/thesaurus/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

:scheme a skos:ConceptScheme .
:_01 a skos:Concept ; skos:prefLabel "Periods"@en .
:_02 a skos:Concept ; skos:prefLabel "Copper age"@en ; skos:broader :_01 .
"""

GOAL = "Place 'Early Copper Age' in periods. Definition: the first part of the Copper Age."

# What a model writes to add the new class below Copper_age, in each vocabulary.
AS_OWL = """\
:Early_Copper_Age a owl:Class ;
    rdfs:label "Early Copper Age"@en ;
    rdfs:comment "The first part of the Copper Age."@en ;
    rdfs:subClassOf :Copper_age .
"""
AS_SKOS = """\
:Early_Copper_Age a skos:Concept ;
    skos:prefLabel "Early Copper Age"@en ;
    skos:definition "The first part of the Copper Age."@en ;
    skos:broader :_02 .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project with the two ontologies, ``periods`` and ``thesaurus``."""

    (tmp_path / "periods.ttl").write_text(PERIODS_TTL, encoding="utf-8")
    (tmp_path / "thesaurus.ttl").write_text(THESAURUS_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.periods]\nsource = "periods.ttl"\n\n'
        '[ontologies.thesaurus]\nsource = "thesaurus.ttl"\n',
    )
    return Workspace.load(tmp_path)


def the_proposals(workspace: Workspace) -> list[Proposal]:
    """The proposals the project keeps, the oldest first."""

    return ProposalStore(workspace.proposals_dir).all()


def a_run_that_places(
    workspace: Workspace,
    ontology: str = "periods",
    turtle: str = AS_OWL,
    *,
    before: tuple[Reply, ...] = (),
    result: dict[str, object] | None = None,
    **fields: object,
) -> tuple[Run, ScriptedProvider]:
    """Run the placer: it proposes the new class, and hands in a result.

    ``before`` are replies of the model that come first. The fields of the
    result are given by name, or together as ``result``; its proposal is
    filled in with the id of the one the run made.
    """

    handed_in = {**(result or {}), **fields}

    def finish_with_the_real_id() -> Reply:
        made = the_proposals(workspace)[-1]
        return calls((FINISH, {"summary": "Below Copper age.", "proposal": made.id, **handed_in}))

    propose = calls(
        ("propose_add", {"ontology": ontology, "turtle": turtle, "note": "A part of it."})
    )
    model = ScriptedProvider([*before, propose, finish_with_the_real_id])
    return run_agent(AGENTS["placer"], GOAL, model, default_registry(), workspace), model


def a_run_that_hands_in(workspace: Workspace, **result: object) -> Run:
    """Run the placer for one step, in which it hands in ``result`` and nothing else."""

    model = ScriptedProvider([calls((FINISH, {"summary": "Placed.", **result}))])
    return run_agent(
        AGENTS["placer"], GOAL, model, default_registry(), workspace, limits=Limits(max_steps=1)
    )


def sent_back(run: Run) -> str:
    """What the model was told about the result it handed in at its last step."""

    return run.steps[-1].calls[0].answer


# ----- what the placer is ----------------------------------------------------------------


def test_the_placer_is_ready_and_every_tool_it_names_is_built() -> None:
    placer = AGENTS["placer"]

    assert missing_tools(placer, default_registry()) == []
    assert is_built(placer)
    assert placer.tools == (
        # Looking, candidates, a second opinion, subsumption, and the proposal.
        *("list_ontologies", "class_tree", "search_entities", "describe_entity"),
        *("get_block_about", "show_block"),
        "find_candidate_superclasses",
        "judge_new_concept",
        "judge_subsumption",
        *("propose_add", "show_proposal"),
    )
    listed = runner.invoke(app, ["agent", "list"]).output.splitlines()
    assert "  ready  " in next(line for line in listed if line.startswith("placer"))


def test_the_placer_is_told_how_to_place_a_concept() -> None:
    text = (Path(prompts.__file__).parent / "placer.md").read_text(encoding="utf-8")
    told = instructions_for("placer")

    assert text in told
    assert text.startswith("Your task: find where a new concept belongs in an ontology")
    # The steps, in the terms of ontology engineering.
    for words in (
        "First see whether the ontology has the concept already",
        "find_candidate_superclasses gives the classes that may be its superclasses",
        "walk down the hierarchy",
        "every instance\n  of the concept is an instance of that class",
        "Go as far down as is true",
        "judge_new_concept",
        "Write the new class as the ontology writes its own",
        "Make one proposal with propose_add",
        "Do not move them",
    ):
        assert words in text, words
    assert "a kind of" not in text


def test_an_agent_that_is_not_written_yet_cannot_be_run(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An agent whose tools are all there, and which hands in nothing of its
    # own yet: the catalogue has none such today, so one is made up.
    sketch = Agent(
        name="sketch",
        description="Not written yet.",
        tools=("list_ontologies",),
        result=NotBuilt,
        check=lambda _context, _run, _result: "not built",
    )
    monkeypatch.setitem(AGENTS, "sketch", sketch)

    listed = runner.invoke(app, ["agent", "list"]).output.splitlines()
    run = runner.invoke(app, ["agent", "run", "sketch", "Do it.", "--project", str(workspace.root)])

    assert not is_built(sketch)
    assert "  not built yet  " in next(line for line in listed if line.startswith("sketch"))
    assert run.exit_code == 1
    assert run.output.strip() == (
        "Error: agent 'sketch' cannot run yet. It is not built yet: its tools are there; what "
        "it hands in, and the check of that, are not written."
    )


# ----- a run -----------------------------------------------------------------------------


def test_a_run_places_a_concept_below_its_superclass(workspace: Workspace) -> None:
    look = calls(
        ("find_candidate_superclasses", {"ontology": "periods", "labels": ["Early Copper Age"]})
    )

    run, model = a_run_that_places(
        workspace,
        before=(look,),
        superclasses=[PERIODS + "Copper_age"],
        subclasses=[PERIODS + "Late_Copper_age"],
    )

    (proposal,) = the_proposals(workspace)
    assert run.outcome == "finished"
    assert run.result == {
        "summary": "Below Copper age.",
        "proposal": proposal.id,
        "superclasses": [PERIODS + "Copper_age"],
        "subclasses": [PERIODS + "Late_Copper_age"],
        "already_there": "",
    }
    # The candidates it was shown: the sibling speaks for the superclass.
    candidates = model.sent[1].answers[0].text.splitlines()
    assert candidates[1].endswith(
        "class Copper_age  shares words itself; 1 subclass shares words: Late_Copper_age"
    )
    # The proposal is the run's, adds the class, and waits for a person.
    assert (proposal.kind, proposal.status, proposal.created_by) == (
        "add",
        "proposed",
        run.caller,
    )
    assert ":Early_Copper_Age a owl:Class" in proposal.additions
    assert "rdfs:subClassOf :Copper_age" in proposal.additions
    # No class that exists is changed: the class named as belonging below
    # the new one is in the result only.
    assert "Late_Copper_age" not in proposal.additions


def test_in_a_skos_vocabulary_the_concept_is_placed_with_skos_broader(
    workspace: Workspace,
) -> None:
    run, _model = a_run_that_places(
        workspace, "thesaurus", AS_SKOS, superclasses=[THESAURUS + "_02"]
    )

    (proposal,) = the_proposals(workspace)
    assert run.outcome == "finished"
    assert "skos:broader :_02" in proposal.additions


def test_a_concept_the_ontology_has_already_is_named_and_nothing_is_proposed(
    workspace: Workspace,
) -> None:
    run = a_run_that_hands_in(workspace, already_there=PERIODS + "Copper_age")

    assert run.outcome == "finished"
    assert run.result is not None
    assert run.result["already_there"] == PERIODS + "Copper_age"
    assert the_proposals(workspace) == []


# ----- what the program checks -----------------------------------------------------------


def test_a_result_without_a_proposal_is_not_accepted(workspace: Workspace) -> None:
    run = a_run_that_hands_in(workspace, superclasses=[PERIODS + "Copper_age"])

    assert run.outcome == "step limit"
    assert sent_back(run).endswith(
        "you named no proposal; make one with propose_add and name its id, name the class "
        "that means the same as `already_there`, or call give_up"
    )


def test_the_placer_cannot_claim_a_proposal_it_did_not_make(workspace: Workspace) -> None:
    earlier = propose_add(workspace, "periods", AS_OWL, created_by="ann")

    not_its_own = a_run_that_hands_in(
        workspace, proposal=earlier.id, superclasses=[PERIODS + "Copper_age"]
    )
    not_there = a_run_that_hands_in(
        workspace, proposal="p-0000000000", superclasses=[PERIODS + "Copper_age"]
    )

    assert f"proposal {earlier.id} was not made in this run" in sent_back(not_its_own)
    assert "there is no proposal 'p-0000000000'" in sent_back(not_there)


@pytest.mark.parametrize(
    ("result", "refusal"),
    [
        pytest.param(
            {"superclasses": []},
            "you named no superclass; name the classes you put the concept under",
            id="no superclass",
        ),
        pytest.param(
            {"superclasses": ["Copper_age"]},
            "'Copper_age' is not a class of 'periods'. Name full IRIs exactly as the tools "
            "show them",
            id="a name that is no IRI",
        ),
        pytest.param(
            {"superclasses": [PERIODS + "Copper_age"], "subclasses": [PERIODS + "follows"]},
            f"'{PERIODS}follows' is not a class of 'periods'.",
            id="a property named as a subclass",
        ),
        pytest.param(
            {"superclasses": [PERIODS + "Bronze_age"]},
            f"does not put the new class below {PERIODS}Bronze_age: name as `superclasses` "
            "the classes the proposal states, or make the proposal again",
            id="a superclass the proposal does not state",
        ),
    ],
)
def test_what_the_result_names_has_to_be_what_the_proposal_states(
    workspace: Workspace, result: dict[str, object], refusal: str
) -> None:
    run, _model = a_run_that_places(workspace, result=result)

    # The result is sent back with what is wrong, and the run has no reply left.
    assert run.outcome != "finished"
    assert refusal in run.steps[1].calls[0].answer


def test_a_proposal_that_places_nothing_is_not_accepted(workspace: Workspace) -> None:
    # A new class that is put below nothing; and two new classes at once.
    only_a_label = ':Early_Copper_Age a owl:Class ; rdfs:label "Early Copper Age"@en .\n'
    two_classes = AS_OWL + ":Final_Copper_Age a owl:Class ; rdfs:subClassOf :Copper_age .\n"

    nothing_new, _ = a_run_that_places(
        workspace, turtle=only_a_label, superclasses=[PERIODS + "Copper_age"]
    )
    two, _ = a_run_that_places(workspace, turtle=two_classes, superclasses=[PERIODS + "Copper_age"])

    assert "puts no new class below another" in nothing_new.steps[1].calls[0].answer
    assert "adds 2 new classes below others; place one concept in one proposal" in (
        two.steps[1].calls[0].answer
    )


def test_a_proposal_that_changes_a_class_the_ontology_has_is_not_accepted(
    workspace: Workspace,
) -> None:
    # The new class, and with it a class of the ontology moved below it.
    moves_a_class = AS_OWL + ":Late_Copper_age rdfs:subClassOf :Early_Copper_Age .\n"

    run, _model = a_run_that_places(
        workspace, turtle=moves_a_class, superclasses=[PERIODS + "Copper_age"]
    )

    assert run.outcome != "finished"
    assert (
        run.steps[1]
        .calls[0]
        .answer.endswith(
            f"also states something about {PERIODS}Late_Copper_age, which the ontology has. A "
            "placement adds the new class and changes nothing that exists: name a class that "
            "may belong below the new one as `subclasses`, and make the proposal again"
        )
    )


def test_a_class_that_is_there_already_and_a_proposal_do_not_go_together(
    workspace: Workspace,
) -> None:
    both, _ = a_run_that_places(
        workspace, superclasses=[PERIODS + "Copper_age"], already_there=PERIODS + "Copper_age"
    )
    no_class = a_run_that_hands_in(workspace, already_there=PERIODS + "Iron_age")

    assert "you named a proposal and a class that is there already" in (
        both.steps[1].calls[0].answer
    )
    assert f"'{PERIODS}Iron_age' is not a class of any ontology of the workspace" in sent_back(
        no_class
    )


# ----- the second opinion ----------------------------------------------------------------


def judged(relation: str, reason: str = "Read both.", *, sure: bool = True) -> Reply:
    """One reply of the scripted judge: a call of the tool ``answer``."""

    return calls(
        (
            ANSWER,
            {
                "relation": relation,
                "sure": sure,
                "confidence": 0.9 if sure else 0.4,
                "reason": reason,
            },
        )
    )


def the_judge_answers(monkeypatch: pytest.MonkeyPatch, *replies: Reply) -> ScriptedProvider:
    """Let the judge be a scripted model that gives these replies."""

    judge = ScriptedProvider(list(replies))
    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for", lambda _config, *, report: judge
    )
    return judge


ASK = (
    "judge_new_concept",
    {
        "ontology": "periods",
        "label": "Early Copper Age",
        "definition": "The first part of the Copper Age.",
        "candidates": ["Copper_age", "Bronze_age"],
        "doubt": "Both are ages of metal, and the label names copper only.",
    },
)


def test_the_placer_asks_what_the_concept_is_to_two_classes(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = the_judge_answers(
        monkeypatch, judged("subclass", "It is a part of it."), judged("neither", "Another age.")
    )

    run, model = a_run_that_places(
        workspace, before=(calls(ASK),), superclasses=[PERIODS + "Copper_age"]
    )

    copper, bronze = JudgmentStore(workspace.judgments_dir).all()
    # The placer is given the answers, and how many questions it has left.
    assert model.sent[1].answers[0].text.splitlines() == [
        "periods: 2 questions answered; 0 answers were kept already",
        'new concept "Early Copper Age": subclass of Copper_age  sure  '
        f'"It is a part of it."  ({copper.id})',
        'new concept "Early Copper Age": neither subclass nor superclass of Bronze_age  sure  '
        f'"Another age."  ({bronze.id})',
        "18 of 20 questions are left in this run.",
    ]
    # Each class was one request. The judge was shown the new concept with
    # its label and its definition, and the class in full.
    assert len(judge.sent) == 2
    question = judge.sent[0].text
    assert question.startswith(
        "THE FIRST CLASS\n"
        "A new concept, which the ontology does not have yet.\n"
        "label: Early Copper Age\n"
        "definition: The first part of the Copper Age.\n"
        "\n"
        "THE SECOND CLASS\n"
    )
    assert "Copper_age" in question
    # What the judge is told is the text of a judgment of two classes.
    assert judge.instructions == prompts.read_prompt("judge-subclass")
    # A judgment says who asked, what the doubt was, and which class it is about.
    assert (copper.asked_by, copper.about) == (run.caller, [PERIODS + "Copper_age"])
    assert copper.doubt == "Both are ages of metal, and the label names copper only."
    # What the program counted is kept in the run's record, and shown after the result.
    assert run.outcome == "finished"
    assert run.notes == ["Second opinions: 2 of 20 questions asked."]
    assert "Second opinions: 2 of 20 questions asked." in outcome_as_lines(run, "...")


def test_a_question_without_a_doubt_is_not_asked(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = the_judge_answers(monkeypatch)
    without = (ASK[0], {**ASK[1], "doubt": " "})

    run, model = a_run_that_places(
        workspace, before=(calls(without),), superclasses=[PERIODS + "Copper_age"]
    )

    assert model.sent[1].answers[0].text == (
        "the question has no doubt: say in one sentence what you read about these classes "
        "and what keeps you from deciding. If nothing does, decide by yourself"
    )
    assert judge.sent == []
    assert run.notes == ["Second opinions: 0 of 20 questions asked."]


def test_the_allowance_of_a_run_holds_and_a_kept_answer_costs_nothing(
    tmp_path: Path, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(
        workspace.root,
        '[ontologies.periods]\nsource = "periods.ttl"\n\n[agents]\nmax_questions = 2\n',
    )
    workspace = Workspace.load(workspace.root)
    judge = the_judge_answers(monkeypatch, judged("subclass"), judged("neither"))
    one_more = (ASK[0], {**ASK[1], "candidates": ["Period"]})

    # Two questions, the same two again, and then a third.
    run, model = a_run_that_places(
        workspace,
        before=(calls(ASK), calls(ASK), calls(one_more)),
        superclasses=[PERIODS + "Copper_age"],
    )

    first, again, refused = (model.sent[step].answers[0].text for step in (1, 2, 3))
    assert first.splitlines()[-1] == "0 of 2 questions are left in this run."
    # Asked again, the answers come from what is kept: nothing is sent.
    assert again.splitlines()[0] == "periods: 2 questions answered; 2 answers were kept already"
    assert len(judge.sent) == 2
    # A new question is refused, and the placer is told what to do instead.
    assert refused == (
        "the 2 questions of this run are used up (max_questions in the settings). Decide by "
        "yourself: choose the superclass you are surest of, and say in your summary what you "
        "were not sure of"
    )
    assert run.outcome == "finished"
    assert run.notes == ["Second opinions: 2 of 2 questions asked."]


def call_as_the_assistant(workspace: Workspace, **arguments: object) -> ToolResult:
    """Call ``judge_new_concept`` as a model does, outside a run."""

    context = ToolContext(workspace=workspace, caller="assistant")
    return default_registry().run(context, "judge_new_concept", {**ASK[1], **arguments})


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        pytest.param({"label": "..."}, "'...' has no word: give the label of the new concept"),
        pytest.param(
            {"candidates": []},
            "one call names 1 to 5 classes, and this one has 0: a second opinion is for the "
            "few classes you cannot decide by yourself",
        ),
        pytest.param(
            {"candidates": ["Period"] * 6},
            "one call names 1 to 5 classes, and this one has 6: a second opinion is for the "
            "few classes you cannot decide by yourself",
        ),
        pytest.param(
            {"candidates": ["follows"]},
            "'follows' is not a class of 'periods': subsumption is asked about two classes",
        ),
    ],
)
def test_what_cannot_be_asked_is_refused_before_anything_is_sent(
    workspace: Workspace,
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
    refusal: str,
) -> None:
    judge = the_judge_answers(monkeypatch)

    result = call_as_the_assistant(workspace, **arguments)

    assert not result.ok
    assert result.text == refusal
    assert judge.sent == []


def test_an_agent_cannot_choose_the_model_the_effort_or_to_ask_anew(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = the_judge_answers(monkeypatch)
    tool = default_registry().find("judge_new_concept")
    assert tool is not None

    # A model is shown five arguments, and a person eight.
    assert list(tool.schema()["properties"]) == [
        "ontology",
        "label",
        "definition",
        "candidates",
        "doubt",
    ]
    assert tool.only_for_a_person() == ("model", "effort", "anew")
    for name, value in (("model", "claude"), ("effort", "max"), ("anew", True)):
        result = call_as_the_assistant(workspace, **{name: value})
        assert not result.ok
        assert f"'{name}' of 'judge_new_concept' is an argument for a person only" in result.text
    assert judge.sent == []


def test_the_tool_has_its_command_and_its_place() -> None:
    tool = default_registry().find("judge_new_concept")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == (
        "ontology",
        "write",
        "subsumption judge --new",
    )
    # Free in every mode: a specialist's run has nobody to ask.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it too. Another chat program is not offered it.
    assert "judge_new_concept" in AGENTS["assistant"].tools
    assert "judge_new_concept" in NOT_OFFERED
    # The matcher is as it was.
    assert "judge_new_concept" not in AGENTS["matcher"].tools


# ----- the command -----------------------------------------------------------------------


def judge_command(workspace: Workspace, *words: str) -> tuple[int, list[str]]:
    """Run ``semantic-agent subsumption judge periods WORDS``; return status and lines."""

    result = runner.invoke(
        app, ["subsumption", "judge", "periods", *words, "--project", str(workspace.root)]
    )
    return result.exit_code, result.output.splitlines()


def test_a_person_asks_about_a_new_concept_with_new(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = the_judge_answers(monkeypatch, judged("subclass", "It is a part of it."))

    status, lines = judge_command(
        workspace, "--new", "Early Copper Age", "--definition", "The first part.", "Copper_age"
    )
    _, again = judge_command(
        workspace, "--new", "Early Copper Age", "--definition", "The first part.", "Copper_age"
    )

    (judgment,) = JudgmentStore(workspace.judgments_dir).all()
    assert status == 0
    assert lines == [
        "Judging with model 'claude' (claude-opus-5-5, at Anthropic): 1 question.",
        "periods: 1 question answered; 0 answers were kept already",
        'new concept "Early Copper Age": subclass of Copper_age  sure  '
        f'"It is a part of it."  ({judgment.id})',
    ]
    # A person needs no doubt and has no allowance: no line about what is left.
    assert judgment.doubt == ""
    assert "definition: The first part." in judge.sent[0].text
    # The answer is kept: asked again, nothing is sent.
    assert again[1] == "periods: 1 question answered; 1 answer was kept already"
    assert len(judge.sent) == 1


def test_without_new_the_command_asks_about_two_classes_as_before(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = the_judge_answers(monkeypatch)

    stated = judge_command(workspace, "Late_Copper_age", "Period")
    one_class = judge_command(workspace, "Copper_age")
    a_definition = judge_command(workspace, "Copper_age", "Period", "--definition", "A text.")

    assert stated == (
        0,
        ["class Late_Copper_age: subclass of Period  stated in the ontology, through Copper_age"],
    )
    assert one_class == (
        1,
        [
            "Error: name two classes: subsumption judge NAME X Y. 1 was named. For a new "
            "concept, which the ontology does not have yet, name it with --new LABEL"
        ],
    )
    assert a_definition == (
        1,
        ["Error: --definition is for a new concept: use it with --new LABEL"],
    )
    assert judge.sent == []


# ----- in a chat, and the debug log ------------------------------------------------------


def test_the_command_can_be_typed_after_a_slash_in_a_chat(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    the_judge_answers(monkeypatch, judged("subclass", "It is a part of it."))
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

    chat.handle('/subsumption judge periods --new "Early Copper Age" Copper_age')

    assert 'new concept "Early Copper Age": subclass of Copper_age  sure  ' in "\n".join(shown)


def test_the_debug_log_says_what_was_asked_and_not_what_was_answered(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_judge_answers(monkeypatch, judged("subclass", "It is a part of it."))

    runner.invoke(
        app,
        [
            *("--debug", "subsumption", "judge", "periods"),
            *("--new", "Early Copper Age", "Copper_age"),
            *("--project", str(workspace.root)),
        ],
    )

    (judgment,) = JudgmentStore(workspace.judgments_dir).all()
    (log,) = (workspace.root / ".semantic-space" / "cache" / "logs").glob("*.log")
    text = log.read_text(encoding="utf-8")
    # One line for the call: who asked, how many classes, where the answers came from.
    lines = [line for line in text.splitlines() if "a new concept judged for" in line]
    assert len(lines) == 1
    assert lines[0].endswith(
        "a new concept judged for User against 1 class(es) of 'periods': 1 new judgment(s), "
        f"0 kept already, with the model 'claude' ({judgment.id})"
    )
    assert "It is a part of it." not in text
