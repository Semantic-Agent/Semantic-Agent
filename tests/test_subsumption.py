"""Tests for subsumption: ``subsumption judge NAME X Y`` and the tool ``judge_subsumption``.

The question is what one class of an ontology is to another: subclass,
superclass, equivalent, or neither. What the ontology states is answered
from it; anything else is put to a model, and the answer is kept. A scripted
model stands in for a real one.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, missing_tools
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.cli import app
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.prompts import read_prompt
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/cmt#"

# One small ontology:
#
#     Person
#       Author              "Somebody who writes a paper."
#         Senior_author
#       Co_author           (not stated to be an Author)
#       Reviewer
#     Document              disjoint with Person
#       Paper
#     Writer                equivalent to Author
#     writes                a property
#     ann                   an individual
CMT_TTL = """\
@prefix : <http://example.org/cmt#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person ;
    skos:definition "Somebody who writes a paper."@en .
:Senior_author a owl:Class ; rdfs:subClassOf :Author .
:Co_author a owl:Class ; rdfs:subClassOf :Person .
:Reviewer a owl:Class ; rdfs:subClassOf :Person .
:Document a owl:Class ; owl:disjointWith :Person .
:Paper a owl:Class ; rdfs:subClassOf :Document .
:Writer a owl:Class ; owl:equivalentClass :Author .
:writes a owl:ObjectProperty .
:ann a owl:NamedIndividual , :Author .
"""

FIRST_LINE = "Judging with model 'claude' (claude-opus-5-5, at Anthropic): "


def answer(relation: str, reason: str, *, sure: bool = True) -> object:
    """One reply of the scripted model: a call of the tool ``answer``."""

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


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the one ontology, ``cmt``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.cmt]\nsource = "cmt.ttl"\n')
    return tmp_path


def the_model_is(monkeypatch: pytest.MonkeyPatch, replies: list[object]) -> ScriptedProvider:
    """Let the tool reach a scripted model in place of a real one, and return it."""

    model = ScriptedProvider(list(replies))  # type: ignore[arg-type]
    made_with: list[object] = []

    def make(config: object, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return model

    monkeypatch.setattr("semantic_agent.agents.providers.provider_for", make)
    model.made_with = made_with  # type: ignore[attr-defined]
    return model


def subsumption(project: Path, *words: str) -> tuple[int, list[str]]:
    """Run ``semantic-agent subsumption judge cmt WORDS``; return the status and the lines."""

    result = runner.invoke(app, ["subsumption", "judge", "cmt", *words, "--project", str(project)])
    return result.exit_code, result.output.splitlines()


def the_judgments(project: Path) -> list[str]:
    """The ids of the judgments the project keeps, the oldest first."""

    return [one.id for one in JudgmentStore(Workspace.load(project).judgments_dir).all()]


# ----- what the ontology states ----------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "line"),
    [
        ("Author", "Person", "class Author: subclass of Person  stated in the ontology"),
        (
            "Senior_author",
            "Person",
            "class Senior_author: subclass of Person  stated in the ontology, through Author",
        ),
        ("Person", "Author", "class Person: superclass of Author  stated in the ontology"),
        ("Writer", "Author", "class Writer: equivalent to Author  stated in the ontology"),
        (
            "Document",
            "Person",
            "class Document: neither subclass nor superclass of Person  "
            "stated in the ontology: declared disjoint",
        ),
        (
            "Paper",
            "Author",
            "class Paper: neither subclass nor superclass of Author  "
            "stated in the ontology: Document and Person are declared disjoint",
        ),
    ],
    ids=["direct", "through a class", "the reverse", "equivalent", "disjoint", "disjoint above"],
)
def test_what_the_ontology_states_is_answered_without_a_model(
    project: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str, line: str
) -> None:
    model = the_model_is(monkeypatch, [])

    code, lines = subsumption(project, first, second)

    # One line, and no line that says a model judges: none was needed.
    assert code == 0
    assert lines == [line]
    assert model.sent == []
    assert model.made_with == []  # type: ignore[attr-defined]
    assert the_judgments(project) == []


# ----- what a model is asked -------------------------------------------------------------


@pytest.mark.parametrize(
    ("relation", "in_words"),
    [
        ("subclass", "subclass of"),
        ("superclass", "superclass of"),
        ("equivalent", "equivalent to"),
        ("neither", "neither subclass nor superclass of"),
    ],
)
def test_what_the_ontology_does_not_state_is_put_to_a_model(
    project: Path, monkeypatch: pytest.MonkeyPatch, relation: str, in_words: str
) -> None:
    the_model_is(monkeypatch, [answer(relation, "By their definitions.")])

    code, lines = subsumption(project, "Co_author", "Author")

    (judgment,) = the_judgments(project)
    assert code == 0
    assert lines == [
        # Before anything is sent, it says where the data goes.
        FIRST_LINE + "1 question.",
        f'class Co_author: {in_words} Author  sure  "By their definitions."  ({judgment})',
    ]


def test_the_model_is_shown_both_classes_in_full(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.", sure=False)])

    _code, lines = subsumption(project, "Co_author", "Author")

    # The instructions are the fixed text of this judgment, in the terms of
    # ontology engineering ...
    assert model.instructions == read_prompt("judge-subclass")
    assert (
        '"subclass": every instance of the first is an instance of the second' in model.instructions
    )
    # ... and the question is the two classes as full cards.
    assert model.sent[0].text == (
        "THE FIRST CLASS\n"
        f"class Co_author  <{NS}Co_author>\n"
        "  subclass of: Person\n"
        "\n"
        "THE SECOND CLASS\n"
        f"class Author  <{NS}Author>\n"
        "  definition: Somebody who writes a paper.\n"
        "  subclass of: Person\n"
        "  subclasses: Senior_author\n"
        "  equivalent to: Writer"
    )
    assert [tool.name for tool in model.tools] == ["answer"]
    assert lines[-1].startswith("class Co_author: subclass of Author  not sure  ")
    # The record says which two classes the judgment is about.
    (judgment,) = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert judgment.about == [NS + "Co_author", NS + "Author"]


def test_a_kept_answer_is_not_asked_again_unless_asked_anew(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])
    subsumption(project, "Co_author", "Author")

    again = the_model_is(monkeypatch, [])
    _code, lines = subsumption(project, "Co_author", "Author")
    anew = the_model_is(monkeypatch, [answer("neither", "On second thoughts, no.")])
    _code, lines_anew = subsumption(project, "Co_author", "Author", "--anew")

    assert again.sent == []
    assert lines[-1].startswith("class Co_author: subclass of Author  sure  ")
    assert len(anew.sent) == 1
    assert lines_anew[-1].startswith("class Co_author: neither subclass nor superclass of Author")


def test_the_model_with_its_id_and_the_effort_can_be_named(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])

    _code, lines = subsumption(
        project, "Co_author", "Author", "--model", "claude:claude-haiku-5-5", "--effort", "high"
    )

    assert lines[0] == (
        "Judging with model 'claude' (claude-haiku-5-5, at Anthropic), effort high: 1 question."
    )
    made = model.made_with[0]  # type: ignore[attr-defined]
    assert (made.model, made.effort) == ("claude-haiku-5-5", "high")


def test_the_settings_say_how_hard_the_judge_thinks(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(
        project, '[ontologies.cmt]\nsource = "cmt.ttl"\n\n[agents]\njudge_effort = "high"\n'
    )
    model = the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])

    _code, lines = subsumption(project, "Co_author", "Author")

    assert "effort high" in lines[0]
    assert model.made_with[0].effort == "high"  # type: ignore[attr-defined]


# ----- what is refused -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "refusal"),
    [
        ("Author", "Author", "'Author' and 'Author' are the same class: name two classes"),
        ("writes", "Author", "'writes' is not a class of 'cmt': subsumption is asked about two"),
        ("Author", "ann", "'ann' is not a class of 'cmt'"),
        ("Author", "Chair", "nothing is called 'Chair' in ontology 'cmt'"),
    ],
    ids=["one class twice", "a property", "an individual", "an unknown name"],
)
def test_what_is_no_pair_of_classes_is_refused_before_anything_is_sent(
    project: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str, refusal: str
) -> None:
    model = the_model_is(monkeypatch, [])

    code, lines = subsumption(project, first, second)

    assert code == 1
    assert refusal in " ".join(lines)
    assert model.sent == []


# ----- the tool --------------------------------------------------------------------------


def ask_as_the_assistant(project: Path, *pairs: tuple[str, str], **more: object) -> ToolResult:
    """Call ``judge_subsumption`` as a model does, about classes of cmt."""

    context = ToolContext(workspace=Workspace.load(project), caller="assistant")
    arguments = {
        "ontology": "cmt",
        "pairs": [{"entity": first, "other": second} for first, second in pairs],
        **more,
    }
    return default_registry().run(context, "judge_subsumption", arguments)


def test_an_agent_asks_about_a_list_of_pairs_and_only_some_need_the_model(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])

    result = ask_as_the_assistant(project, ("Author", "Person"), ("Co_author", "Author"))

    (judgment,) = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert result.ok
    assert result.text.splitlines() == [
        "class Author: subclass of Person  stated in the ontology",
        f'class Co_author: subclass of Author  sure  "A co-author is an author."  ({judgment.id})',
    ]
    # One request, for the one pair the ontology does not settle.
    assert len(model.sent) == 1
    assert judgment.asked_by == "assistant"


def test_a_pair_named_twice_in_one_call_is_asked_once(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])

    result = ask_as_the_assistant(project, ("Co_author", "Author"), ("Co_author", "Author"))

    # One request, and a line for each time the pair was named.
    assert result.ok
    assert len(model.sent) == 1
    assert len(result.text.splitlines()) == 2
    assert len(set(result.text.splitlines())) == 1


def test_an_agent_asks_about_at_most_ten_pairs_in_a_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])

    result = ask_as_the_assistant(project, *([("Co_author", "Author")] * 11))

    assert not result.ok
    assert result.text == "one call takes 1 to 10 pairs, and this one has 11"
    assert model.sent == []


def test_an_agent_cannot_choose_the_model_the_effort_or_to_ask_anew(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])
    tool = default_registry().find("judge_subsumption")
    assert tool is not None

    # A model is shown two arguments, and a person five.
    assert list(tool.schema()["properties"]) == ["ontology", "pairs"]
    assert tool.only_for_a_person() == ("model", "effort", "anew")
    for name, value in (("model", "claude"), ("effort", "max"), ("anew", True)):
        result = ask_as_the_assistant(project, ("Co_author", "Author"), **{name: value})
        assert not result.ok
        assert f"'{name}' of 'judge_subsumption' is an argument for a person only" in result.text
    assert model.sent == []


def test_the_tool_has_its_command_and_its_place() -> None:
    tool = default_registry().find("judge_subsumption")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == ("ontology", "write", "subsumption judge")
    # Free in every mode: a specialist's run has nobody to ask.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it. Another chat program is not offered it.
    assert "judge_subsumption" in AGENTS["assistant"].tools
    assert "judge_subsumption" in NOT_OFFERED
    # The placer names it, and still waits for the tool that finds candidate parents.
    assert "judge_subsumption" in AGENTS["placer"].tools
    assert missing_tools(AGENTS["placer"], default_registry()) == ["candidate_parents"]
    # The matcher is as it was.
    assert "judge_subsumption" not in AGENTS["matcher"].tools


# ----- in a chat, and the debug log ------------------------------------------------------


def test_the_command_can_be_typed_after_a_slash_in_a_chat(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])
    shown: list[str] = []
    chat = ChatSession(
        Workspace.load(project),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=shown.append, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([]),
        run_command=run_command_in_chat,  # as the terminal's chat has it
    )

    chat.handle("/subsumption judge cmt Co_author Author")
    chat.handle("/subsumption judge cmt Author Person")

    text = "\n".join(shown)
    assert 'class Co_author: subclass of Author  sure  "A co-author is an author."' in text
    assert "class Author: subclass of Person  stated in the ontology" in text


def log_of(project: Path, *words: str) -> str:
    """Run ``subsumption judge cmt WORDS`` with ``--debug``, and return the log it wrote."""

    runner.invoke(
        app, ["--debug", "subsumption", "judge", "cmt", *words, "--project", str(project)]
    )
    logs = sorted(
        (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
        key=lambda file: file.stat().st_mtime_ns,
    )
    return logs[-1].read_text(encoding="utf-8")


def test_the_debug_log_says_what_was_stated_and_what_was_asked(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [answer("subclass", "A co-author is an author.")])
    asked = log_of(project, "Co_author", "Author")
    (judgment,) = the_judgments(project)
    the_model_is(monkeypatch, [])
    stated = log_of(project, "Author", "Person")
    refused = log_of(project, "Author", "Author")

    # One line for a call: who asked, how many pairs, where the answers came from.
    lines = [line for line in asked.splitlines() if "subsumption for" in line]
    assert len(lines) == 1
    assert lines[0].endswith(
        "subsumption for User: 1 pair(s), 0 stated in the ontology, 1 new judgment(s), "
        f"0 kept already, with the model 'claude' ({judgment})"
    )
    assert "A co-author is an author." not in asked
    assert (
        "subsumption for User: 1 pair(s), 1 stated in the ontology, 0 new judgment(s), "
        "0 kept already"
    ) in stated
    # A call that was refused is in the log with the rule that refused it.
    assert "could not: 'Author' and 'Author' are the same class" in refused
