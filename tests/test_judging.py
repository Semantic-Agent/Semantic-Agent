"""Tests for judging candidates: ``alignment judge`` and the tool ``judge_pairs``.

For each class and property that has candidates, a model is asked which
candidate means the same. The answers come back as lines and are kept as
judgments; no alignment is kept. A scripted model stands in for a real one.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import AlignmentStore
from semantic_agent.cli import app
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.prompts import read_prompt
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

CMT = "http://example.org/cmt#"
CONFERENCE = "http://example.org/conference#"

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

# Two small ontologies. Of the four classes of the first, three have
# candidates by words in the second, and Reviewer has none:
#
#     Author     Regular_author
#     Paper      Paper, Paper_award
#     Person     Person
#     Reviewer   (nothing: its partner, Referee, shares no word with it)
CMT_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/cmt#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Reviewer a owl:Class ; rdfs:subClassOf :Person .
:Paper a owl:Class .
"""
)
CONFERENCE_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/conference#> .

:Person a owl:Class .
:Regular_author a owl:Class ; rdfs:subClassOf :Person .
:Referee a owl:Class ; rdfs:subClassOf :Person .
:Paper a owl:Class .
:Paper_award a owl:Class .
"""
)
MANIFEST = (
    '[ontologies.cmt]\nsource = "cmt.ttl"\n\n[ontologies.conference]\nsource = "conference.ttl"\n'
)


def answer(candidate: int, reason: str, *, relation: str = "same", sure: bool = True) -> object:
    """One reply of the scripted model: a call of the tool ``answer``."""

    return calls(
        (
            ANSWER,
            {
                "candidate": candidate,
                "relation": relation,
                "sure": sure,
                "confidence": 0.9 if sure else 0.4,
                "reason": reason,
            },
        )
    )


# What the model answers for Author, Paper and Person, in that order.
THREE_ANSWERS = [
    answer(1, "Both write papers."),
    answer(1, "The same name and the same place."),
    answer(1, "The top class of people in both."),
]

FIRST_LINE = "Judging with model 'claude' (claude-opus-5-5, at Anthropic): "


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the two ontologies, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(tmp_path, MANIFEST)
    return tmp_path


def the_model_is(monkeypatch: pytest.MonkeyPatch, replies: list[object]) -> ScriptedProvider:
    """Let ``judge_pairs`` reach a scripted model in place of a real one, and return it.

    The settings the model was asked for with are kept on it, as ``made_with``.
    """

    model = ScriptedProvider(list(replies))  # type: ignore[arg-type]
    made_with: list[object] = []

    def make(config: object, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return model

    monkeypatch.setattr("semantic_agent.agents.providers.provider_for", make)
    model.made_with = made_with  # type: ignore[attr-defined]
    return model


def judge(project: Path, *words: str) -> tuple[int, list[str]]:
    """Run ``semantic-agent alignment judge cmt conference WORDS``; return status and lines."""

    result = runner.invoke(
        app, ["alignment", "judge", "cmt", "conference", *words, "--project", str(project)]
    )
    return result.exit_code, result.output.splitlines()


def the_judgments(project: Path) -> list[str]:
    """The ids of the judgments the project keeps, the oldest first."""

    return [one.id for one in JudgmentStore(Workspace.load(project).judgments_dir).all()]


# ----- judging the things of an ontology -------------------------------------------------


def test_each_thing_with_candidates_is_judged_and_has_a_line(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)

    code, lines = judge(project)

    author, paper, person = the_judgments(project)
    assert code == 0
    assert lines == [
        # Before anything is sent, it says where the data goes.
        FIRST_LINE + "at most 50 new judgments.",
        "cmt -> conference: 3 things judged, 3 with a partner, 0 with none; "
        "1 had no candidate; 0 answers were kept already",
        f'class Author: = Regular_author  sure  "Both write papers."  ({author})',
        f'class Paper: = Paper  sure  "The same name and the same place."  ({paper})',
        f'class Person: = Person  sure  "The top class of people in both."  ({person})',
    ]


def test_the_model_is_shown_the_thing_and_its_candidates_as_cards(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THREE_ANSWERS)

    judge(project, "Paper")

    # The instructions are the fixed text of a judgment ...
    assert model.instructions == read_prompt("judge-same")
    assert "Judge by meaning" in model.instructions
    # When to say "sure": a vocabulary without definitions must not make
    # every answer unsure.
    assert "A definition that is missing is not by itself a reason to be" in model.instructions
    # ... and the question is the thing and its candidates, each as a card
    # in a paragraph, numbered.
    assert model.sent[0].text == (
        "THE THING\n"
        f"class Paper  <{CMT}Paper>\n"
        "\n"
        "CANDIDATES\n"
        f"1. class Paper  <{CONFERENCE}Paper>\n"
        f"2. class Paper_award  <{CONFERENCE}Paper_award>"
    )
    assert [tool.name for tool in model.tools] == ["answer"]


def test_the_answer_may_be_none_narrower_or_not_sure(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(
        monkeypatch,
        [
            answer(1, "An author here is any author there.", relation="narrower", sure=False),
            answer(0, "Neither is this paper."),
            answer(1, "The same."),
        ],
    )

    _code, lines = judge(project)

    author, paper, _person = the_judgments(project)
    assert lines[1].startswith("cmt -> conference: 3 things judged, 2 with a partner, 1 with none;")
    assert lines[2] == (
        "class Author: < Regular_author  not sure  "
        f'"An author here is any author there."  ({author})'
    )
    assert lines[3] == f'class Paper: none  sure  "Neither is this paper."  ({paper})'


def test_a_number_that_names_no_candidate_is_sent_back(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Paper has two candidates; the model names a third, then corrects itself.
    model = the_model_is(monkeypatch, [answer(3, "The third."), answer(1, "The first.")])

    code, lines = judge(project, "Paper")

    assert code == 0
    (back,) = model.sent[1].answers
    assert back.text == (
        "Your answer was not accepted: There are 2 candidates; 3 is none of them. Call `answer`."
    )
    assert lines[2].startswith('class Paper: = Paper  sure  "The first."')


def test_no_alignment_is_kept(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)

    judge(project)

    # The judgments are kept; keeping pairs is another step.
    assert len(the_judgments(project)) == 3
    assert AlignmentStore(Workspace.load(project).alignments_dir).all() == []


# ----- answers that are kept -------------------------------------------------------------


def test_a_second_call_sends_nothing_for_what_is_judged(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)
    _code, first = judge(project)
    # A model with no reply left: any request to it would fail.
    model = the_model_is(monkeypatch, [])

    code, second = judge(project)

    assert code == 0
    assert model.sent == []
    assert second[1].endswith("1 had no candidate; 3 answers were kept already")
    assert second[2:] == first[2:]


def test_anew_asks_again(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)
    judge(project)
    model = the_model_is(monkeypatch, [answer(0, "On a second look, none.")] * 3)

    _code, lines = judge(project, "--anew")

    assert len(model.sent) == 3
    assert lines[1].startswith("cmt -> conference: 3 things judged, 0 with a partner, 3 with none;")
    # The same three judgments, with their new answers.
    assert len(the_judgments(project)) == 3


# ----- the limit -------------------------------------------------------------------------


def test_a_call_makes_at_most_so_many_new_judgments_and_a_second_goes_on(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THREE_ANSWERS[:1])

    code, lines = judge(project, "--max-judgments", "1")

    assert code == 0
    assert len(model.sent) == 1
    assert lines[0] == FIRST_LINE + "at most 1 new judgments."
    assert lines[1].startswith("cmt -> conference: 1 thing judged, 1 with a partner, 0 with none;")
    assert lines[-1] == (
        "2 things were not judged: the limit of 1 new judgments in one call was reached. "
        "Run it again to go on: what is judged is kept. --max-judgments raises the limit"
    )

    # The second call gives the kept answer, and makes one new judgment.
    model = the_model_is(monkeypatch, THREE_ANSWERS[1:2])
    _code, lines = judge(project, "--max-judgments", "1")
    assert len(model.sent) == 1
    assert lines[1].startswith("cmt -> conference: 2 things judged, 2 with a partner")
    assert lines[1].endswith("1 answer was kept already")
    assert lines[-1].startswith("1 thing was not judged: ")


def test_the_usual_limit_is_the_one_of_the_settings(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(project, MANIFEST + "\n[agents]\nmax_judgments = 2\n")
    model = the_model_is(monkeypatch, THREE_ANSWERS)

    _code, lines = judge(project)

    assert lines[0] == FIRST_LINE + "at most 2 new judgments."
    assert len(model.sent) == 2


# ----- one thing, and a part -------------------------------------------------------------


def test_one_thing_can_be_judged_alone(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = the_model_is(monkeypatch, [answer(1, "Both write papers.")])

    code, lines = judge(project, "Author")

    (author,) = the_judgments(project)
    assert code == 0
    assert len(model.sent) == 1
    assert lines[1:] == [
        "cmt -> conference: 1 thing judged, 1 with a partner, 0 with none; "
        "0 had no candidate; 0 answers were kept already",
        f'class Author: = Regular_author  sure  "Both write papers."  ({author})',
    ]


def test_a_thing_without_candidates_is_not_asked_about(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])

    code, lines = judge(project, "Reviewer")

    assert code == 0
    assert model.sent == []
    assert lines[1] == (
        "cmt -> conference: 0 things judged, 0 with a partner, 0 with none; "
        "1 had no candidate; 0 answers were kept already"
    )


def test_a_part_of_an_ontology_can_be_judged(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Below Person: Author, Person and Reviewer; Paper is not among them.
    model = the_model_is(monkeypatch, [answer(1, "Both write papers."), answer(1, "The same.")])

    _code, lines = judge(project, "--source-root", "Person")

    assert len(model.sent) == 2
    assert lines[1].startswith(
        "cmt (Person and its descendants) -> conference: 2 things judged, 2 with a partner"
    )
    assert not [line for line in lines if line.startswith("class Paper")]


# ----- which model judges ----------------------------------------------------------------


def test_the_model_and_the_effort_can_be_named_for_one_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THREE_ANSWERS)

    _code, lines = judge(project, "--model", "claude", "--effort", "high")

    assert lines[0] == (
        "Judging with model 'claude' (claude-opus-5-5, at Anthropic), effort high: "
        "at most 50 new judgments."
    )
    (config,) = model.made_with  # type: ignore[attr-defined]
    assert config.effort == "high"
    # Each judgment says which model made it, and how hard it thought.
    judgments = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert {(one.model, one.effort) for one in judgments} == {("claude", "high")}


def test_a_level_the_model_does_not_take_is_refused_before_anything_is_sent(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THREE_ANSWERS)

    code, lines = judge(project, "--effort", "utmost")

    assert code == 1
    assert lines == [
        "Error: --effort is one of: low, medium, high, xhigh, max; "
        "'utmost' is not a level of 'claude'"
    ]
    assert model.sent == []


def test_the_settings_can_name_another_model_for_judgments(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(project, MANIFEST + '\n[agents]\njudge_model = "small"\n')
    model = the_model_is(monkeypatch, THREE_ANSWERS)

    code, lines = judge(project)

    # The project declares no model of that name: the line of the settings
    # was read, and nothing was sent.
    assert code == 1
    assert lines[0].startswith("Error: no model named 'small'")
    assert model.sent == []
    # A model named for the call counts before the settings.
    code, lines = judge(project, "--model", "claude")
    assert code == 0


# ----- the tool --------------------------------------------------------------------------


def test_the_tool_has_its_command_and_is_free_in_every_mode() -> None:
    tool = default_registry().find("judge_pairs")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == ("alignments", "write", "alignment judge")
    # A specialist's run has nobody to ask: the limit on new judgments is
    # what guards the cost.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it. Another chat program is not offered it.
    assert "judge_pairs" in AGENTS["assistant"].tools
    assert "judge_pairs" in NOT_OFFERED


def test_the_matcher_is_as_it_was_when_the_snapshot_was_taken() -> None:
    # Step 3 adds a tool, and does not touch the agent the first benchmark
    # ran with: its tools are the eleven of 13 December 2026.
    assert "judge_pairs" not in AGENTS["matcher"].tools
    assert len(AGENTS["matcher"].tools) == 11


def test_a_model_is_told_the_argument_that_raises_the_limit(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS[:1])
    context = ToolContext(workspace=Workspace.load(project), caller="assistant")

    result = default_registry().run(
        context, "judge_pairs", {"source": "cmt", "target": "conference", "max_judgments": 1}
    )

    assert result.ok
    assert result.text.splitlines()[-1].endswith(
        "Call it again to go on: what is judged is kept. max_judgments raises the limit"
    )
    # The judgment says who asked.
    (judgment,) = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert judgment.asked_by == "assistant"


# ----- in a chat -------------------------------------------------------------------------


def test_the_command_can_be_typed_after_a_slash_in_a_chat(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    the_model_is(monkeypatch, THREE_ANSWERS)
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

    chat.handle("/alignment judge cmt conference --max-judgments 3")

    text = "\n".join(shown)
    assert "cmt -> conference: 3 things judged, 3 with a partner, 0 with none;" in text
    assert 'class Author: = Regular_author  sure  "Both write papers."' in text


# ----- the debug log ---------------------------------------------------------------------


def log_of(project: Path, level: str, *words: str) -> str:
    """Run ``alignment judge`` in debug mode, and return the log it wrote."""

    runner.invoke(
        app, [level, "alignment", "judge", "cmt", "conference", *words, "--project", str(project)]
    )
    logs = sorted(
        (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
        key=lambda file: file.stat().st_mtime_ns,
    )
    return logs[-1].read_text(encoding="utf-8")


def test_the_debug_log_says_what_was_asked_and_what_was_held_back(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS[:2])

    log = log_of(project, "--debug", "--max-judgments", "2")

    author, paper = the_judgments(project)
    # A request to a model, and a record written: the less detailed log has it.
    assert f"judgment {author}: asked the model 'claude' (" in log
    assert f"judgment {paper}: asked the model 'claude' (" in log
    assert (
        "judged the candidates of 'cmt' in 'conference' with the model 'claude': 2 thing(s), "
        "2 new judgment(s), 0 kept already, 2 with a partner"
    ) in log
    # What was held back, and the rule that held it.
    assert "1 thing(s) were not judged: the limit of 2 new judgments in one call was reached" in log
    # What the model was asked and what it answered are not in this log.
    assert "Both write papers." not in log


def test_a_kept_answer_is_a_detail_of_the_log(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)
    judge(project)
    (author, _paper, _person) = the_judgments(project)

    the_model_is(monkeypatch, [])
    less_detailed = log_of(project, "--debug")
    the_model_is(monkeypatch, [])
    detailed = log_of(project, "--debug-all")

    line = f"judgment {author}: the answer is kept already; nothing is sent"
    assert line in detailed
    assert line not in less_detailed
