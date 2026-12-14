"""Tests for judging: ``alignment judge``, and the tools ``judge_candidates`` and ``judge_pairs``.

For each class and property that has candidates, a model is asked which
candidate means the same (``judge_candidates``). The answers come back as
lines and are kept as judgments; no alignment is kept.

With ``--with`` the candidates are named by whoever asks (``judge_pairs``):
a second opinion on a pair, or on a few rivals. An agent gives its doubt
with each question, and cannot choose the model.

A scripted model stands in for a real one.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import progress_in
from semantic_agent.agents import AGENTS
from semantic_agent.agents.judge import ANSWER, Judgment, JudgmentStore
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import AlignmentStore
from semantic_agent.alignments.judging import agrees, judgment_for, what_it_chose
from semantic_agent.cli import app
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.prompts import read_prompt
from semantic_agent.tools import ToolContext, ToolResult, default_registry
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

# How the program names the assistant of a chat to its tools. A tool that has
# an allowance for a run or a chat finds the run in this name.
THE_ASSISTANT = "agent assistant, run r-00000000a1"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the two ontologies, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(tmp_path, MANIFEST)
    return tmp_path


def the_model_is(monkeypatch: pytest.MonkeyPatch, replies: list[object]) -> ScriptedProvider:
    """Let the two tools reach a scripted model in place of a real one, and return it.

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
    """Run ``semantic-agent alignment judge cmt conference WORDS``; return status and lines.

    Where several things are judged, each answer is a line of progress,
    shown as it comes: ``  1 of 3  class Author: ...``. The line of counts
    follows them.
    """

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
        # Each answer is shown when it is back, with its place among the three.
        f'  1 of 3  class Author: = Regular_author  sure  "Both write papers."  ({author})',
        f'  2 of 3  class Paper: = Paper  sure  "The same name and the same place."  ({paper})',
        f'  3 of 3  class Person: = Person  sure  "The top class of people in both."  ({person})',
        # The result does not list them a second time.
        "cmt -> conference: 3 things judged, 3 with a partner, 0 with none; "
        "1 had no candidate; 0 answers were kept already",
    ]


def test_a_kept_answer_is_marked_and_one_thing_alone_has_no_line_of_progress(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)
    judge(project)
    author, paper, _person = the_judgments(project)

    _code, again = judge(project)
    _code, one_thing = judge(project, "Paper")

    # An answer that was kept, for which nothing is sent, says so.
    assert again[1] == (
        f'  1 of 3  class Author: = Regular_author  sure  "Both write papers."  ({author})'
        "  (kept already)"
    )
    # With one thing to judge there is nothing to wait through: its answer
    # is in the result, as before.
    assert progress_in(one_thing) == []
    assert one_thing[2] == (
        f'class Paper: = Paper  sure  "The same name and the same place."  ({paper})'
    )


def test_a_model_is_shown_no_progress_and_gets_every_answer_in_the_result(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)
    shown: list[str] = []
    context = ToolContext(
        workspace=Workspace.load(project), caller=THE_ASSISTANT, show=shown.append
    )

    result = default_registry().run(
        context, "judge_candidates", {"source": "cmt", "target": "conference"}
    )

    # Whoever watches the chat sees the three answers as they come ...
    assert len(progress_in(shown)) == 3
    # ... and the model, which sees none of that, gets them all at the end.
    lines = result.text.splitlines()
    assert lines[0].startswith("cmt -> conference: 3 things judged, ")
    assert [line.split(":")[0] for line in lines[1:]] == [
        "class Author",
        "class Paper",
        "class Person",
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
    assert lines[1] == (
        "  1 of 3  class Author: < Regular_author  not sure  "
        f'"An author here is any author there."  ({author})'
    )
    assert lines[2] == f'  2 of 3  class Paper: none  sure  "Neither is this paper."  ({paper})'
    assert lines[4].startswith("cmt -> conference: 3 things judged, 2 with a partner, 1 with none;")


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
    # The same three answers, each marked as kept, and the count of them.
    assert second[1:4] == [line + "  (kept already)" for line in first[1:4]]
    assert second[4].endswith("1 had no candidate; 3 answers were kept already")


def test_anew_asks_again(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS)
    judge(project)
    model = the_model_is(monkeypatch, [answer(0, "On a second look, none.")] * 3)

    _code, lines = judge(project, "--anew")

    assert len(model.sent) == 3
    assert lines[4].startswith("cmt -> conference: 3 things judged, 0 with a partner, 3 with none;")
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
    assert lines[1].startswith("  1 of 3  class Author: = Regular_author  sure  ")
    assert lines[2].startswith("cmt -> conference: 1 thing judged, 1 with a partner, 0 with none;")
    assert lines[-1] == (
        "2 things were not judged: the limit of 1 new judgments in one call was reached. "
        "Run it again to go on: what is judged is kept. --max-judgments raises the limit"
    )

    # The second call gives the kept answer, and makes one new judgment.
    model = the_model_is(monkeypatch, THREE_ANSWERS[1:2])
    _code, lines = judge(project, "--max-judgments", "1")
    assert len(model.sent) == 1
    assert lines[1].endswith("  (kept already)")
    assert lines[2].startswith("  2 of 3  class Paper: = Paper  sure  ")
    assert lines[3].startswith("cmt -> conference: 2 things judged, 2 with a partner")
    assert lines[3].endswith("1 answer was kept already")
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
    assert [line.split(":")[0] for line in lines[1:3]] == [
        "  1 of 2  class Author",
        "  2 of 2  class Person",
    ]
    assert lines[3].startswith(
        "cmt (Person and its descendants) -> conference: 2 things judged, 2 with a partner"
    )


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
    tool = default_registry().find("judge_candidates")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == ("alignments", "write", "alignment judge")
    # A specialist's run has nobody to ask: the limit on new judgments is
    # what guards the cost.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it. Another chat program is not offered it.
    assert "judge_candidates" in AGENTS["assistant"].tools
    assert "judge_candidates" in NOT_OFFERED


def test_the_matcher_has_the_second_opinion_and_not_the_tool_that_judges_everything() -> None:
    # The eleven tools of the first benchmark, and judge_pairs. With the
    # switches of the snapshot it has the eleven again (test_matcher.py).
    assert "judge_candidates" not in AGENTS["matcher"].tools
    assert "judge_pairs" in AGENTS["matcher"].tools
    assert len(AGENTS["matcher"].tools) == 12


def test_a_model_is_told_the_argument_that_raises_the_limit(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, THREE_ANSWERS[:1])
    context = ToolContext(workspace=Workspace.load(project), caller="assistant")

    result = default_registry().run(
        context, "judge_candidates", {"source": "cmt", "target": "conference", "max_judgments": 1}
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


# ----- a second opinion: the pairs a caller names ----------------------------------------

# What the model answers about one pair.
THE_SAME = answer(1, "Both review papers.")


def test_a_pair_that_is_named_is_judged(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reviewer and Referee share no word: the word index would never show
    # the one as a candidate of the other.
    the_model_is(monkeypatch, [THE_SAME])

    code, lines = judge(project, "Reviewer", "--with", "Referee")

    (judgment,) = the_judgments(project)
    assert code == 0
    assert lines == [
        FIRST_LINE + "1 question.",
        "cmt -> conference: 1 question answered; 0 answers were kept already",
        f'class Reviewer: = Referee  sure  "Both review papers."  ({judgment})',
    ]
    # No alignment is kept: the answer is advice.
    assert AlignmentStore(Workspace.load(project).alignments_dir).all() == []


def test_the_model_is_shown_both_things_in_full(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [THE_SAME])

    judge(project, "Reviewer", "--with", "Referee")

    # The same instructions as for the candidates by words ...
    assert model.instructions == read_prompt("judge-same")
    # ... and the two things as full cards, which say more than a paragraph.
    assert model.sent[0].text == (
        "THE THING\n"
        f"class Reviewer  <{CMT}Reviewer>\n"
        "  subclass of: Person\n"
        "\n"
        "CANDIDATES\n"
        f"1. class Referee  <{CONFERENCE}Referee>\n"
        "  subclass of: Person"
    )


def test_a_pair_can_be_answered_with_none(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    the_model_is(monkeypatch, [answer(0, "An award is not a paper.", sure=False)])

    _code, lines = judge(project, "Paper", "--with", "Paper_award")

    assert lines[-1].startswith('class Paper: none  not sure  "An award is not a paper."')


def test_several_candidates_ask_which_of_them_it_is(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [answer(2, "A referee reviews.", relation="narrower")])

    _code, lines = judge(project, "Reviewer", "--with", "Person", "--with", "Referee")

    # The candidates are shown in the order they were named.
    assert f"1. class Person  <{CONFERENCE}Person>" in model.sent[0].text
    assert f"2. class Referee  <{CONFERENCE}Referee>" in model.sent[0].text
    assert lines[-1].startswith('class Reviewer: < Referee  sure  "A referee reviews."')


def test_a_pair_that_is_judged_is_not_sent_again_unless_asked_anew(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [THE_SAME])
    judge(project, "Reviewer", "--with", "Referee")

    again = the_model_is(monkeypatch, [])
    _code, lines = judge(project, "Reviewer", "--with", "Referee")
    anew = the_model_is(monkeypatch, [answer(0, "On second thoughts, no.")])
    _code, lines_anew = judge(project, "Reviewer", "--with", "Referee", "--anew")

    assert again.sent == []
    assert lines[1] == "cmt -> conference: 1 question answered; 1 answer was kept already"
    assert len(anew.sent) == 1
    assert lines_anew[-1].startswith('class Reviewer: none  sure  "On second thoughts, no."')


def test_the_model_and_the_effort_of_a_pair_are_the_persons_to_name(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [THE_SAME])

    code, lines = judge(project, "Reviewer", "--with", "Referee", "--effort", "low")

    assert code == 0
    assert lines[0] == (
        "Judging with model 'claude' (claude-opus-5-5, at Anthropic), effort low: 1 question."
    )
    assert model.made_with[0].effort == "low"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("words", "refusal"),
    [
        (
            ["--with", "Referee"],
            "--with needs the thing to judge: alignment judge A B THING --with OTHER",
        ),
        (
            ["Reviewer", "--with", "Referee", "--limit", "3"],
            "--limit cannot be used with --with: the candidates are those you name",
        ),
        (
            ["Reviewer", "--with", "Referee", "--target-root", "Person"],
            "--target-root cannot be used with --with: the candidates are those you name",
        ),
        (
            ["Reviewer", *(["--with", "Referee"] * 6)],
            "a question names 1 to 5 candidates, and the one about 'Reviewer' names 6",
        ),
        (["Reviewer", "--with", "Chair"], "'Chair'"),
    ],
    ids=["no thing", "--limit", "a part", "six candidates", "an unknown candidate"],
)
def test_a_pair_that_is_not_named_well_is_refused_before_anything_is_sent(
    project: Path, monkeypatch: pytest.MonkeyPatch, words: list[str], refusal: str
) -> None:
    model = the_model_is(monkeypatch, [])

    code, lines = judge(project, *words)

    assert code == 1
    assert refusal in " ".join(lines)
    assert model.sent == []


def a_question(entity: str, *candidates: str, doubt: str = "") -> dict[str, object]:
    """One question, as the tool ``judge_pairs`` takes it."""

    return {"entity": entity, "candidates": list(candidates), "doubt": doubt}


def ask_as_the_assistant(
    project: Path, *questions: dict[str, object], **more: object
) -> ToolResult:
    """Call ``judge_pairs`` as the assistant does in a chat, about cmt and conference."""

    context = ToolContext(workspace=Workspace.load(project), caller=THE_ASSISTANT)
    arguments = {"source": "cmt", "target": "conference", "questions": list(questions), **more}
    return default_registry().run(context, "judge_pairs", arguments)


def test_an_agent_asks_about_a_list_of_pairs_and_says_its_doubt(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [THE_SAME, answer(0, "An award is not a paper.")])

    result = ask_as_the_assistant(
        project,
        a_question("Reviewer", "Referee", doubt="No word in common, the same superclass."),
        a_question("Paper", "Paper_award", doubt="The names overlap."),
    )

    assert result.ok
    first, second = JudgmentStore(Workspace.load(project).judgments_dir).all()
    assert result.text.splitlines() == [
        "cmt -> conference: 2 questions answered; 0 answers were kept already",
        f'class Reviewer: = Referee  sure  "Both review papers."  ({first.id})',
        f'class Paper: none  sure  "An award is not a paper."  ({second.id})',
        # An agent has an allowance; a person at the terminal has none.
        "18 of 20 questions are left in this run.",
    ]
    # Each question is a request of its own. The doubt is kept with the
    # judgment, and is not sent: the second opinion is the judge's own.
    assert len(model.sent) == 2
    assert first.doubt == "No word in common, the same superclass."
    assert first.asked_by == THE_ASSISTANT
    assert "No word in common" not in model.sent[0].text


def test_an_agent_that_gives_no_doubt_is_not_answered(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])

    result = ask_as_the_assistant(project, a_question("Reviewer", "Referee"))

    assert not result.ok
    assert result.text == (
        "the question about 'Reviewer' has no doubt: say in one sentence what you read about "
        "these things and what keeps you from deciding. If nothing does, decide by yourself"
    )
    assert model.sent == []


def test_an_agent_asks_at_most_ten_questions_in_a_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])
    eleven = [a_question("Reviewer", "Referee", doubt="Not sure.")] * 11

    result = ask_as_the_assistant(project, *eleven)

    assert not result.ok
    assert result.text.startswith("one call asks 1 to 10 questions, and this one has 11")
    assert model.sent == []


def test_an_agent_cannot_choose_the_model_the_effort_or_to_ask_anew(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])
    tool = default_registry().find("judge_pairs")
    assert tool is not None

    # A model is shown three arguments ...
    assert list(tool.schema()["properties"]) == ["source", "target", "questions"]
    # ... and a person six: the other three are the options of the command.
    assert tool.only_for_a_person() == ("model", "effort", "anew")
    # A model that sends one all the same is refused, and nothing is sent.
    for name, value in (("model", "claude"), ("effort", "max"), ("anew", True)):
        result = ask_as_the_assistant(
            project, a_question("Reviewer", "Referee", doubt="Not sure."), **{name: value}
        )
        assert not result.ok
        assert f"'{name}' of 'judge_pairs' is an argument for a person only" in result.text
    assert model.sent == []


def test_the_tool_for_pairs_has_its_command_and_its_place() -> None:
    tool = default_registry().find("judge_pairs")

    assert tool is not None
    # One command stands for the two tools; the option tells them apart.
    assert (tool.group, tool.effect, tool.command) == (
        "alignments",
        "write",
        "alignment judge --with",
    )
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it. Another chat program is not offered it.
    assert "judge_pairs" in AGENTS["assistant"].tools
    assert "judge_pairs" in NOT_OFFERED


# Two ontologies with what cannot be a pair: a class that both have, a
# property, and an individual.
SHARED = "<http://example.org/shared#Document>"
ONE_TTL = (
    HEAD + f"@prefix : <http://example.org/one#> .\n\n{SHARED} a owl:Class .\n:Text a owl:Class .\n"
)
OTHER_TTL = (
    HEAD
    + f"@prefix : <http://example.org/other#> .\n\n{SHARED} a owl:Class .\n"
    + ":writes a owl:ObjectProperty .\n:ann a owl:NamedIndividual .\n"
)


@pytest.mark.parametrize(
    ("entity", "candidate", "refusal"),
    [
        ("Document", "Document", "is the same thing in both ontologies, with the same IRI"),
        ("Text", "writes", "'Text' is a class and 'writes' is a property"),
        ("Text", "ann", "'ann' is an individual of 'other'; classes and properties are judged"),
    ],
    ids=["a thing in both", "a class and a property", "an individual"],
)
def test_what_cannot_be_a_pair_is_not_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entity: str, candidate: str, refusal: str
) -> None:
    (tmp_path / "one.ttl").write_text(ONE_TTL, encoding="utf-8")
    (tmp_path / "other.ttl").write_text(OTHER_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.one]\nsource = "one.ttl"\n\n[ontologies.other]\nsource = "other.ttl"\n',
    )
    model = the_model_is(monkeypatch, [])
    context = ToolContext(workspace=Workspace.load(tmp_path), caller="assistant")

    result = default_registry().run(
        context,
        "judge_pairs",
        {
            "source": "one",
            "target": "other",
            "questions": [a_question(entity, candidate, doubt="Not sure.")],
        },
    )

    assert not result.ok
    assert refusal in result.text
    assert model.sent == []


def test_a_pair_can_be_judged_after_a_slash_in_a_chat(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    the_model_is(monkeypatch, [THE_SAME])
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

    chat.handle("/alignment judge cmt conference Reviewer --with Referee")

    assert 'class Reviewer: = Referee  sure  "Both review papers."' in "\n".join(shown)


def test_the_debug_log_says_who_asked_for_a_second_opinion_and_what_was_refused(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [THE_SAME])
    asked = log_of(project, "--debug", "Reviewer", "--with", "Referee")
    (judgment,) = the_judgments(project)
    the_model_is(monkeypatch, [])
    refused = log_of(project, "--debug", "Reviewer", *(["--with", "Referee"] * 6))

    # One line for the call: who asked, which model, how many questions,
    # and the ids of the judgments. Not what was asked or answered.
    lines = [line for line in asked.splitlines() if "a second opinion" in line]
    assert len(lines) == 1
    assert lines[0].endswith(
        "a second opinion for User, with the model 'claude': 1 question(s), "
        f"1 new judgment(s), 0 kept already ({judgment})"
    )
    assert "Both review papers." not in asked
    # A call that was refused is in the log with the rule that refused it.
    assert "could not: a question names 1 to 5 candidates" in refused


# ----- the allowance of an agent ---------------------------------------------------------

# Three questions, each with a doubt, as an agent asks them.
ABOUT_REVIEWER: dict[str, object] = {
    "entity": "Reviewer",
    "candidates": ["Referee"],
    "doubt": "No common word.",
}
ABOUT_PAPER: dict[str, object] = {
    "entity": "Paper",
    "candidates": ["Paper_award"],
    "doubt": "The names overlap.",
}
ABOUT_AUTHOR: dict[str, object] = {
    "entity": "Author",
    "candidates": ["Regular_author"],
    "doubt": "Regular?",
}


@pytest.fixture
def two_questions(project: Path) -> Path:
    """The project, with an allowance of two questions in its settings."""

    write_manifest(project, MANIFEST + "\n[agents]\nmax_questions = 2\n")
    return project


def ask_in_a_run(
    project: Path, *questions: dict[str, object], since: datetime | None = None
) -> ToolResult:
    """Call ``judge_pairs`` as the agent of one run does; with ``since``, as in a chat."""

    context = ToolContext(
        workspace=Workspace.load(project), caller="agent matcher, run r-0000000001", since=since
    )
    arguments = {"source": "cmt", "target": "conference", "questions": list(questions)}
    return default_registry().run(context, "judge_pairs", arguments)


def test_every_answer_says_how_many_questions_are_left_and_then_no_more_is_asked(
    two_questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [THE_SAME, THE_SAME])

    first = ask_in_a_run(two_questions, ABOUT_REVIEWER)
    second = ask_in_a_run(two_questions, ABOUT_PAPER)
    third = ask_in_a_run(two_questions, ABOUT_AUTHOR)

    assert first.text.splitlines()[-1] == "1 of 2 questions are left in this run."
    assert second.text.splitlines()[-1] == "0 of 2 questions are left in this run."
    # The refusal names the rule, and says what to do instead.
    assert not third.ok
    assert third.text == (
        "the 2 questions of this run are used up (max_questions in the settings). Decide by "
        "yourself: keep the pair if you are sure; if not, leave it out and name it in your "
        "summary"
    )
    assert len(model.sent) == 2
    assert the_setting_is_listed(two_questions)


def the_setting_is_listed(project: Path) -> bool:
    """Say whether ``config`` lists the allowance with the value the project gave it."""

    result = runner.invoke(app, ["config", "--project", str(project)])
    return any(line.split()[:2] == ["max_questions", "2"] for line in result.output.splitlines())


def test_a_call_that_asks_more_than_are_left_is_refused_whole(
    two_questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [THE_SAME])
    ask_in_a_run(two_questions, ABOUT_REVIEWER)

    result = ask_in_a_run(two_questions, ABOUT_PAPER, ABOUT_AUTHOR)

    assert not result.ok
    assert result.text.startswith(
        "only 1 of the 2 questions of this run are left (max_questions in the settings), and "
        "this call asks 2 new ones. Ask only about what matters most"
    )
    # Nothing of the call was sent: the agent chooses which to ask.
    assert len(model.sent) == 1


def test_an_answer_that_is_kept_does_not_count(
    two_questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [THE_SAME, THE_SAME])
    ask_in_a_run(two_questions, ABOUT_REVIEWER, ABOUT_PAPER)

    # Both are used up. The same two can still be asked again, for nothing ...
    again = ask_in_a_run(two_questions, ABOUT_REVIEWER, ABOUT_PAPER)
    # ... and a new one cannot.
    new = ask_in_a_run(two_questions, ABOUT_REVIEWER, ABOUT_AUTHOR)

    assert again.ok
    assert again.text.splitlines()[-1] == "0 of 2 questions are left in this run."
    assert not new.ok


def test_in_a_chat_the_allowance_holds_for_one_message(
    two_questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [THE_SAME, THE_SAME, THE_SAME])
    one_message = datetime.now(UTC)
    first = ask_in_a_run(two_questions, ABOUT_REVIEWER, ABOUT_PAPER, since=one_message)
    refused = ask_in_a_run(two_questions, ABOUT_AUTHOR, since=one_message)

    # The user's next message arrives: the count starts again.
    the_next_message = datetime.now(UTC)
    second = ask_in_a_run(two_questions, ABOUT_AUTHOR, since=the_next_message)

    assert first.text.splitlines()[-1] == "0 of 2 questions are left for this message."
    assert refused.text.startswith("the 2 questions of this message are used up")
    assert second.text.splitlines()[-1] == "1 of 2 questions are left for this message."


def test_a_chat_tells_its_tools_when_the_message_arrived(project: Path) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.agents.scripted import says

    chat = ChatSession(
        Workspace.load(project),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=lambda _line: None, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([says("Hello."), says("Yes.")]),
    )
    before = chat.context.since

    chat.handle("Hello")
    first = chat.context.since
    chat.handle("Are you there?")

    assert before is None
    assert first is not None
    assert chat.context.since is not None
    assert chat.context.since > first


def test_a_person_at_the_terminal_has_no_allowance(
    two_questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [THE_SAME, THE_SAME, THE_SAME])

    for thing, other in (("Reviewer", "Referee"), ("Paper", "Paper_award"), ("Author", "Person")):
        code, lines = judge(two_questions, thing, "--with", other)

        assert code == 0
        assert "are left" not in lines[-1]


# ----- the effort of the judge, from the settings ----------------------------------------


@pytest.fixture
def a_judge_that_thinks_hard(project: Path) -> Path:
    """The project, with the judge's effort set to "high" in its settings."""

    write_manifest(project, MANIFEST + '\n[agents]\njudge_effort = "high"\n')
    return project


def test_the_settings_can_say_how_hard_the_judge_thinks(
    a_judge_that_thinks_hard: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [THE_SAME])

    code, lines = judge(a_judge_that_thinks_hard, "Reviewer", "--with", "Referee")

    # No --effort was typed: the level is the one of the settings.
    assert code == 0
    assert lines[0] == (
        "Judging with model 'claude' (claude-opus-5-5, at Anthropic), effort high: 1 question."
    )
    assert model.made_with[0].effort == "high"  # type: ignore[attr-defined]
    (judgment,) = JudgmentStore(Workspace.load(a_judge_that_thinks_hard).judgments_dir).all()
    assert judgment.effort == "high"
    # 'config' lists the setting.
    listed = runner.invoke(app, ["config", "--project", str(a_judge_that_thinks_hard)]).output
    assert any(line.split()[:2] == ["judge_effort", "high"] for line in listed.splitlines())


def test_an_effort_named_for_one_call_holds_in_place_of_the_settings(
    a_judge_that_thinks_hard: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, THREE_ANSWERS)

    _code, lines = judge(a_judge_that_thinks_hard, "--effort", "low")

    assert "effort low" in lines[0]
    assert model.made_with[0].effort == "low"  # type: ignore[attr-defined]


def test_an_agent_that_asks_the_judge_gets_the_effort_of_the_settings(
    a_judge_that_thinks_hard: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An agent cannot name an effort for its question: the settings decide.
    model = the_model_is(monkeypatch, [THE_SAME])

    result = ask_in_a_run(a_judge_that_thinks_hard, ABOUT_REVIEWER)

    assert result.ok
    assert model.made_with[0].effort == "high"  # type: ignore[attr-defined]


def test_a_level_of_the_settings_that_the_model_does_not_take_is_refused_by_its_name(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "minimal" is a level of a model at OpenAI, and not one of Claude's.
    write_manifest(project, MANIFEST + '\n[agents]\njudge_effort = "minimal"\n')
    model = the_model_is(monkeypatch, [])

    code, lines = judge(project, "Reviewer", "--with", "Referee")

    assert code == 1
    # The refusal names the setting, and says how to put it right.
    assert lines[-1].startswith("Error: judge_effort in the settings is one of: ")
    assert lines[-1].endswith(
        "; 'minimal' is not a level of 'claude'. Take the line judge_effort out of [agents], "
        "set it to a level that model takes, or name another model with judge_model"
    )
    assert model.sent == []


# ----- asked anew, and trying the tool by hand -------------------------------------------


def test_judging_anew_must_fit_into_the_one_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three things have candidates. Asked anew with a limit of two, a second
    # call would ask the same two again and never reach the third.
    model = the_model_is(monkeypatch, [])

    code, lines = judge(project, "--anew", "--max-judgments", "2")

    assert code == 1
    assert lines == [
        "Error: asked anew, every thing is asked again in one call: 3 things have "
        "candidates, and one call makes at most 2 new judgments. Name a part of the "
        "ontology, or raise the limit with --max-judgments 3"
    ]
    assert model.sent == []


def test_a_person_who_tries_the_tool_by_hand_has_no_allowance(
    two_questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 'tool run' gives the tool what a model would give it, but it is no
    # run and no chat: there is nothing an allowance could belong to.
    the_model_is(monkeypatch, [THE_SAME, THE_SAME, THE_SAME])
    by_hand = ToolContext(workspace=Workspace.load(two_questions))  # caller: "command line"

    answers = [
        default_registry().run(
            by_hand,
            "judge_pairs",
            {"source": "cmt", "target": "conference", "questions": [question]},
        )
        for question in (ABOUT_REVIEWER, ABOUT_PAPER, ABOUT_AUTHOR)
    ]

    # Three questions, where a run of this project has two.
    assert all(answer.ok for answer in answers)
    assert not any("are left" in answer.text for answer in answers)


def test_tool_run_and_tool_show_say_what_only_a_person_sets_and_with_which_command(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])
    how = (
        "You set them with the options of 'semantic-agent alignment judge --with'; 'tool run' "
        "gives judge_pairs what a model would give it, and does not take them."
    )

    shown = runner.invoke(app, ["tool", "show", "judge_pairs", "--project", str(project)])
    as_a_word = runner.invoke(
        app, ["tool", "run", "judge_pairs", "source=cmt", "anew=true", "--project", str(project)]
    )
    as_json = runner.invoke(
        app,
        [
            "tool",
            "run",
            "judge_pairs",
            "--args",
            '{"source": "cmt", "model": "claude"}',
            "--project",
            str(project),
        ],
    )

    # 'tool show' lists the arguments a model is given, and names the others apart.
    assert f"For a person only: model, effort, anew. A model is not shown them. {how}" in (
        shown.output
    )
    assert '"anew"' not in shown.output
    # 'tool run' does not take them, and says in a person's words what does.
    assert (as_a_word.exit_code, as_json.exit_code) == (1, 1)
    assert as_a_word.output == f"Error: 'anew' is for a person only. {how}\n"
    assert as_json.output == f"Error: 'model' is for a person only. {how}\n"
    assert model.sent == []


def test_an_agent_is_told_that_only_the_user_can_put_the_judges_effort_right(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(project, MANIFEST + '\n[agents]\njudge_effort = "minimal"\n')
    model = the_model_is(monkeypatch, [])

    result = ask_as_the_assistant(project, ABOUT_REVIEWER)

    # A model cannot change the settings: it is told so, and what to do.
    assert not result.ok
    assert result.text == (
        "the settings name an effort for judgments that the judging model does not take; "
        "only the user can put that right. Go on without asking for a judgment"
    )
    assert model.sent == []


# ----- which judgment a pair rests on ----------------------------------------------------


def a_judgment(
    about: list[str], answer: dict[str, object], *, minute: int = 0, number: int = 1
) -> Judgment:
    """A kept judgment about these things, with this answer, asked at this minute."""

    return Judgment(
        id=f"j-{number:010d}",
        model="claude",
        model_id="claude-opus-5-5",
        instructions="...",
        question="...",
        answer=answer,
        asked_at=datetime(2026, 12, 14, 9, minute, tzinfo=UTC),
        asked_by="ann",
        about=about,
        seconds=1.0,
        tries=1,
    )


A, X, Y = "urn:one#A", "urn:two#X", "urn:two#Y"


def test_what_a_judgment_chose_is_read_from_its_things_and_its_answer() -> None:
    chose_the_second = a_judgment([A, X, Y], {"candidate": 2, "relation": "narrower"})
    chose_none = a_judgment([A, X, Y], {"candidate": 0})

    assert what_it_chose(chose_the_second) == (Y, "narrower")
    assert what_it_chose(chose_none) == (None, "same")
    # A pair agrees with its judgment if it has that partner and that relation.
    assert agrees(chose_the_second, Y, "narrower")
    assert not agrees(chose_the_second, Y, "same")
    assert not agrees(chose_the_second, X, "narrower")
    assert not agrees(chose_none, X, "same")


def test_of_several_judgments_a_pair_rests_on_the_one_that_says_what_it_says() -> None:
    # The same thing was asked about twice: among two rivals the judge chose
    # X; asked about Y alone, it said that Y is the same.
    among_rivals = a_judgment([A, X, Y], {"candidate": 1, "relation": "same"}, minute=1, number=1)
    about_y = a_judgment([A, Y], {"candidate": 1, "relation": "same"}, minute=0, number=2)
    given = [about_y, among_rivals]  # the oldest first

    # A pair A = Y rests on the judgment that said so, though it is the older ...
    assert judgment_for(A, Y, "same", given) == about_y
    # ... a pair that no judgment agrees with rests on the latest about the two ...
    assert judgment_for(A, Y, "broader", given) == among_rivals
    # ... and a pair with a thing that was never shown rests on none.
    assert judgment_for(A, "urn:two#Z", "same", given) is None


def test_a_judgment_of_another_kind_says_nothing_about_a_pair() -> None:
    # "What is this class to that one?" is another question: its answer has
    # no candidate, and it is neither linked to a pair nor held against one.
    of_another_kind = a_judgment([A, X], {"relation": "subclass", "sure": True})

    assert judgment_for(A, X, "same", [of_another_kind]) is None
    assert agrees(of_another_kind, X, "same")
