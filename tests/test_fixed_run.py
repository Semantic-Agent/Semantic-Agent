"""Tests for the fixed run: ``alignment match A B --method judgments``.

It does three steps in a set order: the candidates by words, a judgment by
a model for every thing that has candidates, and an alignment of the pairs
the model chose, one partner each. No model decides what is done next. A
scripted model stands in for a real one.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import progress_in, without_progress
from semantic_agent.agents import AGENTS
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import Alignment, AlignmentStore
from semantic_agent.cli import app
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

# Two small ontologies. Four classes of the first have candidates by words in
# the second, and they are judged in this order:
#
#     Author      Regular_author
#     Co_author   Regular_author    (the same candidate as Author's)
#     Paper       Paper, Paper_award    (Paper = Paper is an easy pair)
#     Person      Person                (an easy pair)
#
# Reviewer has no candidate: its partner, Referee, shares no word with it.
CMT_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/cmt#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Co_author a owl:Class ; rdfs:subClassOf :Person .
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

FIRST_LINE = "Judging with model 'claude' (claude-opus-5-5, at Anthropic): "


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


# What the model answers for Author, Co_author, Paper and Person, in that
# order, in most of these tests: every rule of the run shows in them.
FOUR_ANSWERS = [
    answer(1, "An author is a regular author."),
    answer(1, "Perhaps also a regular author.", sure=False),
    answer(0, "Not this paper."),
    answer(1, "The top class of people in both."),
]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the two ontologies, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(tmp_path, MANIFEST)
    return tmp_path


def the_model_is(monkeypatch: pytest.MonkeyPatch, replies: list[object]) -> ScriptedProvider:
    """Let the run reach a scripted model in place of a real one, and return it."""

    model = ScriptedProvider(list(replies))  # type: ignore[arg-type]
    made_with: list[object] = []

    def make(config: object, *, report: object) -> ScriptedProvider:
        made_with.append(config)
        return model

    monkeypatch.setattr("semantic_agent.agents.providers.provider_for", make)
    model.made_with = made_with  # type: ignore[attr-defined]
    return model


def match(project: Path, *words: str) -> tuple[int, list[str]]:
    """Run ``alignment match cmt conference --method judgments WORDS``; return status and lines.

    The lines of progress are left out (``match_with_progress`` gives them).
    """

    status, lines = match_with_progress(project, *words)
    return status, without_progress(lines)


def match_with_progress(project: Path, *words: str) -> tuple[int, list[str]]:
    """Do what ``match`` does, and return every line that was printed."""

    result = runner.invoke(
        app,
        [
            "alignment",
            "match",
            "cmt",
            "conference",
            "--method",
            "judgments",
            *words,
            "--by",
            "ann",
            "--project",
            str(project),
        ],
    )
    return result.exit_code, result.output.splitlines()


def the_alignments(project: Path) -> list[Alignment]:
    """The alignments the project holds, the oldest first."""

    return AlignmentStore(Workspace.load(project).alignments_dir).all()


# ----- the run ---------------------------------------------------------------------------


def test_the_run_keeps_the_pairs_the_model_chose_one_partner_each(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)

    code, lines = match(project)

    (alignment,) = the_alignments(project)
    assert code == 0
    assert lines == [
        # Before anything is sent, it says where the data goes.
        FIRST_LINE + "at most 50 new judgments.",
        "cmt -> conference: 4 things judged, 0 answers were kept already; 2 pairs (2 same, "
        "0 narrower, 0 broader), 0 of them not sure; 1 with none; 1 lost their partner to a "
        "stronger pair; 1 had no candidate",
        # Author and Co_author chose the same class: the stronger pair keeps it.
        "  Co_author chose Regular_author, which Author keeps",
        f"Kept alignment {alignment.id}: cmt -> conference, 2 pairs, each proposed. "
        f"See it with 'semantic-agent alignment show {alignment.id}'",
    ]
    assert (alignment.method, alignment.created_by) == ("by judgments", "ann")
    assert [(pair.source, pair.target) for pair in alignment.pairs] == [
        (CMT + "Author", CONFERENCE + "Regular_author"),
        (CMT + "Person", CONFERENCE + "Person"),
    ]
    # A person decides on every pair: the run accepts nothing.
    assert {pair.status for pair in alignment.pairs} == {"proposed"}


def test_each_answer_is_shown_as_it_comes_with_its_place(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)

    _code, lines = match_with_progress(project, "--max-judgments", "3")

    # A line for each thing when its answer is back, in full, after the line
    # that says where the data goes. The fourth thing is not reached, and
    # has none.
    kept = JudgmentStore(Workspace.load(project).judgments_dir).all()
    author, co_author, paper = (judgment.id for judgment in kept)
    assert lines[:4] == [
        FIRST_LINE + "at most 3 new judgments.",
        f'  1 of 4  class Author: = Regular_author  sure  "An author is a regular author."'
        f"  ({author})",
        "  2 of 4  class Co_author: = Regular_author  not sure  "
        f'"Perhaps also a regular author."  ({co_author})',
        f'  3 of 4  class Paper: none  sure  "Not this paper."  ({paper})',
    ]
    assert progress_in(lines) == lines[1:4]


def test_the_confidence_of_a_pair_says_what_speaks_for_it(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Author: sure. Co_author: narrower, so it is no rival. Paper: not sure,
    # though the names are equal. Person: sure, and the names are equal.
    the_model_is(
        monkeypatch,
        [
            answer(1, "An author is a regular author."),
            answer(1, "A co-author is one kind of author.", relation="narrower"),
            answer(1, "Perhaps the same paper.", sure=False),
            answer(1, "The top class of people in both."),
        ],
    )

    _code, lines = match(project)

    (alignment,) = the_alignments(project)
    author, co_author, paper, person = alignment.pairs
    judgments = {
        one.about[0]: one.id for one in JudgmentStore(Workspace.load(project).judgments_dir).all()
    }
    assert (author.found_by, author.confidence) == ("by a judgment", 0.8)
    assert (paper.found_by, paper.confidence) == ("by a judgment, not sure", 0.6)
    assert (person.found_by, person.confidence) == ("by a judgment and equal names", 0.95)
    # Each pair names the judgment it rests on, and has its reason. The
    # model's own number is kept and not used.
    assert author.based_on == judgments[CMT + "Author"]
    assert author.reason == "An author is a regular author."
    assert (author.model_confidence, paper.model_confidence) == (0.9, 0.4)
    # An answer "narrower" is a pair with that relation. The model was sure
    # of it; equal names would speak for "same" only, so it is never 0.95.
    assert (co_author.relation, co_author.found_by, co_author.confidence) == (
        "narrower",
        "by a judgment",
        0.8,
    )
    assert "4 pairs (3 same, 1 narrower, 0 broader), 1 of them not sure" in lines[1]


# What the model answers where two things are narrower than one class, and
# one of them at the same time rivals a "same" pair: Author and Co_author
# both choose Regular_author, the one as the same, the other as narrower.
WITH_NARROWER = [
    answer(1, "An author is a regular author."),
    answer(1, "A co-author is one kind of regular author.", relation="narrower"),
    answer(2, "An award is given for a paper.", relation="broader", sure=False),
    answer(1, "The top class of people in both."),
]


def test_narrower_and_broader_pairs_are_kept_and_do_not_compete_for_a_partner(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, WITH_NARROWER)

    _code, lines = match(project)

    (alignment,) = the_alignments(project)
    # Regular_author is the same as Author, and Co_author is narrower than
    # it: the two pairs stand side by side, and nothing lost its partner.
    assert [(pair.source, pair.relation, pair.target) for pair in alignment.pairs] == [
        (CMT + "Author", "same", CONFERENCE + "Regular_author"),
        (CMT + "Co_author", "narrower", CONFERENCE + "Regular_author"),
        (CMT + "Paper", "broader", CONFERENCE + "Paper_award"),
        (CMT + "Person", "same", CONFERENCE + "Person"),
    ]
    assert lines[1] == (
        "cmt -> conference: 4 things judged, 0 answers were kept already; 4 pairs (2 same, "
        "1 narrower, 1 broader), 1 of them not sure; 0 with none; 0 lost their partner to a "
        "stronger pair; 1 had no candidate"
    )
    # A broader pair the model is not sure of has the lower confidence.
    assert (alignment.pairs[2].found_by, alignment.pairs[2].confidence) == (
        "by a judgment, not sure",
        0.6,
    )


def test_same_only_leaves_narrower_and_broader_pairs_out_and_says_so(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, WITH_NARROWER)

    _code, lines = match(project, "--same-only")

    (alignment,) = the_alignments(project)
    assert {pair.relation for pair in alignment.pairs} == {"same"}
    assert [pair.source for pair in alignment.pairs] == [CMT + "Author", CMT + "Person"]
    # What the option left out is counted, so that it is not taken for "none".
    assert lines[1].endswith(
        "2 pairs (2 same, 0 narrower, 0 broader), 0 of them not sure; 0 with none; 0 lost "
        "their partner to a stronger pair; 1 had no candidate; 2 chosen as narrower or "
        "broader and left out (--same-only)"
    )


def test_asked_again_without_same_only_the_kept_answers_give_the_other_pairs_for_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, WITH_NARROWER)
    match(project, "--same-only")

    again = the_model_is(monkeypatch, [])
    _code, lines = match(project)

    # Nothing is sent: the judgments hold the relation the model chose.
    assert again.sent == []
    assert "4 answers were kept already; 4 pairs (2 same, 1 narrower, 1 broader)" in lines[1]


def test_where_nothing_is_the_same_same_only_keeps_no_alignment(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [answer(1, "One kind of it.", relation="narrower")] * 4)

    _code, lines = match(project, "--same-only")

    assert lines[-1] == "The model chose no candidate as the same: no alignment was kept."
    assert the_alignments(project) == []


def test_a_model_is_told_what_same_only_left_out_in_its_own_word(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, WITH_NARROWER)

    result = run_the_tool(project, same_only=True)

    assert result.ok
    assert "2 chosen as narrower or broader and left out (same_only)" in result.text


def test_an_easy_pair_the_model_does_not_choose_is_not_kept(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)

    match(project)

    # By words alone Paper = Paper would be kept. Here the judgment decides.
    (alignment,) = the_alignments(project)
    assert CMT + "Paper" not in {pair.source for pair in alignment.pairs}


def test_of_two_pairs_with_the_same_confidence_the_higher_score_by_words_keeps_the_partner(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both are sure. "Author" has one word, and shares it; "Co_author" has
    # two and shares one: Author's score by words is the higher.
    the_model_is(
        monkeypatch,
        [
            answer(1, "An author is a regular author."),
            answer(1, "A co-author is a regular author."),
            answer(0, "Not this paper."),
            answer(0, "Not this person."),
        ],
    )

    _code, lines = match(project)

    (alignment,) = the_alignments(project)
    assert [pair.source for pair in alignment.pairs] == [CMT + "Author"]
    assert "  Co_author chose Regular_author, which Author keeps" in lines


def test_no_alignment_is_kept_where_the_model_chooses_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, [answer(0, "No.")] * 4)

    code, lines = match(project)

    assert code == 0
    assert lines[-1] == "The model chose no candidate at all: no alignment was kept."
    assert the_alignments(project) == []


# ----- the limit -------------------------------------------------------------------------


def test_a_run_that_reaches_the_limit_keeps_no_alignment_and_a_second_goes_on(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = the_model_is(monkeypatch, FOUR_ANSWERS[:3])
    code, lines = match(project, "--max-judgments", "3")

    # Three of four things are judged. An alignment of this method is always
    # a whole one, so none is kept yet.
    assert code == 0
    assert lines == [
        FIRST_LINE + "at most 3 new judgments.",
        "cmt -> conference: 3 things judged, 0 answers were kept already; 1 is left: the limit "
        "of 3 new judgments in one call was reached.",
        "No alignment is kept yet. Run it again to go on: what is judged is kept.",
    ]
    assert the_alignments(project) == []
    assert len(first.sent) == 3

    second = the_model_is(monkeypatch, FOUR_ANSWERS[3:])
    code, lines = match(project, "--max-judgments", "3")

    # The second run asks about the one thing that was left, and keeps the alignment.
    assert len(second.sent) == 1
    assert lines[1].startswith(
        "cmt -> conference: 4 things judged, 3 answers were kept already; 2 pairs"
    )
    assert len(the_alignments(project)) == 1


def test_asked_anew_every_thing_must_fit_into_the_one_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Asked anew, a run that stopped at the limit could not be gone on with:
    # asked anew again it would ask the same first things, and without it
    # new answers would be mixed with old ones. So it is refused at once.
    model = the_model_is(monkeypatch, [])

    code, lines = match(project, "--max-judgments", "2", "--anew")

    assert code == 1
    assert lines == [
        "Error: asked anew, every thing is asked again in one call: 4 things have "
        "candidates, and one call makes at most 2 new judgments. Name a part of the "
        "ontology, or raise the limit with --max-judgments 4"
    ]
    assert model.sent == []
    assert the_alignments(project) == []


def test_asked_anew_within_the_limit_every_thing_is_asked_again(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)
    match(project)

    again = the_model_is(monkeypatch, FOUR_ANSWERS)
    code, lines = match(project, "--anew")

    assert code == 0
    assert len(again.sent) == 4
    assert "4 things judged, 0 answers were kept already" in lines[1]


# ----- a part, the model, the method "words" ---------------------------------------------


def test_a_part_of_an_ontology_can_be_matched_by_judgments(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Person and its descendants: Author, Co_author, Person. Paper is not asked about.
    model = the_model_is(monkeypatch, [FOUR_ANSWERS[0], FOUR_ANSWERS[1], FOUR_ANSWERS[3]])

    _code, lines = match(project, "--source-root", "Person")

    (alignment,) = the_alignments(project)
    assert len(model.sent) == 3
    assert lines[1].startswith("cmt (Person and its descendants) -> conference: 3 things judged")
    # The alignment says which part it was made for.
    assert alignment.source_root == CMT + "Person"
    assert "cmt (Person and its descendants) -> conference, 2 pairs" in lines[-1]


def test_the_model_and_the_effort_can_be_named_for_one_run(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, FOUR_ANSWERS)

    _code, lines = match(project, "--effort", "low")

    assert lines[0] == (
        "Judging with model 'claude' (claude-opus-5-5, at Anthropic), effort low: "
        "at most 50 new judgments."
    )
    assert model.made_with[0].effort == "low"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("words", "named"),
    [
        (["--model", "claude"], "--model"),
        (["--effort", "low"], "--effort"),
        (["--max-judgments", "3"], "--max-judgments"),
        (["--limit", "3"], "--limit"),
        (["--anew"], "--anew"),
    ],
)
def test_what_is_for_a_method_that_asks_a_model_is_refused_with_the_method_words(
    project: Path, monkeypatch: pytest.MonkeyPatch, words: list[str], named: str
) -> None:
    model = the_model_is(monkeypatch, [])

    result = runner.invoke(
        app,
        [
            "alignment",
            "match",
            "cmt",
            "conference",
            "--method",
            "words",
            *words,
            "--project",
            str(project),
        ],
    )

    assert result.exit_code == 1
    assert result.output == (
        f'Error: {named} is for the methods "judgments" and "grouped"; the method "words" asks '
        "no model\n"
    )
    # Nothing was asked, and nothing was kept.
    assert model.sent == []
    assert the_alignments(project) == []


def test_same_only_is_taken_with_the_method_words_too(project: Path) -> None:
    # By words every pair means the same already: the option changes
    # nothing there, and is not refused as the options of a judgment are.
    result = runner.invoke(
        app,
        [
            "alignment",
            "match",
            "cmt",
            "conference",
            "--method",
            "words",
            "--same-only",
            "--project",
            str(project),
        ],
    )

    assert result.exit_code == 0, result.output
    (alignment,) = the_alignments(project)
    assert {pair.relation for pair in alignment.pairs} == {"same"}


# ----- the tool --------------------------------------------------------------------------


def run_the_tool(project: Path, context: ToolContext | None = None, **more: object) -> ToolResult:
    """Call ``match_ontologies`` with the method "judgments", as a model does."""

    context = context or ToolContext(workspace=Workspace.load(project), caller="assistant")
    arguments = {"source": "cmt", "target": "conference", "method": "judgments", **more}
    return default_registry().run(context, "match_ontologies", arguments)


def test_the_tool_is_free_and_the_assistants_and_not_the_matchers() -> None:
    tool = default_registry().find("match_ontologies")

    assert tool is not None
    assert (tool.effect, tool.command) == ("propose", "alignment match")
    # Free in every mode, as judge_candidates is: the limit guards the cost.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    assert "match_ontologies" in AGENTS["assistant"].tools
    # The matcher judges pairs itself: it has no tool that matches for it.
    assert "match_ontologies" not in AGENTS["matcher"].tools


def test_a_model_is_told_how_to_go_on_in_its_own_words(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS[:1])

    result = run_the_tool(project, max_judgments=1)

    assert result.ok
    assert result.text.splitlines()[-1] == (
        "No alignment is kept yet. Call it again to go on: what is judged is kept."
    )


def test_an_alignment_made_for_an_agent_is_made_under_its_name(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)

    result = run_the_tool(project)

    (alignment,) = the_alignments(project)
    assert result.ok
    assert alignment.created_by == "assistant"
    assert f"See it with show_alignment and the id {alignment.id}" in result.text


def test_another_program_cannot_have_a_model_asked_through_mcp(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = the_model_is(monkeypatch, [])
    through_mcp = ToolContext(
        workspace=Workspace.load(project), caller="a chat program, through MCP", through_mcp=True
    )

    with_judgments = run_the_tool(project, through_mcp)
    by_words = default_registry().run(
        through_mcp,
        "match_ontologies",
        {"source": "cmt", "target": "conference", "method": "words"},
    )

    # The refusal names the rule, and says what the user can do.
    assert not with_judgments.ok
    assert with_judgments.text == (
        'matching with the method "judgments" asks one of the user\'s models, which costs '
        "their money or their plan: it is not run for another program. The user can run "
        "it: semantic-agent alignment match cmt conference --method judgments"
    )
    assert model.sent == []
    # By words no model is asked, so that is still done.
    assert by_words.ok


# ----- how the alignment is shown, and written as a file ---------------------------------


def test_the_alignment_is_shown_with_what_each_pair_rests_on(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)
    match(project)
    (alignment,) = the_alignments(project)

    result = runner.invoke(
        app, ["alignment", "show", alignment.id, "--full", "--project", str(project)]
    )

    shown = result.output.splitlines()
    assert shown[1].startswith("  made by judgments by ann, ")
    assert "  1  Author = Regular_author  0.80  proposed  by a judgment" in shown
    assert "  2  Person = Person          0.95  proposed  by a judgment and equal names" in shown
    assert f"     rests on: {alignment.pairs[0].based_on}" in shown
    assert "     the model's own number: 0.90" in shown


def test_a_judgment_kept_before_it_recorded_its_things_is_not_held_against_a_pair(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A judgment kept before 13 December 2026 does not say which things it
    # was about. A pair that rests on one cannot be compared with it, and
    # must not be shown as kept against it.
    the_model_is(monkeypatch, FOUR_ANSWERS)
    match(project)
    store = JudgmentStore(Workspace.load(project).judgments_dir)
    for judgment in store.all():
        store.save(judgment.model_copy(update={"about": []}))

    # A second run takes the kept answers, as they are now.
    again = the_model_is(monkeypatch, [])
    match(project)
    alignment = the_alignments(project)[-1]
    shown = runner.invoke(
        app, ["alignment", "show", alignment.id, "--project", str(project)]
    ).output

    assert again.sent == []
    assert len(alignment.pairs) == 2
    assert "against" not in shown


def test_a_judgment_asked_anew_since_is_not_held_against_an_older_alignment(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)
    match(project)
    (older,) = the_alignments(project)

    # Asked anew, the model now says that Author has no partner. The new
    # answer is kept under the id the older alignment's pair names.
    the_model_is(monkeypatch, [answer(0, "No."), *FOUR_ANSWERS[1:]])
    match(project, "--anew")
    shown = runner.invoke(app, ["alignment", "show", older.id, "--project", str(project)]).output

    # The older pair rested on the answer of its day, which is gone: nothing
    # is said against it.
    assert "Author = Regular_author" in shown
    assert "against" not in shown


def test_in_an_sssom_table_a_judged_pair_is_matched_by_a_language_model(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS)
    match(project)
    (alignment,) = the_alignments(project)
    table = project / "pairs.sssom.tsv"

    result = runner.invoke(
        app,
        [
            "alignment",
            "export",
            alignment.id,
            "--to",
            str(table),
            "--license",
            "https://creativecommons.org/licenses/by/4.0/",
            "--project",
            str(project),
        ],
    )

    assert result.exit_code == 0, result.output
    rows = [line for line in table.read_text(encoding="utf-8").splitlines() if "Author" in line]
    assert len(rows) == 1
    assert "semapv:LLMBasedMatching" in rows[0]


# ----- in a chat, and the debug log ------------------------------------------------------


def test_the_run_can_be_typed_after_a_slash_in_a_chat(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.cli_chat import run_command_in_chat

    the_model_is(monkeypatch, FOUR_ANSWERS)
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

    chat.handle("/alignment match cmt conference --method judgments")

    text = "\n".join(shown)
    assert "cmt -> conference: 4 things judged" in text
    assert "cmt -> conference, 2 pairs, each proposed" in text


def log_of(project: Path, *words: str) -> str:
    """Run the fixed run with ``--debug``, and return the log it wrote."""

    runner.invoke(
        app,
        [
            "--debug",
            "alignment",
            "match",
            "cmt",
            "conference",
            "--method",
            "judgments",
            *words,
            "--project",
            str(project),
        ],
    )
    logs = sorted(
        (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
        key=lambda file: file.stat().st_mtime_ns,
    )
    return logs[-1].read_text(encoding="utf-8")


def test_the_debug_log_says_what_the_run_kept_and_what_held_it_back(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, FOUR_ANSWERS[:3])
    stopped = log_of(project, "--max-judgments", "3")
    the_model_is(monkeypatch, FOUR_ANSWERS[3:])
    finished = log_of(project)
    (alignment,) = the_alignments(project)

    # A run that stopped: what was held back, and the rule that held it.
    assert (
        "no alignment was kept: 1 thing(s) are not judged yet, since the limit of 3 new "
        "judgments in one call was reached"
    ) in stopped
    # A run that finished: one line with the sum of it.
    lines = [line for line in finished.splitlines() if "by judgments:" in line]
    assert len(lines) == 1
    assert lines[0].endswith(
        "matched 'cmt' with 'conference' by judgments: 2 pair(s) (2 same, 0 narrower, 0 "
        "broader; 1 by a judgment and equal names, 1 by a judgment, 0 by a judgment, not "
        "sure); 0 chosen as narrower or broader and left out; 1 lost their partner to a "
        f"stronger pair; kept as {alignment.id}"
    )
    # What the model was asked and what it answered are not in this log.
    assert "An author is a regular author." not in finished
