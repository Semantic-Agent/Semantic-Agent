"""Tests for the word index (``ontology/index.py``), and for ``search`` on it.

A name is taken apart into words; things are found by the words they share
with what is typed, and each has a score from 0 to 1. These tests go
through how a name is taken apart, what a word weighs, the score, the
beginning of a word, a label in another script, the lines ``search``
prints, and the debug log.
"""

import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology.index import WordIndex, score_as_text, word_index_of, words_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/meet#"

HEAD = """\
@prefix : <http://example.org/meet#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

"""

# Nine things. Of their words, "conference" is in four of them and "member"
# in three; every other word is in one:
#
#     conference   Conference, ConferenceMember, ConferencePaper, ConferenceRoom
#     member       ConferenceMember, Member, hasMember
#     paper, room, of, a, production, 生产, product, has, anna
MEETINGS = (
    HEAD
    + """\
:Conference a owl:Class .
:ConferenceMember a owl:Class ; rdfs:label "member of a conference"@en .
:ConferencePaper a owl:Class .
:ConferenceRoom a owl:Class .
:Member a owl:Class .
:Production a owl:Class ; rdfs:label "生产"@zh .
:Product a owl:Class .
:hasMember a owl:ObjectProperty .
:anna a owl:NamedIndividual , :Member .
"""
)

# What a word weighs that is found in one, in three and in four of the nine.
IN_ONE = math.log(1 + 9 / 1)
IN_THREE = math.log(1 + 9 / 3)
IN_FOUR = math.log(1 + 9 / 4)


def a_project(folder: Path, turtle: str = MEETINGS) -> Path:
    """Make a project with one ontology, ``meetings``, and return its folder."""

    (folder / "meetings.ttl").write_text(turtle, encoding="utf-8")
    write_manifest(folder, '[ontologies.meetings]\nsource = "meetings.ttl"\n')
    return folder


def the_index(folder: Path, turtle: str = MEETINGS) -> WordIndex:
    """Make the project, and return the word index of its ontology."""

    ontology = Workspace.load(a_project(folder, turtle)).load_snapshot("meetings").ontology
    return word_index_of(ontology, "meetings")


def found_by(index: WordIndex, text: str) -> list[tuple[str, str]]:
    """What a search finds: the score as it is written, and the name, best first."""

    return [(score_as_text(one.score), one.iri.removeprefix(NS)) for one in index.search(text)]


def search(folder: Path, *words: str) -> str:
    """Run ``semantic-agent search meetings WORDS`` and return what it prints."""

    result = runner.invoke(app, ["search", "meetings", *words, "--project", str(folder)])
    assert result.exit_code == 0, result.output
    return result.output


# ----- how a text is taken apart into words ----------------------------------------------


@pytest.mark.parametrize(
    ("text", "words"),
    [
        # At a space, "_" and "-"; letters and digits that stand together stay together.
        ("E22_Human-Made_Object", ["e22", "human", "made", "object"]),
        ("P14i_was_performed_by", ["p14i", "was", "performed", "by"]),
        ("E22 Human-Made Object", ["e22", "human", "made", "object"]),
        # At a capital inside a word, also after a digit.
        ("ConferenceMember", ["conference", "member"]),
        ("hasTopping", ["has", "topping"]),
        ("E22Human", ["e22", "human"]),
        # A row of capitals is one word; its last capital starts a word
        # when a small letter follows.
        ("OWLClass", ["owl", "class"]),
        ("hasURL", ["has", "url"]),
        ("CRMsci", ["cr", "msci"]),
        # Every other sign separates words too, and is no word itself.
        ("has topping (of)", ["has", "topping", "of"]),
        ("Person's name", ["person", "s", "name"]),
        ("v7.1", ["v7", "1"]),
        # Accents stay as written; a capital with an accent is a capital.
        # (\u2019 is the curved apostrophe, as the labels of CIDOC-CRM have it.)
        ("Objet élaboré par l\u2019humain", ["objet", "élaboré", "par", "l", "humain"]),
        ("ÉtatCivil", ["état", "civil"]),
        # A text in a script without spaces is one word.
        ("生产", ["生产"]),
        # No letter and no digit: no word.
        ("", []),
        ("-- (_) --", []),
    ],
)
def test_a_text_is_taken_apart_into_words(text: str, words: list[str]) -> None:
    assert words_of(text) == words


# ----- what is indexed, and what a word weighs -------------------------------------------


def test_the_index_holds_the_words_of_every_name_and_label(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    assert len(index.things) == 9
    assert index.words == (
        *("a", "anna", "conference", "has", "member", "of"),
        *("paper", "product", "production", "room", "生产"),
    )
    # A thing is held with its sort, and with the words of its name and of each label.
    member = index.things[NS + "ConferenceMember"]
    assert member.sort == "class"
    assert member.texts == (
        frozenset({"conference", "member"}),
        frozenset({"member", "of", "a", "conference"}),
    )
    assert index.things[NS + "hasMember"].sort == "property"
    assert index.things[NS + "anna"].sort == "individual"


def test_a_thing_with_no_word_in_its_name_is_not_indexed(tmp_path: Path) -> None:
    # An individual whose name is three underscores, and which has no label.
    index = the_index(tmp_path, HEAD + ":Member a owl:Class .\n:___ a owl:NamedIndividual .\n")

    assert list(index.things) == [NS + "Member"]


def test_a_rare_word_weighs_more_than_a_common_one(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    # log(1 + N / n): N things in the ontology, n of them with the word.
    assert index.weight_of("paper") == pytest.approx(IN_ONE)
    assert index.weight_of("member") == pytest.approx(IN_THREE)
    assert index.weight_of("conference") == pytest.approx(IN_FOUR)
    assert index.weight_of("paper") > index.weight_of("member") > index.weight_of("conference")
    # A word the ontology does not hold weighs as a word found once.
    assert index.weight_of("zebra") == pytest.approx(IN_ONE)


# ----- the score -------------------------------------------------------------------------


def test_the_same_words_score_one_whatever_their_order_and_writing(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    for typed in (
        "ConferenceMember",
        "member conference",
        "Conference_Member",
        "MEMBER-conference",
    ):
        best = index.search(typed)[0]
        assert (best.iri, best.score) == (NS + "ConferenceMember", 1.0)


def test_the_score_is_the_weight_shared_over_the_weight_of_all_words(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    # "member" typed, against the two words of ConferenceMember.
    one_of_two = index.score(frozenset({"member"}), frozenset({"conference", "member"}))
    # No word in common.
    none = index.score(frozenset({"paper"}), frozenset({"conference", "member"}))

    assert one_of_two == pytest.approx(IN_THREE / (IN_THREE + IN_FOUR))
    assert none == 0.0


def test_sharing_a_rare_word_scores_more_than_sharing_a_common_one(tmp_path: Path) -> None:
    index = the_index(tmp_path)
    typed = frozenset({"member", "room"})

    # Each name has two words and shares one of the two typed: "room" is in
    # one thing, "member" in three.
    the_rare_one = index.score(typed, frozenset({"conference", "room"}))
    the_common_one = index.score(typed, frozenset({"conference", "member"}))

    assert the_rare_one == pytest.approx(IN_ONE / (IN_ONE + IN_THREE + IN_FOUR))
    assert the_common_one == pytest.approx(IN_THREE / (IN_ONE + IN_THREE + IN_FOUR))
    assert the_rare_one > the_common_one


def test_a_thing_has_the_score_of_its_best_text(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    # The label "member of a conference" has these words; the name has two of them.
    by_label = index.search("member of a conference")[0]
    by_name = index.search("conference member")[0]

    assert (by_label.iri, by_label.score) == (NS + "ConferenceMember", 1.0)
    assert (by_name.iri, by_name.score) == (NS + "ConferenceMember", 1.0)


def test_a_thing_that_shares_one_word_is_found_and_the_best_come_first(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    assert found_by(index, "member") == [
        ("1.00", "Member"),
        ("0.54", "ConferenceMember"),
        ("0.37", "hasMember"),
    ]
    # Nothing shares a word with this.
    assert found_by(index, "zebra") == []


# ----- the beginning of a word -----------------------------------------------------------


def test_the_beginning_of_a_word_counts_at_half(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    # "produc" begins "product" and "production": half. Two things with the
    # same score come in order of their names.
    assert found_by(index, "produc") == [("0.50", "Product"), ("0.50", "Production")]
    # A whole word counts in full; it is also the beginning of the other.
    assert found_by(index, "product") == [("1.00", "Product"), ("0.50", "Production")]
    # Letters from the middle of a word find nothing.
    assert found_by(index, "duct") == []
    assert found_by(index, "ember") == []


def test_a_word_of_a_name_is_paired_with_one_typed_beginning_only(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    # Both begin "production"; the second stays a word of its own, which
    # the name does not have.
    score = index.score(frozenset({"pro", "prod"}), frozenset({"production"}))

    assert score == pytest.approx((IN_ONE / 2) / (IN_ONE + IN_ONE))


def test_a_typed_beginning_is_paired_with_the_heaviest_word_that_begins_so(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    # "con" begins both words; "contribution" is the rarer one (the
    # ontology does not hold it at all), so it is the one that is half shared.
    score = index.score(frozenset({"con"}), frozenset({"conference", "contribution"}))

    assert score == pytest.approx((IN_ONE / 2) / (IN_ONE + IN_FOUR))


# ----- a label in another script ---------------------------------------------------------


def test_a_label_in_chinese_is_one_word_and_is_found(tmp_path: Path) -> None:
    index = the_index(tmp_path)

    assert found_by(index, "生产") == [("1.00", "Production")]
    # Its beginning counts as the beginning of any word does.
    assert found_by(index, "生") == [("0.50", "Production")]


# ----- how a score is written ------------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "written"),
    [
        (1.0, "1.00"),
        (0.5, "0.50"),
        (0.0, "0.00"),
        # Cut after two decimals, not rounded up.
        (0.839, "0.83"),
        (0.996, "0.99"),
        (0.99999999999999, "0.99"),
        # A number the computer holds a little short of what it shows.
        (0.29, "0.29"),
        (0.58, "0.58"),
    ],
)
def test_a_score_is_written_with_two_decimals_and_cut(score: float, written: str) -> None:
    assert score_as_text(score) == written


# ----- the lines of `search` -------------------------------------------------------------


def test_search_prints_one_line_for_each_thing_with_its_score_in_front(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    assert search(project, "member").splitlines() == [
        f"1.00  class  Member  <{NS}Member>",
        f"0.54  class  ConferenceMember  <{NS}ConferenceMember>  labels: member of a conference",
        f"0.37  property  hasMember  <{NS}hasMember>",
    ]
    # The words in another order, and written as one name.
    assert search(project, "MemberConference").splitlines()[0] == (
        f"1.00  class  ConferenceMember  <{NS}ConferenceMember>  labels: member of a conference"
    )
    assert search(project, "anna") == f"1.00  individual  anna  <{NS}anna>\n"
    assert search(project, "produc").splitlines() == [
        f"0.50  class  Product  <{NS}Product>",
        f"0.50  class  Production  <{NS}Production>  labels: 生产",
    ]


def test_search_lists_at_most_as_many_as_the_limit_and_says_how_many_are_left(
    tmp_path: Path,
) -> None:
    project = a_project(tmp_path)

    assert search(project, "conference", "--limit", "2").splitlines() == [
        f"1.00  class  Conference  <{NS}Conference>",
        f"0.45  class  ConferenceMember  <{NS}ConferenceMember>  labels: member of a conference",
        "... and 2 more; raise --limit to see them",
    ]


def test_search_says_so_when_nothing_shares_a_word(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    assert search(project, "zebra") == "Nothing in 'meetings' matches 'zebra'.\n"
    assert search(project, "duct") == "Nothing in 'meetings' matches 'duct'.\n"


def test_search_wants_at_least_one_word(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    # Signs only: there is no word in it.
    result = runner.invoke(app, ["search", "meetings", "(_)", "--project", str(project)])

    assert result.exit_code == 1
    assert result.output == "Error: give at least one word to search for\n"


# ----- the debug log ---------------------------------------------------------------------


def test_the_detailed_debug_log_says_how_large_the_word_index_is(tmp_path: Path) -> None:
    project = a_project(tmp_path)

    def log_of(level: str) -> str:
        runner.invoke(app, [level, "search", "meetings", "member", "--project", str(project)])
        logs = sorted(
            (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
            key=lambda file: file.stat().st_mtime_ns,
        )
        return logs[-1].read_text(encoding="utf-8")

    # A step that only reads, and is quick: a detail.
    assert "word index of 'meetings': 9 things, 11 words (" in log_of("--debug-all")
    assert "word index" not in log_of("--debug")
