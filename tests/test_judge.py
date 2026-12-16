"""Tests for a judgment: one question to a model, one checked answer, kept (``agents/judge.py``).

The model is given one tool, ``answer``, and must call it. The program
checks the call, sends a wrong one back, and keeps a right one as a record.
Asked again in the same way, the kept answer is given and nothing is sent.
A scripted model stands in for a real one.
"""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.agents.judge import (
    ANSWER,
    Judgment,
    JudgmentError,
    JudgmentStore,
    judge,
    judgment_id,
)
from semantic_agent.agents.provider import Reply
from semantic_agent.agents.scripted import ScriptedProvider, calls, says

INSTRUCTIONS = "You compare two things."
QUESTION = "Is a Reviewer a Referee?"


class YesOrNo(BaseModel):
    """The form of the answer in these tests."""

    same: bool = Field(description="True if the two mean the same.")
    reason: str = Field(description="One sentence that says why.")


YES = (ANSWER, {"same": True, "reason": "Both review papers."})
NO = (ANSWER, {"same": False, "reason": "A referee judges a match."})


def ask(
    model: ScriptedProvider, folder: Path, *, question: str = QUESTION, **more: object
) -> tuple[YesOrNo, Judgment, bool]:
    """Ask the scripted model the question of these tests, as the model 'claude' at medium."""

    return judge(
        model,
        INSTRUCTIONS,
        question,
        YesOrNo,
        store=JudgmentStore(folder),
        model="claude",
        effort=more.pop("effort", "medium"),  # type: ignore[arg-type]
        asked_by="ann",
        **more,  # type: ignore[arg-type]
    )


# ----- asking ----------------------------------------------------------------------------


def test_a_judgment_asks_once_and_gives_a_checked_answer(tmp_path: Path) -> None:
    model = ScriptedProvider([calls(YES)])

    answer, judgment, kept_already = ask(model, tmp_path)

    assert answer == YesOrNo(same=True, reason="Both review papers.")
    assert not kept_already
    # The model was given the instructions, the question, and one tool:
    # `answer`, whose arguments are the form of the answer.
    assert model.instructions == INSTRUCTIONS
    assert [sent.text for sent in model.sent] == [QUESTION]
    (tool,) = model.tools
    assert tool.name == "answer"
    assert tool.schema == YesOrNo.model_json_schema()
    assert judgment.tries == 1


def test_a_judgment_is_kept_as_a_record(tmp_path: Path) -> None:
    model = ScriptedProvider([calls(YES)])

    _answer, judgment, _kept = ask(model, tmp_path)

    # One file, named by the judgment's id.
    assert [path.name for path in tmp_path.iterdir()] == [f"{judgment.id}.json"]
    assert JudgmentStore(tmp_path).all() == [judgment]
    # It says exactly what was asked, of which model, and what it answered.
    assert (judgment.model, judgment.model_id, judgment.effort) == ("claude", "scripted", "medium")
    assert (judgment.instructions, judgment.question) == (INSTRUCTIONS, QUESTION)
    assert judgment.answer == {"same": True, "reason": "Both review papers."}
    assert judgment.asked_by == "ann"
    assert judgment.id == judgment_id(
        "scripted", "medium", INSTRUCTIONS, QUESTION, YesOrNo.model_json_schema()
    )


# ----- an answer that is kept ------------------------------------------------------------


def test_asked_again_the_kept_answer_is_given_and_nothing_is_sent(tmp_path: Path) -> None:
    first = ScriptedProvider([calls(YES)])
    ask(first, tmp_path)
    # A model with no reply left: any request to it would fail.
    second = ScriptedProvider([])

    answer, judgment, kept_already = ask(second, tmp_path)

    assert kept_already
    assert answer == YesOrNo(same=True, reason="Both review papers.")
    assert second.sent == []
    assert JudgmentStore(tmp_path).all() == [judgment]


def test_anew_asks_again_and_the_new_answer_takes_the_place_of_the_old(tmp_path: Path) -> None:
    ask(ScriptedProvider([calls(YES)]), tmp_path)
    model = ScriptedProvider([calls(NO)])

    answer, judgment, kept_already = ask(model, tmp_path, anew=True)

    assert not kept_already
    assert answer.same is False
    assert len(model.sent) == 1
    # Still one record: it has the same id, since the same thing was asked.
    assert JudgmentStore(tmp_path).all() == [judgment]


def test_another_model_effort_or_question_is_another_judgment(tmp_path: Path) -> None:
    _answer, first, _kept = ask(ScriptedProvider([calls(YES)]), tmp_path)

    another_model = ScriptedProvider([calls(NO)], model="another")
    _answer, by_another_model, kept = ask(another_model, tmp_path)
    assert not kept
    _answer, at_another_effort, kept = ask(ScriptedProvider([calls(NO)]), tmp_path, effort="high")
    assert not kept
    _answer, about_another, kept = ask(
        ScriptedProvider([calls(NO)]), tmp_path, question="Is a Paper a Poster?"
    )
    assert not kept

    ids = {first.id, by_another_model.id, at_another_effort.id, about_another.id}
    assert len(ids) == 4
    assert len(JudgmentStore(tmp_path).all()) == 4


# ----- an answer that is not right -------------------------------------------------------


def test_an_answer_of_the_wrong_form_is_sent_back(tmp_path: Path) -> None:
    model = ScriptedProvider([calls((ANSWER, {"same": "perhaps"})), calls(YES)])

    answer, judgment, _kept = ask(model, tmp_path)

    assert answer.same is True
    assert judgment.tries == 2
    # The model was told what was wrong, as the answer to its call.
    (back,) = model.sent[1].answers
    assert not back.ok
    assert back.text.startswith("Your answer does not have the right form (")
    assert "reason: Field required" in back.text


class Numbers(BaseModel):
    """An answer with a list in it, and a text."""

    model_config = ConfigDict(extra="forbid")

    numbers: list[int]
    reason: str


def ask_for_numbers(
    model: ScriptedProvider, folder: Path, **more: object
) -> tuple[Numbers, Judgment, bool]:
    return judge(
        model,
        "Be brief.",
        "Which numbers?",
        Numbers,
        store=JudgmentStore(folder),
        model="scripted",
        effort=None,
        asked_by="a test",
        **more,  # type: ignore[arg-type]
    )


def test_a_list_that_came_as_a_text_is_read_and_not_asked_for_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model = ScriptedProvider([calls((ANSWER, {"numbers": "[1, 2]", "reason": "[3]"}))])

    with caplog.at_level("DEBUG", logger="semantic_agent"):
        answer, judgment, _kept = ask_for_numbers(model, tmp_path)

    assert answer.numbers == [1, 2]
    # What was asked for as a text stays a text, whatever it looks like.
    assert answer.reason == "[3]"
    assert judgment.tries == 1
    assert judgment.answer == {"numbers": [1, 2], "reason": "[3]"}
    assert "an answer had 'numbers' as a text; it was read as the list" in caplog.text


@pytest.mark.parametrize(
    ("numbers", "kind"),
    [
        pytest.param("one and two", "a text of 11 characters", id="a text that is no list"),
        pytest.param('["a secret"]', "a text of 8 characters", id="a list of the wrong things"),
        pytest.param({"item": [1]}, "an object with 1 field(s)", id="an object"),
        pytest.param("[" * 100_000, "a text of 100000 characters", id="brackets without end"),
    ],
)
def test_what_cannot_be_read_is_sent_back_and_the_log_says_what_kind_it_was(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, numbers: object, kind: str
) -> None:
    wrong = calls((ANSWER, {"numbers": numbers, "reason": "-"}))
    right = calls((ANSWER, {"numbers": [1], "reason": "-"}))

    with caplog.at_level("DEBUG", logger="semantic_agent"):
        _answer, judgment, _kept = ask_for_numbers(ScriptedProvider([wrong, right]), tmp_path)

    assert judgment.tries == 2
    assert f"came as {kind}" in caplog.text
    assert "a secret" not in caplog.text


class Groups(BaseModel):
    """An answer with lists in a list."""

    model_config = ConfigDict(extra="forbid")

    groups: list[Numbers]


def test_a_list_as_a_text_inside_another_is_read_too(tmp_path: Path) -> None:
    inner = '[{"numbers": "[1, 2]", "reason": "-"}]'
    sent = {"groups": inner}
    model = ScriptedProvider([calls((ANSWER, sent))])

    answer, judgment, _kept = judge(
        model,
        "Be brief.",
        "Which groups?",
        Groups,
        store=JudgmentStore(tmp_path),
        model="scripted",
        effort=None,
        asked_by="a test",
    )

    assert answer.groups[0].numbers == [1, 2]
    assert judgment.tries == 1
    # What the model sent stays as it was: the conversation goes on with it.
    assert sent == {"groups": inner}


@pytest.mark.parametrize(
    "wrapped",
    [
        pytest.param({"numbers": [1, 2]}, id="once more"),
        pytest.param({"numbers": {"numbers": [1, 2]}}, id="twice more"),
        pytest.param({"numbers": "[1, 2]"}, id="and a text inside"),
        pytest.param('{"numbers": [1, 2]}', id="and the whole of it a text"),
    ],
)
def test_a_list_that_was_wrapped_once_too_often_is_taken_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, wrapped: object
) -> None:
    sent = {"numbers": wrapped, "reason": "-"}
    as_it_was = json.dumps(sent)
    model = ScriptedProvider([calls((ANSWER, sent))])

    with caplog.at_level("DEBUG", logger="semantic_agent"):
        answer, judgment, _kept = ask_for_numbers(model, tmp_path)

    assert answer.numbers == [1, 2]
    assert judgment.tries == 1
    assert "an answer had 'numbers' wrapped in an object once more" in caplog.text
    assert json.dumps(sent) == as_it_was


def test_an_object_with_anything_else_in_it_is_not_taken_apart(tmp_path: Path) -> None:
    # What else it holds may be what the model meant: it is asked again.
    two_things = {"numbers": [1, 2], "reason": "Only one of them."}
    model = ScriptedProvider(
        [
            calls((ANSWER, {"numbers": two_things, "reason": "-"})),
            calls((ANSWER, {"numbers": [1], "reason": "-"})),
        ]
    )

    answer, judgment, _kept = ask_for_numbers(model, tmp_path)

    assert answer.numbers == [1]
    assert judgment.tries == 2


def test_names_that_a_model_made_up_are_not_in_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    made_up = {"numbers": [1], "reason": "-", "I think that Ann": "is ill"}
    model = ScriptedProvider(
        [calls((ANSWER, made_up)), calls((ANSWER, {"numbers": [1], "reason": "-"}))]
    )

    with caplog.at_level("DEBUG", logger="semantic_agent"):
        ask_for_numbers(model, tmp_path)

    assert "a field in the answer that was not asked for came as a text of 6 characters" in (
        caplog.text
    )
    assert "Ann" not in caplog.text
    (back,) = model.sent[1].answers
    assert "a field in the answer that was not asked for" in back.text


def test_a_list_that_came_as_a_text_is_still_checked_by_the_caller(tmp_path: Path) -> None:
    model = ScriptedProvider(
        [
            calls((ANSWER, {"numbers": "[9]", "reason": "-"})),
            calls((ANSWER, {"numbers": "[1]", "reason": "-"})),
        ]
    )

    def no_nine(answer: Numbers) -> str | None:
        return "Not 9." if 9 in answer.numbers else None

    answer, judgment, _kept = ask_for_numbers(model, tmp_path, check=no_nine)

    assert answer.numbers == [1]
    assert judgment.tries == 2


def test_words_in_place_of_the_tool_are_sent_back(tmp_path: Path) -> None:
    model = ScriptedProvider([says("I think they are the same."), calls(YES)])

    _answer, judgment, _kept = ask(model, tmp_path)

    assert judgment.tries == 2
    assert model.sent[1].text == "Answer with one call of the tool `answer`, and nothing else."


def test_the_caller_may_refuse_an_answer_of_the_right_form(tmp_path: Path) -> None:
    model = ScriptedProvider([calls(NO), calls(YES)])

    def only_yes(answer: YesOrNo) -> str | None:
        return None if answer.same else "It must be yes."

    answer, judgment, _kept = ask(model, tmp_path, check=only_yes)

    assert answer.same is True
    assert judgment.tries == 2
    assert model.sent[1].answers[0].text == (
        "Your answer was not accepted: It must be yes. Call `answer`."
    )


def test_after_three_wrong_answers_the_judgment_is_not_made(tmp_path: Path) -> None:
    wrong = calls((ANSWER, {"same": "perhaps"}))
    model = ScriptedProvider([wrong, wrong, wrong])

    with pytest.raises(JudgmentError, match="no answer of the right form in 3 tries"):
        ask(model, tmp_path)

    # Nothing is kept of it.
    assert JudgmentStore(tmp_path).all() == []


def test_a_model_that_declines_makes_no_judgment(tmp_path: Path) -> None:
    declined = Reply(text="", calls=(), stop="refused", model="scripted")

    with pytest.raises(JudgmentError, match="the model declined to answer"):
        ask(ScriptedProvider([declined]), tmp_path)


# ----- the store -------------------------------------------------------------------------


def test_a_file_that_is_no_judgment_is_said(tmp_path: Path) -> None:
    (tmp_path / "j-0123456789.json").write_text('{"id": "j-0123456789"}', encoding="utf-8")

    with pytest.raises(JudgmentError, match="is not a judgment as this version writes them"):
        JudgmentStore(tmp_path).find("j-0123456789")


def test_only_an_id_of_the_right_form_is_looked_up(tmp_path: Path) -> None:
    store = JudgmentStore(tmp_path)

    # Not an id: no file is touched, and nothing is found.
    assert store.find("../secrets") is None
    assert store.find("j-xyz") is None
    assert store.all() == []


# ----- what a record says beside the answer ----------------------------------------------


def test_a_record_keeps_the_doubt_and_what_the_question_was_about(tmp_path: Path) -> None:
    model = ScriptedProvider([calls(YES)])

    _answer, judgment, _kept = ask(
        model, tmp_path, doubt="The names differ.", about=["urn:a", "urn:b"]
    )

    # Both are kept, and neither is sent: the model sees the question alone.
    assert (judgment.doubt, judgment.about) == ("The names differ.", ["urn:a", "urn:b"])
    assert "The names differ." not in model.sent[0].text
    assert JudgmentStore(tmp_path).find(judgment.id) == judgment


def test_a_kept_answer_given_to_another_asker_says_so_in_its_record(tmp_path: Path) -> None:
    store = JudgmentStore(tmp_path)
    ask(ScriptedProvider([calls(YES)]), tmp_path)  # asked first by ann

    def asked_by(asker: str) -> Judgment:
        _answer, judgment, kept_already = judge(
            ScriptedProvider([]),
            INSTRUCTIONS,
            QUESTION,
            YesOrNo,
            store=store,
            model="claude",
            effort="medium",
            asked_by=asker,
        )
        assert kept_already
        return judgment

    asked_by("agent matcher, run r-0000000001")
    asked_by("agent matcher, run r-0000000001")  # the same asker again: written once
    again_by_ann = asked_by("ann")  # the first asker is not written a second time

    kept = store.find(again_by_ann.id)
    assert kept is not None
    assert (kept.asked_by, kept.also_given_to) == ("ann", ["agent matcher, run r-0000000001"])
    assert kept.was_given_to("ann")
    assert kept.was_given_to("agent matcher, run r-0000000001")
    assert not kept.was_given_to("somebody else")
