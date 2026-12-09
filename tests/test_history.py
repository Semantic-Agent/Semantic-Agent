"""Tests for rebuilding a conversation from its record.

A record holds every step of a chat. ``history_of`` turns it back into a
conversation that can be handed to a provider, which is how a chat is
reopened and how its model is changed. ``answers_owed`` gives the answers
that the model never received. See ``agents/history.py``.
"""

from semantic_agent.agents import Exchange, ToolAnswer, ToolCall, answers_owed, history_of
from semantic_agent.agents.record import CallRecord, Run, StepRecord, new_run


def record_with(*steps: StepRecord) -> Run:
    """Make the record of a chat that holds these steps."""

    run = new_run("assistant", "(chat)", "scripted", "instructions", [])
    run.steps.extend(steps)
    return run


def step(sent: str = "", reply: str = "", *calls: CallRecord, stop: str = "end") -> StepRecord:
    return StepRecord(sent=sent, reply=reply, calls=list(calls), stop=stop, model="scripted")


def call(call_id: str, answer: str, ok: bool | None = True) -> CallRecord:
    return CallRecord(
        id=call_id, name="search_entities", arguments={"text": "x"}, ok=ok, answer=answer
    )


def test_a_plain_conversation_is_rebuilt_step_by_step() -> None:
    record = record_with(step("Hi", "Hello."), step("How are you?", "Well."))

    assert history_of(record) == [
        Exchange(text="Hi", reply="Hello."),
        Exchange(text="How are you?", reply="Well."),
    ]


def test_answers_to_tool_calls_go_with_the_next_exchange() -> None:
    record = record_with(
        step(
            "Find x.",
            "Let me look.",
            call("c1", "class X"),
            call("c2", "nothing", ok=False),
            stop="tools",
        ),
        step("", "Found it."),
    )

    first, second = history_of(record)

    assert first.calls == (
        ToolCall("c1", "search_entities", {"text": "x"}),
        ToolCall("c2", "search_entities", {"text": "x"}),
    )
    # The step that followed carried the answers, and no words of ours.
    assert second.text == ""
    assert second.answers == (ToolAnswer("c1", True, "class X"), ToolAnswer("c2", False, "nothing"))
    assert second.reply == "Found it."


def test_calls_whose_answers_were_never_sent_stay_and_their_answers_are_owed() -> None:
    # The chat was closed right after the model asked for a tool: the tool
    # had run, and its answer was never sent on.
    record = record_with(step("Find x.", "Let me look.", call("c1", "class X"), stop="tools"))

    (only,) = history_of(record)

    # The model is handed the call as it made it, and is owed its answer.
    assert only.reply == "Let me look."
    assert only.calls == (ToolCall("c1", "search_entities", {"text": "x"}),)
    assert answers_owed(record) == [ToolAnswer("c1", True, "class X")]


def test_a_call_that_was_never_carried_out_is_answered_too() -> None:
    never_run = CallRecord(id="c2", name="search_entities", arguments={"text": "y"})
    record = record_with(step("Find x and y.", "", call("c1", "class X"), never_run, stop="tools"))

    # Every call of the last reply gets an answer, in the order of the calls.
    assert answers_owed(record) == [
        ToolAnswer("c1", True, "class X"),
        ToolAnswer("c2", False, "Not run: the person interrupted."),
    ]


def test_nothing_is_owed_when_the_model_had_the_last_word() -> None:
    record = record_with(
        step("Find x.", "", call("c1", "class X"), stop="tools"),
        step("", "Found it."),
    )

    assert answers_owed(record) == []
    assert answers_owed(record_with()) == []


def test_what_was_owed_at_a_refusal_at_the_end_is_still_owed() -> None:
    record = record_with(
        step("Find x.", "", call("c1", "class X"), stop="tools"),
        step("", "", stop="refused"),  # the answer was sent, and refused
    )

    # The refused exchange was not kept, so the conversation ends with the call.
    (only,) = history_of(record)
    assert [made.id for made in only.calls] == ["c1"]
    assert answers_owed(record) == [ToolAnswer("c1", True, "class X")]


def test_a_refused_step_is_left_out() -> None:
    # A refused exchange was not kept in the conversation either.
    record = record_with(
        step("Hi", "Hello."),
        step("Something declined", "", stop="refused"),
        step("Hi again", "Hello again."),
    )

    assert [exchange.text for exchange in history_of(record)] == ["Hi", "Hi again"]


def test_what_was_owed_at_a_refusal_goes_with_the_step_after() -> None:
    record = record_with(
        step("Find x.", "", call("c1", "class X"), stop="tools"),
        step("", "", stop="refused"),  # the answer was sent, and refused
        step("Go on.", "Found it."),  # so it was sent again, with these words
    )

    _first, second = history_of(record)

    assert second.text == "Go on."
    assert second.answers == (ToolAnswer("c1", True, "class X"),)


def test_records_made_before_call_ids_were_kept_still_work() -> None:
    record = record_with(
        step("Find x.", "", call("", "class X"), stop="tools"),
        step("", "Found it."),
    )

    first, second = history_of(record)

    # An id is made up; what matters is that the call and its answer share it.
    assert first.calls[0].id == second.answers[0].call_id == "call_1_1"


def test_an_empty_record_gives_an_empty_history() -> None:
    assert history_of(record_with()) == []
