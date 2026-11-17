"""Tests for rebuilding a conversation from its record.

A record holds every step of a chat. ``history_of`` turns it back into a
conversation that can be handed to a provider, which is how a chat is
reopened and how its model is changed. See ``agents/history.py``.
"""

from semantic_agent.agents import Exchange, ToolAnswer, ToolCall, history_of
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


def test_the_history_ends_where_nothing_is_owed() -> None:
    # The chat was closed right after the model asked for a tool: its answer
    # was never sent on.
    record = record_with(step("Find x.", "Let me look.", call("c1", "class X"), stop="tools"))

    (only,) = history_of(record)

    assert only.reply == "Let me look."
    assert only.calls == ()  # a conversation cannot go on from the middle of a tool call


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
