"""A judgment: one question to a model, one checked answer, kept.

Matching two ontologies needs hundreds of small decisions: "which of these
five is the same as this one?". Asked inside one long conversation they are
slow, costly and fragile: the conversation fills with descriptions the
model no longer needs, and one confused step spoils the rest. So each
decision is a request of its own, with a small, fresh text: a judgment.

Three parts:

1. ``judge`` asks one question and returns one answer of a given form.
2. ``Judgment`` is the record of it: the text asked, the model, the answer.
3. ``JudgmentStore`` keeps the records, in the project::

       judgments/
           j-3f9a1c0b72.json      one judgment

**How the model is asked for an answer of a fixed form.** It is given one
tool, ``answer``, whose arguments are the form of the answer, and must call
it. That is what every kind of model the program can reach already does
(``provider.py``), so a judgment needs no code of its own in any of them.
The call is checked by the program: its form, and whatever else the caller
wants checked (that a number names a candidate that was shown, say). An
answer that fails is sent back with what is wrong, at most twice. Two slips are
put right here and not sent back, since asking again costs a request: a list
that a model wrote as a text, ``"[1, 2]"`` in place of ``[1, 2]``; and one that
it wrapped once too often, ``{"things": {"things": [1, 2]}}``. In a long run with
a real model the two together made up one answer in five.

**An answer is kept, and given again.** A judgment's id is a fingerprint of
the model, its effort, the instructions, the question and the form of the
answer. Asked again with all of these the same, the kept answer is
returned and nothing is sent: a second run of the same matching costs
nothing. ``anew`` asks again all the same, and the new answer takes the
place of the kept one, under the same id.

**What a record says beside the answer.** Who asked first (``asked_by``),
and who else was given the kept answer later (``also_given_to``): giving
a kept answer to a new asker writes that into the record. What kept an
agent from deciding by itself (``doubt``), which is not sent to the
model. And the things the question was about (``about``), so that a
program can tell what an answer says without reading the question.

A judgment has no conversation and no tools but ``answer``: its
instructions are fixed, and its question holds everything the model needs.

Example::

    class Which(BaseModel):
        candidate: int
        reason: str

    store = JudgmentStore(workspace.judgments_dir)
    answer, judgment, kept_already = judge(
        provider, instructions, question, Which,
        store=store, model="claude", effort="medium", asked_by="command line",
    )
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from copy import deepcopy
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent.agents.provider import ToolAnswer, ToolSpec
from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import describe_problems

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pydantic_core import ErrorDetails

    from semantic_agent.agents.provider import Provider, Reply

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The one tool a model has in a judgment.
ANSWER = "answer"

# How often the model is asked in one judgment: once, and twice more if its
# answer does not have the right form.
TRIES = 3

# How often one answer is put right and checked again: slips can stand one
# inside the other, such as a list as a text with lists in it that are texts.
_MOST_SLIPS = 5

# The form of a judgment's id: "j-" and ten characters of a fingerprint.
# An id becomes a file name, so the store looks up nothing of another form.
_JUDGMENT_ID = re.compile(r"j-[0-9a-f]{10}")


class JudgmentError(SemanticAgentError):
    """A judgment could not be made, or a kept one cannot be read."""


class Judgment(BaseModel):
    """One judgment as it is kept: what was asked, of which model, and what it answered."""

    # Read-only, and an unknown field in a stored file is an error.
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str  # e.g. "j-3f9a1c0b72"; see ``judgment_id``

    # Which model answered: its name in the settings, what its service
    # calls it, and how hard it was told to think ("" if nothing was said).
    model: str
    model_id: str
    effort: str = ""

    # Exactly what was sent: the fixed instructions, and the question.
    instructions: str
    question: str

    # The answer, as the model gave it and the program checked it.
    answer: dict[str, Any]

    asked_at: datetime
    asked_by: str  # a person at the command line, or an agent and its run
    # What kept an agent from deciding by itself, in its own sentence. It is
    # kept and was not sent: the judge answers without it. Empty where a
    # person asked, or a run that asks about every thing.
    doubt: str = ""
    # The things the question is about, by their IRIs, in the order they
    # were shown: for "which of these is the same?", the thing and then its
    # candidates. So a program can tell what an answer was about without
    # reading the question. Empty in a judgment made before 13 December 2026.
    about: list[str] = Field(default_factory=list)
    # Who else asked the same question later and was given this answer from
    # the store, for nothing: each named as ``asked_by`` is.
    also_given_to: list[str] = Field(default_factory=list)

    seconds: float  # how long the model took, all tries together
    tries: int  # 1, or more if an answer had to be sent back
    input_tokens: int = 0
    output_tokens: int = 0

    def was_given_to(self, asker: str) -> bool:
        """Say whether ``asker`` got this answer: by asking first, or later from the store."""

        return asker == self.asked_by or asker in self.also_given_to


def judgment_id(
    model_id: str, effort: str, instructions: str, question: str, form: dict[str, Any]
) -> str:
    """Work out the id of a judgment from everything its answer depends on.

    The same model, effort, instructions, question and form of answer give
    the same id; a change to any of them gives another.
    """

    # (`sort_keys=True` writes the form the same way every time.)
    together = json.dumps(
        [model_id, effort, instructions, question, form], sort_keys=True, ensure_ascii=False
    )
    return "j-" + hashlib.sha256(together.encode("utf-8")).hexdigest()[:10]


class JudgmentStore:
    """Reads and writes the judgment files in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path_of(self, judgment: str) -> Path:
        """Return the file a judgment is, or would be, stored in."""

        return self.folder / f"{judgment}.json"

    def find(self, judgment: str) -> Judgment | None:
        """Return the judgment with this id, or None if none is kept.

        Raises:
            JudgmentError: if the file is there and cannot be read as a judgment.
        """

        if not _JUDGMENT_ID.fullmatch(judgment):
            return None
        path = self.path_of(judgment)
        if not path.is_file():
            return None
        try:
            # (A file that cannot be read is said as a JudgmentError by the reader.)
            return Judgment.model_validate_json(read_text_file(path, JudgmentError))
        except ValidationError as error:
            msg = f"{path} is not a judgment as this version writes them:\n"
            raise JudgmentError(msg + describe_problems(error)) from error

    def save(self, judgment: Judgment) -> None:
        """Write a judgment to its file; one that is there is replaced.

        Raises:
            JudgmentError: if the file cannot be written.
        """

        try:
            # parents=True also creates missing parent folders;
            # exist_ok=True means "no error if the folder is already there".
            self.folder.mkdir(parents=True, exist_ok=True)
            text = judgment.model_dump_json(indent=2) + "\n"
            write_safely(self.path_of(judgment.id), text.encode("utf-8"))
        except OSError as error:
            msg = f"cannot keep the judgment {judgment.id}: {error}"
            raise JudgmentError(msg) from error

    def all(self, *, skip_unreadable: bool = False) -> list[Judgment]:
        """Return every judgment that is kept, the oldest first.

        With ``skip_unreadable``, a file that cannot be read as a judgment is
        passed over and named in the debug log.

        Raises:
            JudgmentError: if a file cannot be read, unless they are passed over.
        """

        if not self.folder.is_dir():
            return []
        found = []
        for path in sorted(self.folder.glob("j-*.json")):
            try:
                one = self.find(path.stem)
            except JudgmentError as error:
                if not skip_unreadable:
                    raise
                log.debug("a judgment file was passed over: %s", error)
                continue
            if one is not None:
                found.append(one)
        return sorted(found, key=lambda one: one.asked_at)


def judge[T: BaseModel](
    provider: Provider,
    instructions: str,
    question: str,
    form: type[T],
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    doubt: str = "",
    about: Sequence[str] = (),
    anew: bool = False,
    check: Callable[[T], str | None] | None = None,
) -> tuple[T, Judgment, bool]:
    """Ask a model one question, and return its answer, the record, and whether it was kept.

    ``form`` is the form of the answer, a pydantic model; the ``[T: BaseModel]``
    after the function's name says that the answer returned is of that very
    model. ``model`` is the
    model's name in the settings and ``effort`` how hard it is told to
    think; both go into the record and into the judgment's id. ``check``
    may refuse an answer of the right form for another reason: it returns
    None, or a sentence that is sent back to the model. ``doubt`` is what
    kept the asker from deciding, and ``about`` the IRIs of the things the
    question is about; both go into the record and are not sent.

    The last of what is returned is True if the answer was kept already and
    nothing was sent.

    Raises:
        JudgmentError: if the model did not give an answer of the right
            form in three tries, refused, or broke off.
        ProviderError: if the model cannot be reached.
    """

    schema = form.model_json_schema()
    judgment = judgment_id(provider.model, effort or "", instructions, question, schema)

    if not anew:
        kept = store.find(judgment)
        if kept is not None:
            # Something looked up on the way: a detail.
            log.log(DETAIL, "judgment %s: the answer is kept already; nothing is sent", kept.id)
            if not kept.was_given_to(asked_by):
                # The record says who else was given the answer, so that a
                # later run can be told what it rested on.
                kept = kept.model_copy(update={"also_given_to": [*kept.also_given_to, asked_by]})
                store.save(kept)
            return form.model_validate(kept.answer), kept, True

    started = monotonic()
    tool = ToolSpec(
        name=ANSWER,
        description="Hand in your answer. Call it once, on its own.",
        schema=schema,
    )
    conversation = provider.start(instructions, [tool])
    reply = conversation.send(question)
    input_tokens = reply.usage.input_tokens
    output_tokens = reply.usage.output_tokens

    answer: T | None = None
    attempt = 0
    for attempt in range(1, TRIES + 1):
        answer, problem = _read(reply, form, check)
        if answer is not None:
            break
        if attempt == TRIES:
            msg = f"the model gave no answer of the right form in {TRIES} tries: {problem}"
            log.debug("judgment %s was not made: %s", judgment, msg)
            raise JudgmentError(msg)
        # Out of the ordinary, so it is in the less detailed log too. (What
        # is wrong is said; what the model wrote is not.)
        log.debug("judgment %s: the answer was sent back (try %d): %s", judgment, attempt, problem)
        # Every call the model made must be answered before it can go on.
        back = [ToolAnswer(call_id=call.id, ok=False, text=problem) for call in reply.calls]
        reply = conversation.send("" if back else problem, back)
        input_tokens += reply.usage.input_tokens
        output_tokens += reply.usage.output_tokens

    assert answer is not None  # (said for the type checker: the loop ends with one, or raises)
    record = Judgment(
        id=judgment,
        model=model,
        model_id=provider.model,
        effort=effort or "",
        instructions=instructions,
        question=question,
        answer=answer.model_dump(),
        asked_at=datetime.now(UTC),
        asked_by=asked_by,
        doubt=doubt,
        about=list(about),
        seconds=round(monotonic() - started, 2),
        tries=attempt,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    store.save(record)
    # A request to a model, and a record written: at the less detailed level.
    log.debug(
        "judgment %s: asked the model '%s' (%d tokens in, %d out, %.2f s, %d try(s)); kept",
        record.id,
        model,
        input_tokens,
        output_tokens,
        record.seconds,
        attempt,
    )
    return answer, record, False


def _read[T: BaseModel](
    reply: Reply, form: type[T], check: Callable[[T], str | None] | None
) -> tuple[T | None, str]:
    """Read a model's reply as an answer; return it, or None and what is wrong with it."""

    if reply.stop == "refused":
        msg = "the model declined to answer"
        raise JudgmentError(msg)
    if reply.stop in ("cut_off", "too_long"):
        msg = "the model's reply broke off before it had answered"
        raise JudgmentError(msg)

    if len(reply.calls) != 1 or reply.calls[0].name != ANSWER:
        return None, f"Answer with one call of the tool `{ANSWER}`, and nothing else."

    arguments = reply.calls[0].arguments
    for _ in range(_MOST_SLIPS):
        try:
            # pydantic checks the arguments against the form of the answer.
            return _checked(form.model_validate(arguments), check)
        except ValidationError as error:
            wrong = error.errors()
            # Is it one of the two slips that are put right here? Then it is
            # checked once more: there can be another inside it.
            put_right = _with_slips_put_right(arguments, wrong)
            if put_right is None:
                break
            arguments = put_right

    # What came in place of what was wanted: its kind and its size, so that
    # the log says what to look for, and not what the model wrote.
    for one in wrong:
        log.debug(
            "an answer does not have the right form: %s came as %s",
            _place_in_words(one),
            _kind_in_words(one["input"]),
        )
    problems = "; ".join(f"{_place_in_words(one)}: {one['msg']}" for one in wrong)
    return None, f"Your answer does not have the right form ({problems}). Call `{ANSWER}`."


def _checked[T: BaseModel](
    answer: T, check: Callable[[T], str | None] | None
) -> tuple[T | None, str]:
    """Let the caller's own check look at an answer of the right form."""

    problem = check(answer) if check is not None else None
    if problem is not None:
        return None, f"Your answer was not accepted: {problem} Call `{ANSWER}`."
    return answer, ""


def _with_slips_put_right(
    arguments: dict[str, Any], wrong: Sequence[ErrorDetails]
) -> dict[str, Any] | None:
    """Return the arguments with two slips put right, or None if there is none of them.

    * A list or an object that came as a text is read as what it is.
    * A list that was wrapped once more, in an object with nothing in it but
      a field of the same name, is taken out of that object.

    Only the places that pydantic complained about are looked at (``wrong``),
    so a text that was asked for as a text stays one. None also if a text
    there cannot be read as JSON.
    """

    # (A copy: the record of the conversation keeps what the model sent.)
    put_right = deepcopy(arguments)
    found = False
    for problem in wrong:
        if problem["type"] not in ("list_type", "model_type", "dict_type") or not problem["loc"]:
            continue
        *way, last = problem["loc"]
        holder: Any = put_right
        for step in way:
            holder = holder[step]
        value = holder[last]
        if isinstance(value, str):
            try:
                holder[last] = json.loads(value)
            except (ValueError, RecursionError):
                # (The second: thousands of brackets, each inside the one before.)
                return None
            log.debug(
                "an answer had '%s' as a text; it was read as the list or object it is",
                _place_in_words(problem),
            )
        elif isinstance(value, dict) and list(value) == [last]:
            holder[last] = value[last]
            log.debug(
                "an answer had '%s' wrapped in an object once more; it was taken out of it",
                _place_in_words(problem),
            )
        else:
            continue
        found = True
    return put_right if found else None


def _place_in_words(wrong: ErrorDetails) -> str:
    """Name the place in an answer where something is wrong: ``things.0.candidates``.

    The names are those of the form. One that the model made up is not given:
    this goes into the log, and it can be any words of the model's.
    """

    place = wrong["loc"]
    if wrong["type"] == "extra_forbidden":
        holder = ".".join(str(part) for part in place[:-1]) or "the answer"
        return f"a field in {holder} that was not asked for"
    return ".".join(str(part) for part in place) or "the answer"


def _kind_in_words(value: object) -> str:
    """Say what kind of value came, and how large it is, without saying what is in it."""

    if isinstance(value, str):
        return f"a text of {len(value)} characters"
    if isinstance(value, dict):
        return f"an object with {len(value)} field(s)"
    if isinstance(value, list):
        return f"a list of {len(value)}"
    return "nothing" if value is None else f"a value of the type {type(value).__name__}"
