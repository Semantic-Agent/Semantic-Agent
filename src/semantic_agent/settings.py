"""Settings: which language models agents may use, and how long a run may take.

Settings are written in TOML. The two main tables are::

    [models.claude]                 # one table per model; "claude" is its name here
    provider = "anthropic"
    model = "claude-opus-5-5"
    effort = "medium"

    [agents]                        # what agents use unless told otherwise
    model = "claude"
    max_steps = 24

A third, small table says who you are: ``[you]`` with ``name``. They are
written at two levels, and at each level in two files:

* the **system**, for everything you work on (see ``system.py``): the
  settings file ``~/.semantic-agent/config.toml`` holds ``[agents]`` and
  ``[you]``, and the models file ``models.toml`` beside it holds the
  ``[models.NAME]`` tables (see ``models_file.py``);
* one **project** (see ``workspace.py``): its manifest,
  ``.semantic-space/config.toml``, and the models file beside that.

A table of a model in a settings file is not in its place: it is left out
and said (``SettingsTables.read``).

This module does three things:

1. it describes what the tables may hold (``YouConfig``, ``ModelConfig``,
   ``AgentsConfig``, and ``SettingsTables`` for all together);
2. it puts the two levels together into the settings in use
   (``layer_settings``). The rule is: what the project says wins over what
   the system says, which wins over what is built in. ``Settings.origins``
   remembers where each value came from, so that it can be shown;
3. it puts changed settings into the text of a file, for the chat's
   ``/save``: a model's table into a models file (``put_model``), and the
   agent settings into a settings file (``put_agent_settings``).

The classes use the pydantic library. A pydantic class lists the fields a
piece of data may have and their types. When we hand it the data read from a
TOML file, pydantic checks every field and raises a ValidationError that says
exactly what is wrong. ``describe_problems`` turns that error into lines a
person can read.
"""

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit, urlunsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

# The name of a models file: the file beside a settings file that holds the
# [models.NAME] tables (see ``models_file.py``).
MODELS_FILE_NAME = "models.toml"

# What is said about a [models.NAME] table that stands in a settings file.
IN_THE_WRONG_FILE = (
    f"models are declared in {MODELS_FILE_NAME}, beside this file; move this table there"
)
# The same, when the models file declares a model of that name itself. That
# model is used, and this table is only in the way.
IN_BOTH_FILES = (
    f"models are declared in {MODELS_FILE_NAME}, beside this file, "
    "which declares this model too; take this table out"
)

# The model agents use when no file declares one.
DEFAULT_MODEL_NAME = "claude"
DEFAULT_MODEL_ID = "claude-opus-5-5"

# The name under which 'semantic-agent chatgpt login' declares the model of
# the person's ChatGPT plan: the table [models.chatgpt].
PLAN_MODEL_NAME = "chatgpt"

# The providers that reach a model through a program on this machine, each
# with the name of its program as it is typed in a terminal (see
# ``agents/program_provider.py``).
#
# For each of them there is a model of the same name without any settings:
# ``--model codex`` reaches whatever model the ``codex`` program itself
# uses. A table of that name in a settings file takes its place.
PROGRAMS = {"claude-code": "claude", "codex": "codex"}

# What ``model`` holds when a table for such a program does not name a
# model: the program then uses the model it would use by itself. The words
# are shown as they are, for example in "its usual model, at the codex
# program on this machine".
USUAL_MODEL = "its usual model"

# Where a setting in use can come from. These words are shown to the user.
BUILT_IN = "built in"
SYSTEM = "system"
PROJECT = "project"

# The type of a name that a settings file gives to something: an ontology, an
# endpoint, a model. For example "people".
#
# `Annotated[str, ...]` means "a string, with extra rules". The rule here is a
# pattern: the name must start with a lowercase letter or digit, and may then
# contain lowercase letters, digits, "-" and "_". We are strict because names
# end up inside graph IRIs and folder names, where spaces or slashes would
# cause trouble.
NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"
MOST_LETTERS_IN_A_NAME = 64
Name = Annotated[str, StringConstraints(pattern=NAME_PATTERN, max_length=MOST_LETTERS_IN_A_NAME)]

# The rule of a name in words, for a message (see `describe_problems`).
NAME_RULE = (
    "a name starts with a lowercase letter or a digit, and holds only lowercase letters, "
    'digits, "-" and "_"'
)

# What names a model wherever one is chosen: the option --model of a command,
# the argument "model" of a tool, and the lines "model" and "judge_model" of
# [agents]. Either the name of a [models] table, or that name, a colon and
# the ID of another model that is reached the same way:
#
#     claude                       the table [models.claude], as it is declared
#     claude:claude-haiku-5-5      the same table, asked for this model
#     local:Qwen/Qwen3.5-27B       an ID may hold "/" and ":" itself
#
# A table's name holds no colon, so the first colon divides the two. With an
# ID, a command or a line of the settings says by itself which model runs.
MODEL_CHOICE_PATTERN = r"^[a-z0-9][a-z0-9_-]*(:\S+)?$"
ModelChoice = Annotated[str, StringConstraints(pattern=MODEL_CHOICE_PATTERN, max_length=300)]
MODEL_CHOICE_RULE = (
    "a model is named by the name of its table, or by that name, a colon and the ID of "
    'a model, without spaces: "claude", or "claude:claude-haiku-5-5"'
)


def table_of(choice: str) -> str:
    """Return the name of the [models] table in what names a model.

    ``claude`` and ``claude:claude-haiku-5-5`` both give ``claude``.
    """

    return choice.partition(":")[0]


class StrictModel(BaseModel):
    """Base class for every table of a settings file.

    Two rules apply to all tables:

    * ``extra="forbid"``: a key we do not know is an error. Without this a
      typing mistake such as ``prot = 7878`` would be silently ignored.
    * ``frozen=True``: once loaded, the settings cannot be changed by
      accident from somewhere else in the program.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


# Every level an effort can have, whatever the kind of model. Which of them
# one model takes is said by ``ModelConfig.efforts``.
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"]

# The levels of ``effort``, from the least thinking to the most. Claude takes
# five, and so does the ``claude`` program. A model at OpenAI, or on a
# server that speaks OpenAI's protocol, takes those and two below them;
# OpenAI refuses, in its own words, a level that one of its models does not
# take. The ``codex`` program takes Claude's five and one above them; it
# lists for each of its models which levels that model takes, and refuses
# the others in its own words.
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
OPENAI_EFFORTS = ("none", "minimal", *CLAUDE_EFFORTS)
CODEX_EFFORTS = (*CLAUDE_EFFORTS, "ultra")

# Who takes those levels, in the words of a message, by provider.
_WHO_TAKES_EFFORT = {
    "anthropic": "Claude",
    "openai": "a model at OpenAI",
    "openai-compatible": "a server of your own",
    "claude-code": "the claude program",
    "codex": "the codex program",
}


class ModelConfig(StrictModel):
    """One ``[models.<name>]`` table: a language model agents may use.

    Keys are never written in a settings file, because such files are shared
    and kept under version control. They are read from the environment.
    """

    # How the model is reached:
    #   "anthropic"  Claude, through Anthropic's API
    #   "openai"     a model at OpenAI itself, with a key for OpenAI's API
    #   "openai-compatible"  a server at an address of its own that speaks
    #                OpenAI's protocol, such as vLLM or Ollama: `base_url`
    #                says where it is
    #   "chatgpt"    the user's authorized ChatGPT plan, through Responses
    #   "claude-code"  the `claude` program on this machine (Claude Code),
    #                  which the user has installed and signed in to
    #   "codex"        the `codex` program on this machine, likewise
    # `Literal[...]` means the value must be exactly one of the listed strings.
    provider: Literal["anthropic", "openai", "openai-compatible", "chatgpt", "claude-code", "codex"]

    # The model's name, as the provider knows it, e.g. "claude-opus-5-5".
    # It must be written, except for a model reached through a program on
    # this machine: left out there, the program uses its own usual model.
    model: str = Field(default=USUAL_MODEL, min_length=1)

    # Where the provider is. It must be written for a server at an address
    # of its own ("openai-compatible"), such as "http://localhost:8000/v1".
    # A model at OpenAI itself takes none. For Claude it is left out, unless
    # Claude is reached through a gateway or a proxy.
    base_url: str | None = None

    # The environment variable that holds the key. Leave out for the usual
    # one: ANTHROPIC_API_KEY or OPENAI_API_KEY. For a server at an address of
    # its own, leaving it out means that no key is sent: OPENAI_API_KEY goes
    # to OpenAI only, and a local server often needs none. It must look like
    # the name of a variable (see the check below).
    api_key_env: str | None = None

    # How much effort the model spends thinking. Every kind of model but a
    # ChatGPT plan's has this setting, and not all with the same levels (see
    # ``efforts`` below). Leave out for the model's own default: nothing is
    # sent then, and a program is handed no level.
    effort: Effort | None = None

    # The most one reply may be, in tokens. Leave out for the usual choice:
    # 32000 for Anthropic (Claude's thinking counts towards it), and the
    # server's own limit for the OpenAI protocol. A local model with a small
    # context refuses a request that asks for more than fits, so set this
    # only when you know the model's limits.
    # `ge` = greater or equal, `le` = less or equal.
    max_tokens: int | None = Field(default=None, ge=256, le=128000)

    # Anthropic only: if Claude's safety filter declines a request, let the
    # API answer it with another Claude model instead of stopping. Every
    # step of a run records which model answered.
    fallback: bool = True

    # A "field validator" is an extra check that pydantic runs on one field.
    # A key pasted into api_key_env by mistake is refused here; the message
    # does not repeat it, because messages end up on screens and in logs.
    @field_validator("api_key_env")
    @classmethod
    def _api_key_env_names_a_variable(cls, value: str | None) -> str | None:
        if value is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
            msg = (
                "api_key_env must be the name of an environment variable, such as "
                "OPENAI_API_KEY, not the key itself"
            )
            raise ValueError(msg)
        return value

    # A "model validator" is an extra check that pydantic runs after it has
    # checked every field on its own. We need it for a rule that involves
    # two fields at once.
    @model_validator(mode="after")
    def _check_provider_settings(self) -> Self:
        # `model_fields_set` is pydantic's list of the fields that were
        # really written, as opposed to those left at their default.
        if "model" not in self.model_fields_set and self.provider not in PROGRAMS:
            msg = "model is missing: write the model's name, as the provider knows it"
            raise ValueError(msg)
        # The two providers that speak OpenAI's protocol are told apart by
        # their names, and each says plainly whether it has an address.
        if self.provider == "openai" and self.base_url is not None:
            msg = (
                'provider = "openai" is OpenAI itself and takes no base_url; for a server '
                'at an address of its own, write provider = "openai-compatible"'
            )
            raise ValueError(msg)
        if self.provider == "openai-compatible" and self.base_url is None:
            msg = (
                "base_url is missing: write the address of the server, "
                'such as "http://localhost:8000/v1"'
            )
            raise ValueError(msg)
        if self.effort is not None and self.effort not in self.efforts:
            levels = self.efforts
            if not levels:
                # The one kind of model that has no such setting.
                msg = f'effort cannot be set for provider = "{self.provider}"'
            elif self.provider == "anthropic" and self.effort in OPENAI_EFFORTS:
                # A level that only a model at OpenAI takes.
                msg = (
                    f'effort = "{self.effort}" is for a model at OpenAI; '
                    "Claude takes low, medium, high, xhigh or max"
                )
            else:
                # "low, medium, high, xhigh, max or ultra"
                listed = ", ".join(levels[:-1]) + " or " + levels[-1]
                msg = (
                    f'effort = "{self.effort}" is not a level of '
                    f"{_WHO_TAKES_EFFORT[self.provider]}; it takes {listed}"
                )
            raise ValueError(msg)
        # A ChatGPT plan model is reached with the sign-in of
        # 'semantic-agent chatgpt login', at OpenAI's own address, and OpenAI sets
        # the length of a reply. So these three settings have no meaning for it.
        if self.provider == "chatgpt" and (
            self.base_url is not None or self.api_key_env is not None or self.max_tokens is not None
        ):
            msg = "omit base_url, api_key_env and max_tokens for a ChatGPT plan model"
            raise ValueError(msg)
        # A model reached through a program on this machine: the program
        # holds the sign-in, knows where to send a request, and sets the
        # length of a reply. So the same three settings have no meaning.
        if self.provider in PROGRAMS and (
            self.base_url is not None or self.api_key_env is not None or self.max_tokens is not None
        ):
            msg = (
                "omit base_url, api_key_env and max_tokens for a model reached through "
                f"the {PROGRAMS[self.provider]} program"
            )
            raise ValueError(msg)
        return self

    @property
    def efforts(self) -> tuple[str, ...]:
        """The levels ``effort`` can be set to for this model; none if it has no such setting.

        Claude has the setting, and so have a model at OpenAI, a server at
        an address of its own, and a model reached through the ``claude``
        or the ``codex`` program, which is handed the level when it is
        started. A model of a ChatGPT plan has none.

        A server is given the levels OpenAI has, because it speaks OpenAI's
        protocol. What a level does there is the matter of the model the
        server runs: some models take only some levels, and some ignore
        the setting. The same holds for ``codex``: not each of its models
        takes each level. The tool keeps no list for each model.
        """

        if self.provider in ("anthropic", "claude-code"):
            return CLAUDE_EFFORTS
        if self.provider in ("openai", "openai-compatible"):
            return OPENAI_EFFORTS
        if self.provider == "codex":
            return CODEX_EFFORTS
        return ()

    @property
    def location(self) -> str:
        """Where requests to this model go, in words: shown before anything is sent.

        A password written into ``base_url`` is shown as ``***``.
        """

        if self.provider == "chatgpt":
            return "OpenAI (ChatGPT plan)"
        if self.provider in PROGRAMS:
            return f"the {PROGRAMS[self.provider]} program on this machine"
        if self.base_url is not None:
            return _without_password(self.base_url)
        if self.provider == "anthropic":
            return "Anthropic"
        return "OpenAI"


def _without_password(url: str) -> str:
    """Return ``url`` with its password, if it holds one, written as ``***``.

    Example: ``https://ann:secret@gateway.example.org/v1`` becomes
    ``https://ann:***@gateway.example.org/v1``.

    An address that cannot be taken apart is not shown at all.
    """

    try:
        parts = urlsplit(url)
    except ValueError:
        # Not an address that can be taken apart: a bracket that is never
        # closed, for example. Its password, if it has one, cannot be told
        # from the rest, so nothing of it is shown.
        return "(an address that cannot be read)"
    if parts.password is None:
        return url
    # The part after the last "@" is the host and its port.
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit(parts._replace(netloc=f"{parts.username}:***@{host}"))


class AgentsConfig(StrictModel):
    """The ``[agents]`` table: what agents use unless told otherwise."""

    # The name of one of the [models] tables, or NAME:MODEL-ID for another
    # model that is reached the same way (see ``ModelChoice``). Leave out if
    # there is only one.
    model: ModelChoice | None = None

    # How long a run may go on: steps (one reply of the model each), and seconds.
    max_steps: int = Field(default=24, ge=1, le=500)
    max_seconds: float = Field(default=600, gt=0)

    # How many lines of each ontology's class hierarchy an agent is shown
    # before it starts. A hierarchy that fits is shown whole; a larger one is
    # cut at the deepest level that fits. 0 shows no hierarchy at all.
    outline_classes: int = Field(default=150, ge=0, le=5000)

    # Auto memory: may the assistant of a chat ask the user to verify a
    # block by itself, whenever it finds one worth it? False: only when the
    # user has said that they want it verified. Either way the user is
    # asked, and nothing is verified without their yes. (In a chat that the
    # user switched to auto mode, the assistant verifies without asking.)
    auto_memory: bool = False

    # The model that makes judgments (see agents/judge.py): the name of one
    # of the [models] tables, for instance a cheaper one, or NAME:MODEL-ID.
    # Leave out for the model of the run or the chat that asks, with the
    # effort it has there.
    judge_model: ModelChoice | None = None

    # How hard the model that makes judgments thinks: one of the levels it
    # takes. Leave out for the level of that model's own table, or of the run
    # if the run's own model judges. With it the
    # same model can answer an agent's doubt at a higher level than the
    # agent itself works at. An effort named for one call (--effort) holds
    # in place of it.
    judge_effort: Effort | None = None

    # How many new judgments one call of judge_candidates may make. A judgment is
    # one request to a model; an answer that is kept already does not count.
    max_judgments: int = Field(default=50, ge=1, le=100000)

    # How many questions an agent may put to the judge in one run, with
    # judge_pairs: a second opinion is for the few pairs it cannot decide.
    # In a chat the number holds for one message of the user's. An answer
    # that is kept already does not count.
    max_questions: int = Field(default=20, ge=1, le=100000)


# The model agents use when no file declares one: Claude, through Anthropic.
# The name a decision is recorded under when the user has set none ([you]
# name in a settings file, or --by).
NO_NAME_SET = "User"

DEFAULT_MODEL = ModelConfig(provider="anthropic", model=DEFAULT_MODEL_ID, effort="medium")

# The models that are there without any settings, beside that one: for each
# program, a model of the provider's name that uses the program's usual model.
PROGRAM_MODELS = {
    "claude-code": ModelConfig(provider="claude-code"),
    "codex": ModelConfig(provider="codex"),
}


def describe_model(config: ModelConfig) -> str:
    """Describe a model in a few words: its name, where it is, and its effort.

    Example: ``claude-opus-5-5, at Anthropic, effort medium``.
    """

    text = f"{config.model}, at {config.location}"
    if config.effort is not None:
        text += f", effort {config.effort}"
    return text


class YouConfig(StrictModel):
    """The ``[you]`` table: who is at the keyboard."""

    # Your name. It is written into what you accept, reject and verify.
    # Leave out to use the name you are logged in with.
    name: str | None = Field(default=None, min_length=1)


def _a_full_address(value: str) -> str:
    """Check that ``value`` is a full address, such as ``https://example.org/x``.

    The table ``[alignments]`` holds addresses that go into a file for
    others as they are. A full address begins with a scheme ("https:",
    "urn:") and has no space in it; a short name such as "CC-BY-4.0" is not one.
    """

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*:\S+", value):
        msg = (
            "write a full address, such as https://creativecommons.org/licenses/by/4.0/; "
            f"'{value}' is not one"
        )
        raise ValueError(msg)
    return value


def _a_beginning_of_addresses(value: str) -> str:
    """Check that ``value`` is a full address to which an id can be added.

    The alignment's id is written right after it, so it has to end with
    "/" or "#": "https://example.org/mappings/" gives
    "https://example.org/mappings/a-3f9a1c0b72".
    """

    _a_full_address(value)
    if not value.endswith(("/", "#")):
        msg = f"end it with '/' or '#': the alignment's id is added right after it ('{value}')"
        raise ValueError(msg)
    return value


# `AfterValidator` adds a check of our own to a type: pydantic runs the
# function on every value of that type.
FullAddress = Annotated[str, AfterValidator(_a_full_address)]
BeginningOfAddresses = Annotated[str, AfterValidator(_a_beginning_of_addresses)]


class AlignmentsConfig(StrictModel):
    """The ``[alignments]`` table: what an alignment written for others says about itself.

    Both lines go into an SSSOM table (see ``alignments/export.py``)::

        [alignments]
        license = "https://creativecommons.org/licenses/by/4.0/"
        base = "https://example.org/mappings/"
    """

    # The licence of your mappings: the address of its text. The SSSOM
    # format requires one, and only you can give it: without it, an export
    # as an SSSOM table stops. (The word is spelt as the format spells it.)
    license: FullAddress | None = None

    # The beginning of the address that identifies an exported alignment;
    # the alignment's id is added to it. Without it, a placeholder is used.
    base: BeginningOfAddresses | None = None


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class LeftOut:
    """A model's table that a file holds and that is not used.

    One mistake in the table of one model does not stop the tool: the table
    is left out, the rest counts, and only using that model is refused (see
    ``SettingsTables.read``). The mistake is in the table itself, or in
    where it stands: models are declared in a models file, and a table in a
    settings file is left out.
    """

    name: str  # the model's name: the table is [models.<name>]
    file: str  # the file that holds the table
    why: str  # what is wrong with it, in the words of the check that refused it

    @property
    def said(self) -> str:
        """The table, its file and what is wrong, as they are said to a person."""

        return f"[models.{self.name}] in {self.file}: {self.why}"


class SettingsTables(StrictModel):
    """What a settings file and its models file say: ``[you]``, models, ``[agents]`` and more.

    The system settings file and a workspace's manifest both build on this
    class; the manifest adds tables of its own. The models come from the
    models file that lies beside the settings file (see ``models_file.py``).

    The two files are checked with ``read``, which leaves out the model
    tables that are wrong and remembers them in ``left_out``.
    (``model_validate``, pydantic's own way, takes no wrong table: it is
    the strict check.)
    """

    you: YouConfig = Field(default_factory=YouConfig)
    # `default_factory=dict` means: if the table is missing, use an empty dict.
    models: dict[Name, ModelConfig] = Field(default_factory=dict)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    alignments: AlignmentsConfig = Field(default_factory=AlignmentsConfig)

    # The model tables of the file that were left out. Not a table of the
    # file: a "private attribute" is a note the object carries beside its
    # fields. Only ``read`` writes it.
    _left_out: list[LeftOut] = PrivateAttr(default_factory=list)

    @property
    def left_out(self) -> list[LeftOut]:
        """The model tables of the file that are wrong, and so are not in ``models``."""

        return self._left_out

    @classmethod
    def read(cls, data: dict[str, Any], file: Path, models: dict[str, Any]) -> Self:
        """Check what a settings file and its models file hold, leaving out wrong model tables.

        ``data`` is the settings file as nested dictionaries, and ``file``
        its path. ``models`` are the tables of the models file beside it, by
        the name of the model (see ``read_models_file``).

        Each table of the models file is checked by itself first. One that
        breaks a rule is taken out, and kept in ``left_out`` with what is
        wrong. A ``[models.NAME]`` table in the settings file is not in its
        place: it is taken out and kept in ``left_out`` as well. Everything
        else is checked as a whole, as strictly as ever.

        Raises:
            ValidationError: if anything but a model's table is wrong.
        """

        wrong: list[LeftOut] = []

        # The tables of models in the settings file itself: none is read.
        in_the_settings_file = data.get("models", {})
        if isinstance(in_the_settings_file, dict):
            for name in in_the_settings_file:
                why = IN_BOTH_FILES if name in models else IN_THE_WRONG_FILE
                wrong.append(LeftOut(name=str(name), file=str(file), why=why))

        # The tables of the models file, each checked by itself.
        models_file = str(file.with_name(MODELS_FILE_NAME))
        good = {}
        for name, table in models.items():
            # The name first. (Checked here, and not with the whole below,
            # so that what is said names the models file.)
            if not re.search(NAME_PATTERN, name) or len(name) > MOST_LETTERS_IN_A_NAME:
                wrong.append(LeftOut(name=str(name), file=models_file, why=NAME_RULE))
                continue
            try:
                ModelConfig.model_validate(table)
            except ValidationError as error:
                wrong.append(LeftOut(name=str(name), file=models_file, why=_in_one_line(error)))
            else:
                good[name] = table

        # The good tables take the place of what the settings file holds
        # under "models". (Something there that is no table at all is kept,
        # for the check below to refuse.) A copy is made: the caller's
        # dictionaries are left as they are.
        if isinstance(in_the_settings_file, dict):
            data = {**data, "models": good}

        # The names of the tables left out are handed to the checks of the
        # whole file (pydantic calls this the "context"): a rule such as
        # "[agents] names a declared model" counts them as declared.
        checked = cls.model_validate(data, context={"left_out": {entry.name for entry in wrong}})
        checked._left_out = wrong
        return checked


# ---------------------------------------------------------------------------
# Putting the layers together
# ---------------------------------------------------------------------------


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Settings:
    """The settings in use: the system's and the project's, put together."""

    your_name: str | None  # ``[you] name``; None if no file gives one
    models: dict[str, ModelConfig]  # every model that can be used, by name
    agents: AgentsConfig  # what agents use unless told otherwise
    alignments: AlignmentsConfig  # what an exported alignment says about itself

    # Where each value came from: BUILT_IN, SYSTEM or PROJECT. The keys are
    # written as in the files: "you.name", "models.claude", "agents.max_steps",
    # "alignments.license".
    origins: dict[str, str]

    # The models that a file declares and that cannot be used, by name: their
    # table is wrong (see ``LeftOut``). None of them is in ``models``.
    # (`default_factory=dict` means: an empty dict, unless one is given.)
    left_out: dict[str, LeftOut] = dataclasses.field(default_factory=dict)

    # The tables that are only in the way: each stands in a settings file,
    # and the models file beside it declares a model of that name, which is
    # used. They are said, and nothing is refused because of them.
    in_the_way: list[LeftOut] = dataclasses.field(default_factory=list)

    def left_out_lines(self) -> list[str]:
        """Say every table that is not used, one line each: what, where and why.

        First the models that cannot be used, in order of name; then the
        tables that are only in the way.
        """

        lines = [f"Left out: {self.left_out[name].said}" for name in sorted(self.left_out)]
        lines.extend(f"Left out: {table.said}" for table in self.in_the_way)
        return lines

    def chosen_from(self) -> list[str]:
        """Return the names of the models one of which is used when none is named.

        Those are all models but the two that are built in for the
        ``claude`` and the ``codex`` program. A program's model is there
        for whoever asks for it by name; it is never taken by itself, or a
        chat would use somebody's plan without their saying so.
        """

        return [
            name
            for name in self.models
            if not (name in PROGRAM_MODELS and self.origins[f"models.{name}"] == BUILT_IN)
        ]


def layer_settings(system: SettingsTables, project: SettingsTables) -> Settings:
    """Put the system's settings and a project's together.

    * **Your name.** The project's, if it gives one; else the system's.
    * **Models.** Every model of both files can be used. If both declare a
      model of the same name, the project's table is taken as a whole. If
      neither declares any model, there is one: Claude, through Anthropic.
      And there is always a model for each of the two programs, ``claude``
      and ``codex``, under the provider's name, unless a file declares a
      model of that name itself (see ``PROGRAM_MODELS``).
    * **Models whose table is wrong.** Such a table was left out when its
      file was read. Its name cannot be used, and the settings say so in
      ``left_out``. The project's table wins here as well: a wrong one in
      the project leaves the name out though the system declares it well,
      and a good one in the project is used though the system's is wrong.
      Claude is not put in by itself while a file declares a model that is
      left out: no model is ever taken in another's place.
    * **Tables that are only in the way.** A table of a model in a settings
      file is left out too. If the models file beside it declares a model
      of that name, that model is used, and the table is only said
      (``in_the_way``).
    * **Agent settings.** Each one is taken from the project if the project
      wrote it, else from the system if the system wrote it, else it keeps
      its built-in value.
    * **The lines about alignments.** Each one in the same way.
    """

    origins: dict[str, str] = {}

    # Your name.
    if project.you.name is not None:
        your_name = project.you.name
        origins["you.name"] = PROJECT
    elif system.you.name is not None:
        your_name = system.you.name
        origins["you.name"] = SYSTEM
    else:
        your_name = None
        origins["you.name"] = BUILT_IN

    # Models: the system's first, then the project's on top.
    models: dict[str, ModelConfig] = {}
    for name, model in system.models.items():
        models[name] = model
        origins[f"models.{name}"] = SYSTEM
    for name, model in project.models.items():
        models[name] = model
        origins[f"models.{name}"] = PROJECT

    # The tables that were left out because they are wrong. The system's
    # first; a good table of the project takes the place of such a one.
    left_out: dict[str, LeftOut] = {}
    in_the_way: list[LeftOut] = []
    for wrong in system.left_out:
        if wrong.name in system.models:
            # The system's models file declares the model: that one is used.
            in_the_way.append(wrong)
        elif wrong.name not in project.models:
            left_out[wrong.name] = wrong
    for wrong in project.left_out:
        if wrong.name in project.models:
            # The project's models file declares the model: that one is used.
            in_the_way.append(wrong)
            continue
        left_out[wrong.name] = wrong
        # The project's table wins, and it is wrong: the system's model of
        # that name is not used in its place.
        if wrong.name in models:
            del models[wrong.name]
            del origins[f"models.{wrong.name}"]

    if not models and not left_out:
        models[DEFAULT_MODEL_NAME] = DEFAULT_MODEL
        origins[f"models.{DEFAULT_MODEL_NAME}"] = BUILT_IN
    for name, model in PROGRAM_MODELS.items():
        if name not in models:
            models[name] = model
            origins[f"models.{name}"] = BUILT_IN

    # Agent settings, one by one. `model_fields_set` is pydantic's list of
    # the fields a file really wrote, as opposed to those left at their
    # default. Without it we could not tell "the project says 24 steps" from
    # "the project says nothing", and 24 is also the default.
    written: dict[str, Any] = {}
    for field in AgentsConfig.model_fields:
        if field in project.agents.model_fields_set:
            written[field] = getattr(project.agents, field)
            origins[f"agents.{field}"] = PROJECT
        elif field in system.agents.model_fields_set:
            written[field] = getattr(system.agents, field)
            origins[f"agents.{field}"] = SYSTEM
        else:
            origins[f"agents.{field}"] = BUILT_IN
    # Fields that are not in `written` get their built-in value here.
    agents = AgentsConfig.model_validate(written)

    # The lines about alignments, one by one, in the same way.
    written = {}
    for field in AlignmentsConfig.model_fields:
        if field in project.alignments.model_fields_set:
            written[field] = getattr(project.alignments, field)
            origins[f"alignments.{field}"] = PROJECT
        elif field in system.alignments.model_fields_set:
            written[field] = getattr(system.alignments, field)
            origins[f"alignments.{field}"] = SYSTEM
        else:
            origins[f"alignments.{field}"] = BUILT_IN
    alignments = AlignmentsConfig.model_validate(written)

    return Settings(
        your_name=your_name,
        models=models,
        agents=agents,
        alignments=alignments,
        origins=origins,
        left_out=left_out,
        in_the_way=in_the_way,
    )


def tables_in_short(tables: SettingsTables) -> str:
    """Say in one line what a settings file sets. Written into the debug log.

    Example: ``models: chatgpt, local; [agents] sets max_steps, model; [you] sets name``.
    """

    parts = []
    if tables.models:
        parts.append("models: " + ", ".join(sorted(tables.models)))
    # `model_fields_set` is pydantic's list of the fields the file really wrote.
    written = sorted(tables.agents.model_fields_set)
    if written:
        parts.append("[agents] sets " + ", ".join(written))
    if tables.you.name is not None:
        parts.append("[you] sets name")
    written = sorted(tables.alignments.model_fields_set)
    if written:
        parts.append("[alignments] sets " + ", ".join(written))
    return "; ".join(parts) or "no settings"


def settings_in_force(settings: Settings) -> str:
    """List the settings in use, one per line, each with where it comes from.

    Written into the debug log. "Where it comes from" is the project's
    manifest, the system settings file, or built in. Example::

        you.name = Ann  (system)
        models.local = qwen, at http://localhost:8000/v1  (system)
        agents.model = local  (system)
        agents.max_steps = 10  (project)
    """

    name = settings.your_name if settings.your_name is not None else "not set"
    lines = [f"you.name = {name}  ({settings.origins['you.name']})"]
    for model_name in sorted(settings.models):
        described = describe_model(settings.models[model_name])
        lines.append(
            f"models.{model_name} = {described}  ({settings.origins[f'models.{model_name}']})"
        )
    for model_name in sorted(settings.left_out):
        # A model whose table is wrong: named with its file, and never
        # with what the table holds.
        lines.append(f"models.{model_name} = left out  ({settings.left_out[model_name].file})")
    for field in AgentsConfig.model_fields:
        value = getattr(settings.agents, field)
        if value is None:
            shown = "not set"
        elif isinstance(value, float):
            shown = f"{value:g}"  # `:g` writes 600.0 as "600"
        else:
            shown = str(value)
        lines.append(f"agents.{field} = {shown}  ({settings.origins[f'agents.{field}']})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Changing a settings file
# ---------------------------------------------------------------------------


def put_model(document: Any, *, model_name: str, model: ModelConfig, declare_model: bool) -> None:
    """Put the table of one model into ``document``, a models file read with tomlkit.

    The ``tomlkit`` library reads a TOML file into something that behaves
    like nested dictionaries, and writes it back with every comment and the
    layout as they were. So only the values set here change in the file.

    The model's own table is written whole, as the model is used now (a
    chat can have changed its effort, and its ID: a ChatGPT plan offers
    several models, and a chat can go on with another one of them).

    ``declare_model`` says what to do if the file has no table for the model
    yet: true writes one, false leaves the model to be declared elsewhere.
    A table that is there already is always written.

    The caller checks the document afterwards and writes it to its file
    (see ``models_file.py``).
    """

    import tomlkit

    # Is there a [models.<name>] table for this model in the file?
    declared = "models" in document and model_name in document["models"]

    if not declared and declare_model:
        # Write the table. `exclude_defaults=True` leaves out what the model
        # does not set, so the table holds only what a person would write.
        if "models" not in document:
            # A "super table" is one that only holds other tables: it gets
            # no [models] line of its own in the file.
            document["models"] = tomlkit.table(is_super_table=True)
        entry = tomlkit.table()
        for key, value in model.model_dump(exclude_defaults=True).items():
            entry[key] = value
        document["models"][model_name] = entry
    elif declared:
        # The table is there. It becomes the model in use, whole: the table
        # of this name in this file may be another model than the one in use
        # (the other file's table of the same name wins), and writing only
        # its ID would leave a table half the one and half the other.
        table = document["models"][model_name]
        set_by_the_model = model.model_dump(exclude_defaults=True)
        for key, value in model.model_dump().items():
            if value is None:
                # The model in use does not set it: out of the table.
                if key in table:
                    del table[key]
            elif key in set_by_the_model or key in table:
                # Written unless it has its built-in value and the table
                # did not mention it.
                table[key] = value


def put_agent_settings(
    document: Any, *, model_name: str, max_steps: int, auto_memory: bool
) -> None:
    """Put agent settings into ``document``, a settings file read with tomlkit.

    Three things are set in the table ``[agents]``: which model agents use
    (``model``), how many steps they may take (``max_steps``), and whether
    the assistant may ask to verify a block by itself (``auto_memory``).
    The model's own table is not written here: it goes into the models file
    (see ``put_model``).

    The caller checks the document afterwards and writes it to its file.
    """

    import tomlkit

    if "agents" not in document:
        document["agents"] = tomlkit.table()
    document["agents"]["model"] = model_name
    document["agents"]["max_steps"] = max_steps
    document["agents"]["auto_memory"] = auto_memory


def _in_one_line(error: ValidationError) -> str:
    """Say in one line what is wrong with one table, for a table that is left out.

    ``describe_problems`` writes a line for each problem, each beginning
    with the field it concerns. Here they are put after one another, and a
    problem that concerns the table as a whole is said without a beginning.
    """

    whole = "(the table)"
    lines = [line.strip() for line in describe_problems(error, whole).splitlines()]
    return "; ".join(line.removeprefix(f"{whole}: ") for line in lines)


def describe_problems(error: ValidationError, whole: str = "(whole file)") -> str:
    """Turn pydantic's error report into short lines a person can read.

    Every place that checks a settings file or a stored record with
    pydantic writes its message with this function, so that they all read
    the same. ``whole`` is what a problem is said to concern when it is not
    about one field: the whole file, unless the caller checked something
    else (one line of the change log).

    Example output line::

        endpoints.workspace.port: Input should be greater than or equal to 1024

    Most of pydantic's sentences can be read as they are. Two cannot, and
    are put in our own words: see the comments below.
    """

    lines = []
    for problem in error.errors():
        # `loc` is the path to the bad value, e.g. ("endpoints", "workspace", "port").
        # We join the parts with dots. An empty path means the problem concerns
        # the file as a whole.
        # When the name of a table is wrong, and not something in the table,
        # pydantic adds the part "[key]" after the name. The name says enough.
        parts = [str(part) for part in problem["loc"] if part != "[key]"]
        location = ".".join(parts) or whole

        message = problem["msg"]
        if problem["type"] == "value_error":
            # A check of our own (a "validator" in one of the classes) raised
            # a ValueError with a sentence written for the user. pydantic
            # puts "Value error, " in front of it.
            message = message.removeprefix("Value error, ")
        elif (
            problem["type"] == "string_pattern_mismatch"
            and problem["ctx"]["pattern"] == NAME_PATTERN
        ):
            # A name does not have the form of a name. pydantic shows the
            # pattern, which is written for a program. (Another pattern
            # than these two keeps pydantic's sentence.)
            message = NAME_RULE
        elif (
            problem["type"] == "string_pattern_mismatch"
            and problem["ctx"]["pattern"] == MODEL_CHOICE_PATTERN
        ):
            message = MODEL_CHOICE_RULE

        lines.append(f"  {location}: {message}")
    return "\n".join(lines)
