"""Settings: which language models agents may use, and how long a run may take.

Settings are written in TOML, in two tables::

    [models.claude]                 # one table per model; "claude" is its name here
    provider = "anthropic"
    model = "claude-opus-5-5"
    effort = "medium"

    [agents]                        # what agents use unless told otherwise
    model = "claude"
    max_steps = 24

This module describes what the two tables may hold (``ModelConfig`` and
``AgentsConfig``). It says nothing about which file they are read from; that
is the business of ``workspace.py``.

The classes use the pydantic library. A pydantic class lists the fields a
piece of data may have and their types. When we hand it the data read from a
TOML file, pydantic checks every field and raises a ValidationError that says
exactly what is wrong. ``describe_problems`` turns that error into lines a
person can read.
"""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

# The model agents use when no file declares one.
DEFAULT_MODEL_NAME = "claude"
DEFAULT_MODEL_ID = "claude-opus-5-5"

# The type of a name that a settings file gives to something: an ontology, an
# endpoint, a model. For example "people".
#
# `Annotated[str, ...]` means "a string, with extra rules". The rule here is a
# pattern: the name must start with a lowercase letter or digit, and may then
# contain lowercase letters, digits, "-" and "_". We are strict because names
# end up inside graph IRIs and folder names, where spaces or slashes would
# cause trouble.
Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=64)]


class StrictModel(BaseModel):
    """Base class for every table of a settings file.

    Two rules apply to all tables:

    * ``extra="forbid"``: a key we do not know is an error. Without this a
      typing mistake such as ``prot = 7878`` would be silently ignored.
    * ``frozen=True``: once loaded, the settings cannot be changed by
      accident from somewhere else in the program.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(StrictModel):
    """One ``[models.<name>]`` table: a language model agents may use.

    Keys are never written in a settings file, because such files are shared
    and kept under version control. They are read from the environment.
    """

    # Which protocol the model is reached with:
    #   "anthropic"  Claude, through Anthropic's API
    #   "openai"     the OpenAI protocol, which OpenAI and many servers that
    #                run models locally (vLLM, Ollama) speak
    # `Literal[...]` means the value must be exactly one of the listed strings.
    provider: Literal["anthropic", "openai"]

    # The model's name, as the provider knows it, e.g. "claude-opus-5-5".
    model: str = Field(min_length=1)

    # Where the provider is. Needed for a local server, such as
    # "http://localhost:8000/v1"; leave out for Anthropic's or OpenAI's own.
    base_url: str | None = None

    # The environment variable that holds the key. Leave out for the usual
    # one: ANTHROPIC_API_KEY or OPENAI_API_KEY. A local server often needs none.
    api_key_env: str | None = None

    # Anthropic only: how much effort Claude spends thinking. Leave out for
    # the model's own default.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None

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

    # A "model validator" is an extra check that pydantic runs after it has
    # checked every field on its own. We need it for a rule that involves
    # two fields at once.
    @model_validator(mode="after")
    def _effort_is_for_anthropic(self) -> Self:
        if self.effort is not None and self.provider != "anthropic":
            msg = 'effort can only be set for provider = "anthropic"'
            raise ValueError(msg)
        return self


class AgentsConfig(StrictModel):
    """The ``[agents]`` table: what agents use unless told otherwise."""

    # The name of one of the [models] tables. Leave out if there is only one.
    model: Name | None = None

    # How long a run may go on: steps (one reply of the model each), and seconds.
    max_steps: int = Field(default=24, ge=1, le=500)
    max_seconds: float = Field(default=600, gt=0)

    # How many lines of each ontology's class hierarchy an agent is shown
    # before it starts. A hierarchy that fits is shown whole; a larger one is
    # cut at the deepest level that fits. 0 shows no hierarchy at all.
    outline_classes: int = Field(default=150, ge=0, le=5000)


# The model agents use when no file declares one: Claude, through Anthropic.
DEFAULT_MODEL = ModelConfig(provider="anthropic", model=DEFAULT_MODEL_ID, effort="medium")


def describe_problems(error: ValidationError) -> str:
    """Turn pydantic's error report into short lines a person can read.

    Example output line::

        endpoints.workspace.port: Input should be greater than or equal to 1024
    """

    lines = []
    for problem in error.errors():
        # `loc` is the path to the bad value, e.g. ("endpoints", "workspace", "port").
        # We join the parts with dots. An empty path means the problem concerns
        # the file as a whole.
        location = ".".join(str(part) for part in problem["loc"])
        if not location:
            location = "(whole file)"
        lines.append(f"  {location}: {problem['msg']}")
    return "\n".join(lines)
