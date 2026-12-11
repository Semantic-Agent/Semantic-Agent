"""The system workspace: the folder ``~/.semantic-agent/``, shared by everything you work on.

A project has a workspace of its own. The system workspace is the tool's:
there is one per person and machine, and every project can read it. It holds
what describes you and your machine rather than one project. Today that is
two files of yours, both optional, and two things the tool makes when it
needs them::

    ~/.semantic-agent/
        config.toml        which models you can reach, the usual limits, your name
        AGENTS.md          notes for the agents, passed on in every project
                           (read by ``agents/context.py``)
        logs/              the debug logs of commands run outside any project
        cache/lock         the lock that lets one program write the settings at a time

Example ``config.toml``::

    [you]
    name = "Ann"

    [alignments]
    license = "https://creativecommons.org/licenses/by/4.0/"

    [models.local]
    provider = "openai-compatible"
    base_url = "http://localhost:8000/v1"
    model = "the-name-the-server-uses"

    [agents]
    model = "local"

The tables are the same as in a workspace's manifest (see ``settings.py``);
a manifest's values win over these. A project can also turn the system
workspace off for itself, with ``[system] system_workspace = false`` in its
manifest; nothing in this folder is then read for it (see ``workspace.py``).

Two things are never kept here: API keys (they stay in your shell), and the
blocks, proposals and runs of a project (they stay in that project).

The folder can be put elsewhere with the environment variable
``SEMANTIC_AGENT_HOME``. The tests do that, so that they never touch the
real one.
"""

import logging
import os
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from pydantic import ValidationError, ValidationInfo, model_validator

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import (
    DEFAULT_MODEL_ID,
    PLAN_MODEL_NAME,
    PROGRAM_MODELS,
    ModelConfig,
    SettingsTables,
    describe_problems,
    put_settings,
    tables_in_short,
)

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The folder, inside your home folder.
SYSTEM_DIR_NAME = ".semantic-agent"

# The environment variable that names another folder to use instead.
HOME_VARIABLE = "SEMANTIC_AGENT_HOME"

# The settings file inside the folder.
SYSTEM_CONFIG_NAME = "config.toml"

# The text a new system settings file starts with. Everything in it is a
# comment, so it sets nothing; it shows what can be set.
DEFAULT_SYSTEM_CONFIG = f"""\
# Semantic Agent: settings for all your work.
#
# A project's .semantic-space/config.toml can override these settings.

# Your name. It is written into what you accept, reject and verify.
#
# [you]
# name = "Your Name"

# The language models agents may use. Keys are never written here: they are
# read from the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY). Without any
# [models] table, agents use Claude ({DEFAULT_MODEL_ID}) through Anthropic.
# To use your ChatGPT plan, run 'semantic-agent chatgpt login' and choose a model.
#
# [models.claude]
# provider = "anthropic"
# model = "{DEFAULT_MODEL_ID}"
# effort = "medium"
#
# [models.openai]
# provider = "openai"                     # OpenAI itself, with OPENAI_API_KEY
# model = "the-name-as-OpenAI-lists-it"
#
# [models.local]
# provider = "openai-compatible"          # a server of your own: vLLM, Ollama
# base_url = "http://localhost:8000/v1"   # where the server listens
# model = "the-name-the-server-uses"
#
# [agents]
# model = "claude"      # which of the models above agents use unless told otherwise
# max_steps = 24
# max_seconds = 600
# outline_classes = 150 # how much of each class hierarchy agents are shown up front
# auto_memory = false   # true: the assistant may ask by itself to verify a block

# What an alignment says about itself when it is written as an SSSOM table
# ('semantic-agent alignment export ID --to FILE.sssom.tsv').
# license: the licence of your mappings, as the address of its text. The
# format requires one, and only you can give it: without it such an export stops.
# base: the beginning of the address that identifies an exported alignment;
# the alignment's id is added, so it ends with "/" or "#". Without it a
# placeholder is written.
#
# [alignments]
# license = "https://creativecommons.org/licenses/by/4.0/"
# base = "https://example.org/mappings/"
"""


class SystemConfigError(SemanticAgentError):
    """The system settings file cannot be read, or contains a mistake."""


class SystemConfig(SettingsTables):
    """The whole system settings file: ``[you]``, and the models and agent settings.

    These are exactly the tables of ``SettingsTables``; this class adds one rule.
    """

    # A "model validator" is an extra check that pydantic runs after it has
    # checked every field on its own.
    @model_validator(mode="after")
    def _agents_use_a_declared_model(self, info: ValidationInfo) -> Self:
        # This file is read by every project, so the model it names must be
        # one it declares itself: it cannot count on a project's models.
        chosen = self.agents.model
        # A model whose table was left out because it is wrong is declared
        # all the same: what is wrong is said about the table, not here.
        # (``SettingsTables.read`` hands the names of such tables on.)
        left_out = (info.context or {}).get("left_out", ())
        if chosen in left_out:
            return self
        # (A model of one of the two programs is there without being declared.)
        if chosen is not None and chosen not in self.models and chosen not in PROGRAM_MODELS:
            declared = ", ".join(sorted(self.models)) or "none"
            msg = (
                f"agents.model is '{chosen}', but no [models.{chosen}] is declared "
                f"(declared: {declared})"
            )
            raise ValueError(msg)
        return self


def system_dir() -> Path:
    """Return the folder of the system workspace. It may not exist yet."""

    chosen = os.environ.get(HOME_VARIABLE)
    if chosen:
        return Path(chosen)
    return Path.home() / SYSTEM_DIR_NAME


def system_config_path() -> Path:
    """Return the path of the system settings file. It may not exist yet."""

    return system_dir() / SYSTEM_CONFIG_NAME


def load_system_config() -> SystemConfig:
    """Read and check the system settings file.

    A missing file is not a mistake: it means "nothing is set", and every
    setting keeps its built-in value.

    Raises:
        SystemConfigError: if the file cannot be read, is not valid TOML, or
            breaks one of the rules described by the config classes.
    """

    path = system_config_path()

    # Step 1: read the TOML file into plain Python dictionaries. (A file
    # that cannot be read, or is not UTF-8, is a SystemConfigError.)
    try:
        data = tomllib.loads(read_text_file(path, SystemConfigError))
    except FileNotFoundError:
        log.log(DETAIL, "there is no system settings file at %s: it sets nothing", path)
        return SystemConfig()
    except tomllib.TOMLDecodeError as error:
        msg = f"{path} is not valid TOML: {error}"
        raise SystemConfigError(msg) from error

    # Step 2: let pydantic check the dictionaries against SystemConfig. A
    # model's table that is wrong is left out, and does not stop the tool
    # (see ``SettingsTables.read``); any other mistake does.
    try:
        config = SystemConfig.read(data, str(path))
    except ValidationError as error:
        msg = f"{path} is not valid:\n{describe_problems(error)}"
        raise SystemConfigError(msg) from error

    for wrong in config.left_out:
        # The rule that refused the table is said in its own words. Those
        # never repeat a value of the file.
        log.debug("left out, and not to be used: %s", wrong.said)
    log.log(DETAIL, "read the system settings file %s: %s", path, tables_in_short(config))
    return config


def create_system_config() -> Path:
    """Write a starter system settings file and return its path.

    The file sets nothing: it explains, in comments, what can be set. The
    folder is created if it does not exist yet.

    Raises:
        SystemConfigError: if there is a file already. We refuse so that
            nobody loses their settings by accident.
    """

    path = system_config_path()
    try:
        # One program writes the file at a time. The lock is the same kind
        # as a project's (see lock.py), taken on the system workspace.
        with project_lock(path.parent):
            if path.exists():
                msg = f"{path} already exists; open it in an editor to change your settings"
                raise SystemConfigError(msg)
            write_safely(path, DEFAULT_SYSTEM_CONFIG.encode("utf-8"))
    except OSError as error:
        msg = f"cannot write {path}: {error}"
        raise SystemConfigError(msg) from error
    log.debug("wrote a starter system settings file: %s", path)
    return path


def save_system_settings(
    *, model_name: str, model: ModelConfig, max_steps: int, auto_memory: bool
) -> Path:
    """Write agent settings into the system settings file, as your defaults from now on.

    What is written is described at ``put_settings`` in ``settings.py``. A
    model the file does not declare yet gets a table there, so that every
    workspace can use it. If there is no file yet, it is created, starting
    from the text that explains what can be set.

    Returns:
        The path of the file.

    Raises:
        SystemConfigError: if the file cannot be read or written, or would
            not be valid afterwards. In each case it is left as it was.
    """

    path = system_config_path()
    with _edit_settings(path) as document:
        put_settings(
            document,
            model_name=model_name,
            model=model,
            max_steps=max_steps,
            auto_memory=auto_memory,
            declare_model=True,
        )
    return path


def save_chatgpt_model(slug: str) -> Path:
    """Save the public model ID selected at login, keeping existing choices and comments.

    The model is declared as ``[models.chatgpt]`` in the system settings
    file. Nothing else in the file changes: which model agents use by
    default stays as it was.

    Returns:
        The path of the file.

    Raises:
        SystemConfigError: if the file declares another kind of model under
            the name "chatgpt", or cannot be read or written.
    """

    path = system_config_path()
    with _edit_settings(path) as document:
        # `setdefault` returns the table if it is there, and adds an empty
        # one first if it is not.
        models = document.setdefault("models", {})
        taken = PLAN_MODEL_NAME in models and models[PLAN_MODEL_NAME].get("provider") != "chatgpt"
        if taken:
            msg = (
                f"The name '{PLAN_MODEL_NAME}' is already used in {path} for a model of another "
                "provider. Give that model another name there, then run "
                "'semantic-agent chatgpt login' again."
            )
            raise SystemConfigError(msg)
        table = models.setdefault(PLAN_MODEL_NAME, {})
        table["provider"] = "chatgpt"
        table["model"] = slug
    return path


@contextmanager
def _edit_settings(path: Path) -> Iterator[Any]:
    """Share the read, check and atomic write between login and the chat's /save.

    Used as ``with _edit_settings(path) as document:``. The block changes
    ``document``, which behaves like nested dictionaries; on leaving the
    block the result is checked and written. If the block raises, or the
    result is not valid, the file is left as it was. A missing file starts
    from the text that explains what can be set.

    The ``tomlkit`` library keeps every comment and the layout of the file,
    so only the values that the block sets change in it.

    Raises:
        SystemConfigError: if the file cannot be read or written, or is not
            valid before or after the change.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    try:
        # One program writes the file at a time (see lock.py).
        with project_lock(path.parent):
            if path.exists():
                # A file that cannot be read, or is not UTF-8, is a SystemConfigError.
                text = read_text_file(path, SystemConfigError)
            else:
                text = DEFAULT_SYSTEM_CONFIG
            document = tomlkit.parse(text)
            # Check the file as it is: we do not build on a file with a mistake in it.
            # (A model's table that is wrong is no such mistake: it is left
            # out when the file is read, and stays in the file as it is.)
            SystemConfig.read(document.unwrap(), str(path))
            # Here the caller's block runs and makes its changes.
            yield document
            # Check the result before writing it: every project reads this
            # file, so a mistake in it would stop every command.
            changed = SystemConfig.read(document.unwrap(), str(path))
            write_safely(path, tomlkit.dumps(document).encode("utf-8"))
            log.debug("wrote the system settings file %s: %s", path, tables_in_short(changed))
    except ValidationError as error:
        msg = f"invalid settings in {path}:\n{describe_problems(error)}"
        raise SystemConfigError(msg) from error
    except (OSError, TOMLKitError) as error:
        msg = f"cannot edit {path}: {error}"
        raise SystemConfigError(msg) from error
