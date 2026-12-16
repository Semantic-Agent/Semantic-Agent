"""The system workspace: the folder ``~/.semantic-agent/``, shared by everything you work on.

A project has a workspace of its own. The system workspace is the tool's:
there is one per person and machine, and every project can read it. It holds
what describes you and your machine rather than one project. Today that is
three files of yours, all optional, and two things the tool makes when it
needs them::

    ~/.semantic-agent/
        config.toml        the usual model, the usual limits, your name
        models.toml        the models you can reach (see ``models_file.py``)
        AGENTS.md          notes for the agents, passed on in every project
                           (read by ``agents/context.py``)
        logs/              the debug logs of commands run outside any project
        cache/lock         the lock that lets one program write the settings at a time

Example ``config.toml``::

    [you]
    name = "Ann"

    [alignments]
    license = "https://creativecommons.org/licenses/by/4.0/"

    [agents]
    model = "local"

and ``models.toml`` beside it::

    [models.local]
    provider = "openai-compatible"
    base_url = "http://localhost:8000/v1"
    model = "the-name-the-server-uses"

The tables are the same as in a workspace's manifest and in a project's
models file (see ``settings.py``); a project's values win over these. Both
files are written by 'semantic-agent config --create', and by
'semantic-agent init' where they are missing. A project can also turn the system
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
from pathlib import Path
from typing import Self

from pydantic import ValidationError, ValidationInfo, model_validator

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.models_file import (
    models_file_beside,
    open_models_file,
    read_models_file,
    save_models_file,
    save_with_settings,
    write_models_starter,
)
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import (
    DEFAULT_MODEL_NAME,
    PLAN_MODEL_NAME,
    PROGRAM_MODELS,
    ModelConfig,
    SettingsTables,
    describe_problems,
    put_agent_settings,
    put_model,
    table_of,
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

# The line of the starter file that names the usual model, and the same
# line as a comment. The starter file is written with the comment when the
# models file does not declare that model (see ``create_system_files``).
_USUAL_MODEL_LINE = f'model = "{DEFAULT_MODEL_NAME}"       # one of the models in models.toml'
_USUAL_MODEL_AS_COMMENT = "# " + _USUAL_MODEL_LINE

# The text a new system settings file starts with. One line of it is in
# force: the model agents use. Everything else is a comment, and shows what
# can be set.
DEFAULT_SYSTEM_CONFIG = f"""\
# Semantic Agent: settings for all your work.
#
# A project's .semantic-space/config.toml can override these settings.

# Your name. It is written into what you accept, reject and verify.
#
# [you]
# name = "Your Name"

# The language models agents may use are declared in models.toml, beside
# this file. Keys are never written in either file: they are read from the
# environment (ANTHROPIC_API_KEY, OPENAI_API_KEY).
# To use your ChatGPT plan, run 'semantic-agent chatgpt login' and choose a model.

[agents]
{_USUAL_MODEL_LINE}
# max_steps = 24
# max_seconds = 600
# outline_classes = 150 # how much of each class hierarchy agents are shown up front
# auto_memory = false   # true: the assistant may ask by itself to verify a block
# judge_model = "claude" # which model makes judgments; without it, the model of the run
# judge_effort = "high" # how hard it thinks for a judgment; without it, its own level or the run's
# max_judgments = 50    # how many new judgments one call of 'alignment judge' may make
# max_questions = 20    # how many questions an agent may put to the judge in one run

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
    """The system's settings: ``[you]`` and the agent settings, and the models of its models file.

    These are exactly the tables of ``SettingsTables``; this class adds one rule.
    """

    # A "model validator" is an extra check that pydantic runs after it has
    # checked every field on its own.
    @model_validator(mode="after")
    def _agents_use_a_declared_model(self, info: ValidationInfo) -> Self:
        # This file is read by every project, so the model it names must be
        # one it declares itself: it cannot count on a project's models.
        # (What [agents] names may be NAME:MODEL-ID: the table is what must
        # be declared.)
        named = self.agents.model
        chosen = table_of(named) if named is not None else None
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
                f"agents.model is '{named}', but no [models.{chosen}] is declared "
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


def system_models_path() -> Path:
    """Return the path of the system's models file. It may not exist yet."""

    return models_file_beside(system_config_path())


def load_system_config() -> SystemConfig:
    """Read and check the system settings file and the models file beside it.

    A missing file is not a mistake: it means "nothing is set", and every
    setting keeps its built-in value.

    Raises:
        SystemConfigError: if a file cannot be read, is not valid TOML, or
            breaks one of the rules described by the config classes.
    """

    path = system_config_path()

    # Step 1: the models, from the models file. They are plain dictionaries
    # here, and are checked in step 3.
    models = read_models_file(system_models_path(), SystemConfigError)

    # Step 2: read the settings file into plain Python dictionaries. (A file
    # that cannot be read, or is not UTF-8, is a SystemConfigError.)
    try:
        data = tomllib.loads(read_text_file(path, SystemConfigError))
    except FileNotFoundError:
        log.log(DETAIL, "there is no system settings file at %s: it sets nothing", path)
        if not models:
            return SystemConfig()
        data = {}
    except tomllib.TOMLDecodeError as error:
        msg = f"{path} is not valid TOML: {error}"
        raise SystemConfigError(msg) from error

    # Step 3: let pydantic check the dictionaries against SystemConfig. A
    # model's table that is wrong is left out, and does not stop the tool
    # (see ``SettingsTables.read``); any other mistake does.
    try:
        config = SystemConfig.read(data, path, models)
    except ValidationError as error:
        msg = f"{path} is not valid:\n{describe_problems(error)}"
        raise SystemConfigError(msg) from error

    for wrong in config.left_out:
        # The rule that refused the table is said in its own words. Those
        # never repeat a value of the file.
        log.debug("left out, and not to be used: %s", wrong.said)
    log.log(DETAIL, "read the system settings file %s: %s", path, tables_in_short(config))
    return config


def create_system_files() -> list[Path]:
    """Write the starter system settings file and the starter models file, where missing.

    Neither file is ever replaced here. The folder is created if it does
    not exist yet. The models file comes first: the settings file names
    one of its models as the usual one.

    Returns:
        The paths of the files that were written: both, one, or none.

    Raises:
        SystemConfigError: if a file cannot be written, or the models file
            that is there cannot be read.
        LockError: if another program is changing the folder for too long.
    """

    written = []
    models_path = system_models_path()
    if write_models_starter(models_path, SystemConfigError):
        written.append(models_path)

    path = system_config_path()
    try:
        # One program writes the file at a time. The lock is the same kind
        # as a project's (see lock.py), taken on the system workspace.
        with project_lock(path.parent):
            if not path.exists():
                write_safely(path, _starter_settings().encode("utf-8"))
                written.append(path)
                log.debug("wrote a starter system settings file: %s", path)
            else:
                log.debug("the system settings file %s is there already: nothing is written", path)
    except OSError as error:
        msg = f"cannot write {path}: {error}"
        raise SystemConfigError(msg) from error
    return written


def _starter_settings() -> str:
    """Return the text a new system settings file starts with.

    It names Claude as the model agents use. If the models file that is
    there does not declare that model, the line is written as a comment: a
    settings file that names a model nobody declares would stop every
    command.
    """

    declared = read_models_file(system_models_path(), SystemConfigError)
    if DEFAULT_MODEL_NAME in declared:
        return DEFAULT_SYSTEM_CONFIG
    return DEFAULT_SYSTEM_CONFIG.replace(_USUAL_MODEL_LINE, _USUAL_MODEL_AS_COMMENT)


def save_system_settings(
    *, model_name: str, model: ModelConfig, max_steps: int, auto_memory: bool
) -> Path:
    """Write agent settings into the system's files, as your defaults from now on.

    Two files are written. The model's own table goes into the models file
    (see ``put_model`` in ``settings.py``); a model the file does not
    declare yet gets a table there, so that every workspace can use it.
    Which model agents use, and the limits, go into the settings file (see
    ``put_agent_settings``). A file that is not there yet is created.

    Returns:
        The path of the settings file.

    Raises:
        SystemConfigError: if a file cannot be read or written, or the
            settings would not be valid afterwards. In each case both are
            left as they were.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    path = system_config_path()
    models_path = system_models_path()
    try:
        # One program writes the files at a time (see lock.py).
        with project_lock(path.parent):
            if path.exists():
                # A file that cannot be read, or is not UTF-8, is a SystemConfigError.
                text = read_text_file(path, SystemConfigError)
            else:
                text = DEFAULT_SYSTEM_CONFIG
            # tomlkit keeps every comment and the layout of a file, so only
            # the values set below change in it.
            document = tomlkit.parse(text)
            models_document = open_models_file(models_path, SystemConfigError)

            put_model(models_document, model_name=model_name, model=model, declare_model=True)
            put_agent_settings(
                document, model_name=model_name, max_steps=max_steps, auto_memory=auto_memory
            )

            # Check the result before writing it: every project reads these
            # files, so a mistake in them would stop every command. (A
            # model's table that is wrong is no such mistake: it is left
            # out when the files are read, and stays as it is.)
            changed = SystemConfig.read(
                document.unwrap(), path, models_document.unwrap().get("models", {})
            )
            # The two files are written as one step: both, or neither.
            save_with_settings(
                models_path, models_document, path, tomlkit.dumps(document), SystemConfigError
            )
            log.debug("wrote the system settings file %s: %s", path, tables_in_short(changed))
    except ValidationError as error:
        msg = f"invalid settings in {path}:\n{describe_problems(error)}"
        raise SystemConfigError(msg) from error
    except (OSError, TOMLKitError) as error:
        msg = f"cannot edit {path}: {error}"
        raise SystemConfigError(msg) from error
    return path


def save_chatgpt_model(slug: str) -> Path:
    """Save the public model ID selected at login, keeping existing choices and comments.

    The model is declared as ``[models.chatgpt]`` in the system's models
    file. Nothing else changes: which model agents use by default stays as
    it was.

    Returns:
        The path of the models file.

    Raises:
        SystemConfigError: if the file declares another kind of model under
            the name "chatgpt", or cannot be read or written.
    """

    import tomlkit

    path = system_models_path()
    try:
        # One program writes the file at a time (see lock.py).
        with project_lock(path.parent):
            document = open_models_file(path, SystemConfigError)
            if "models" not in document:
                # A "super table" is one that only holds other tables: it
                # gets no [models] line of its own in the file.
                document["models"] = tomlkit.table(is_super_table=True)
            models = document["models"]
            taken = (
                PLAN_MODEL_NAME in models and models[PLAN_MODEL_NAME].get("provider") != "chatgpt"
            )
            if taken:
                msg = (
                    f"The name '{PLAN_MODEL_NAME}' is already used in {path} for a model of "
                    "another provider. Give that model another name there, then run "
                    "'semantic-agent chatgpt login' again."
                )
                raise SystemConfigError(msg)
            if PLAN_MODEL_NAME not in models:
                models[PLAN_MODEL_NAME] = tomlkit.table()
            table = models[PLAN_MODEL_NAME]
            table["provider"] = "chatgpt"
            table["model"] = slug
            save_models_file(path, document)
    except OSError as error:
        msg = f"cannot edit {path}: {error}"
        raise SystemConfigError(msg) from error
    return path
