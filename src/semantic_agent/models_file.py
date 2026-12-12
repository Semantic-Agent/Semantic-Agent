"""The models file ``models.toml``: where the language models are declared.

There can be two such files, and each lies beside a settings file::

    ~/.semantic-agent/
        config.toml        the system settings file (see ``system.py``)
        models.toml        the models you can reach, for all your work
    coins/.semantic-space/
        config.toml        the manifest of a project (see ``workspace.py``)
        models.toml        the models of this project

A models file holds ``[models.NAME]`` tables and nothing else::

    [models.claude]
    provider = "anthropic"
    model = "claude-opus-5-5"

    [models.local]
    provider = "openai-compatible"
    base_url = "http://localhost:8000/v1"
    model = "the-name-the-server-uses"

It is the only place for them. A ``[models.NAME]`` table in a settings file
is left out and said (see ``SettingsTables.read`` in ``settings.py``). So
the models can be replaced as a whole, with 'semantic-agent models init
--force', and nothing else that is set is touched.

A key is never written into a models file: it is read from the shell.

How the parts fit together:

* ``read_models_file`` gives the tables of a file as dictionaries. Whoever
  reads a settings file hands them to ``SettingsTables.read``, which checks
  each table.
* ``open_models_file`` and ``save_models_file`` are for changing one table
  and keeping the rest of the file, comments included (``/save`` in a chat,
  and 'semantic-agent chatgpt login').
* ``save_with_settings`` writes a models file and the settings file beside
  it as one step: both, or neither (``/save``).
* ``write_models_starter`` writes the file a person starts from.

The error a mistake in the file is said with is the caller's: a
``SystemConfigError`` for the system's file, a ``ManifestError`` for a
project's. Each function takes that class as ``error``.
"""

from __future__ import annotations

import logging
import tomllib
from typing import TYPE_CHECKING, Any

from semantic_agent.lock import project_lock
from semantic_agent.ontology.changes import contents_of, put_back
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import DEFAULT_MODEL_ID, MODELS_FILE_NAME

# Imported only for the type annotations: `TYPE_CHECKING` is true while a
# type checker reads the file, and false when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

    from semantic_agent.errors import SemanticAgentError

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# How a models file begins. A file that the tool makes for one table (see
# ``open_models_file``) begins with these lines and holds nothing else.
MODELS_FILE_HEAD = """\
# Semantic Agent: the language models agents may use.
# A key is never written here: it is read from your shell
# (ANTHROPIC_API_KEY, OPENAI_API_KEY). 'semantic-agent models' shows
# whether each model can be reached.
"""

# The text a new models file starts with: three models, each in force.
# Claude is declared as the tool has it built in, effort included. Claude
# and the model at OpenAI need their key in the shell; the third is a
# server of the person's own, whose address and model name are theirs to
# put right.
DEFAULT_MODELS_FILE = f"""\
{MODELS_FILE_HEAD}
[models.claude]
provider = "anthropic"
model = "{DEFAULT_MODEL_ID}"
effort = "medium"                       # low, medium, high, xhigh or max

[models.openai]
provider = "openai"                     # OpenAI itself, with OPENAI_API_KEY
model = "gpt-6-luna"

[models.local]
provider = "openai-compatible"          # a server of your own: vLLM, Ollama
base_url = "http://localhost:8000/v1"   # where the server listens
model = "the-name-the-server-uses"
"""


def models_file_beside(settings_file: Path) -> Path:
    """Return the path of the models file that belongs to ``settings_file``.

    It is the file ``models.toml`` in the same folder. It may not exist.
    """

    return settings_file.with_name(MODELS_FILE_NAME)


def read_models_file(path: Path, error: type[SemanticAgentError]) -> dict[str, Any]:
    """Return the tables of the models file ``path``, by the name of the model.

    Each table is a plain dictionary, not checked yet: that is done by
    ``SettingsTables.read``, one table at a time. A missing file is not a
    mistake: it declares no model, and an empty dictionary is returned.

    Raises:
        error: if the file cannot be read, is not valid TOML, or holds
            anything but ``[models.NAME]`` tables.
    """

    try:
        data = tomllib.loads(read_text_file(path, error))
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as problem:
        msg = f"{path} is not valid TOML: {problem}"
        raise error(msg) from problem
    return _the_tables(data, path, error)


def _the_tables(
    data: dict[str, Any], path: Path, error: type[SemanticAgentError]
) -> dict[str, Any]:
    """Return the ``[models.NAME]`` tables of what a models file holds.

    Raises:
        error: if the file holds anything else. A setting written into the
            wrong file would otherwise count for nothing, and nobody would
            be told.
    """

    others = sorted(key for key in data if key != "models")
    tables = data.get("models", {})
    if others or not isinstance(tables, dict):
        found = ", ".join(others) or "models"
        msg = (
            f"{path} is not valid: a models file holds [models.NAME] tables only "
            f"(found: {found}). Everything else is set in {path.with_name('config.toml')}"
        )
        raise error(msg)
    return tables


def open_models_file(path: Path, error: type[SemanticAgentError]) -> Any:
    """Read the models file ``path`` for changing it, and return it as a document.

    The ``tomlkit`` library reads a TOML file into something that behaves
    like nested dictionaries, and writes it back with every comment and the
    layout as they were. A file that is not there yet starts as the few
    lines that say what the file is for: no model is put into it.

    The caller changes the document, checks it, and hands it to
    ``save_models_file``. The caller also holds the lock of the folder.

    Raises:
        error: as ``read_models_file``.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    try:
        text = read_text_file(path, error)
    except FileNotFoundError:
        text = MODELS_FILE_HEAD
    try:
        document = tomlkit.parse(text)
    except TOMLKitError as problem:
        msg = f"{path} is not valid TOML: {problem}"
        raise error(msg) from problem
    # The same rule as when the file is read: models only.
    _the_tables(document.unwrap(), path, error)
    return document


def save_models_file(path: Path, document: Any) -> None:
    """Write ``document``, a models file changed by the caller, to ``path``.

    The caller holds the lock of the folder, and turns an ``OSError`` into
    the error of its own kind.
    """

    import tomlkit

    path.parent.mkdir(parents=True, exist_ok=True)
    write_safely(path, tomlkit.dumps(document).encode("utf-8"))
    # The names only: a table can hold the address of a server.
    names = ", ".join(sorted(document.get("models", {}))) or "none"
    log.debug("wrote the models file %s: models %s", path, names)


def save_with_settings(
    models_path: Path,
    models_document: Any | None,
    settings_path: Path,
    settings_text: str,
    error: type[SemanticAgentError],
) -> None:
    """Write a models file and the settings file beside it: both, or neither.

    ``/save`` in a chat changes two files, the model's table in the one and
    which model agents use in the other. The models file is written first.
    If the settings file then cannot be written, the models file is made
    what it was, or taken away again if it was not there before: half a
    save would leave a table that nothing names, or one changed without
    anybody having been told. Accepting a proposal treats its files the
    same way (``proposals/decide.py``).

    ``models_document`` is the changed models file, or ``None`` if only
    the settings file is to be written. The caller holds the lock of the
    folder.

    Raises:
        OSError: if a file cannot be written. Both are then as they were.
        error: if the settings file could not be written and the models
            file could not be put back either. The message names the file
            that is left changed.
    """

    before = contents_of(models_path)
    if models_document is not None:
        save_models_file(models_path, models_document)
    try:
        write_safely(settings_path, settings_text.encode("utf-8"))
    except BaseException as failure:
        # The write failed, or the person pressed Ctrl-C (`BaseException`
        # covers both). The models file is put back if it is no longer
        # what it was.
        if contents_of(models_path) != before:
            try:
                put_back(models_path, before)
            except OSError as problem:
                msg = (
                    f"cannot write {settings_path}: {failure}. And {models_path}, which was "
                    f"written first, could not be put back as it was: {problem}. It is left "
                    "changed: look at the table of the model in it"
                )
                raise error(msg) from failure
            log.debug(
                "the settings file %s could not be written: the models file %s is put back "
                "as it was",
                settings_path,
                models_path,
            )
        raise  # pass the same error on to the caller


def write_models_starter(
    path: Path, error: type[SemanticAgentError], *, replace: bool = False
) -> bool:
    """Write the starter models file to ``path``. Return whether it was written.

    A file that is there already is left as it is, and ``False`` is
    returned, unless ``replace`` is true: then the starter takes its place,
    whole, and nothing of the old file is kept.

    Raises:
        error: if the file cannot be written.
        LockError: if another program is changing the folder for too long.
    """

    try:
        # One program writes into the folder at a time (see lock.py).
        with project_lock(path.parent):
            there = path.exists()
            if there and not replace:
                log.debug("the models file %s is there already: nothing is written", path)
                return False
            write_safely(path, DEFAULT_MODELS_FILE.encode("utf-8"))
    except OSError as problem:
        msg = f"cannot write {path}: {problem}"
        raise error(msg) from problem
    if there:
        log.debug("replaced the models file %s with the starter file", path)
    else:
        log.debug("wrote a starter models file: %s", path)
    return True
