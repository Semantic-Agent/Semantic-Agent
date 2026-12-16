"""The workspace of a project: the hidden folder ``.semantic-space/`` in a folder of yours.

A **project folder** is any folder you work in. It is yours: it holds your
ontology files, data and documents, arranged as you like. Everything
Semantic Agent records about the project goes into one hidden folder inside
it, the **project workspace**::

    coins/                          the project folder: yours
    ├── CIDOC_CRM_v7.1.3.owl        your files
    └── .semantic-space/            the project workspace: the tool's
        ├── config.toml             the manifest (see below)
        ├── models.toml             the models of this project (see models_file.py)
        ├── switches.toml           which tools and agents are on (see switches.py)
        ├── profiles/               profiles: files of switches with a name
        ├── ontologies/crm/         what the tool keeps of the ontology "crm"
        │   ├── base.owl                its own copy of your file, as it was when added
        │   ├── accepted.ttl            statements that were added
        │   └── removed.json            statements that were taken out
        ├── blocks/                 blocks
        ├── proposals/              proposals
        ├── alignments/             alignments: pairs between two ontologies
        ├── history/changes.jsonl   every decision, in order
        ├── runs/                   agent runs and chats
        ├── state.json              where each ontology stands (see state.py)
        ├── large-matcher-files.json    the files in the project folder that runs of the
        │                           large matcher made: their notes (agents/notetaker.py)
        └── cache/                  can be deleted: the endpoint's store and pid
                                    file, the debug logs, the lock

So your files and the tool's are never mixed, and the hidden folder holds
the state of the project: move or copy the project folder, and it comes
along.

The file ``config.toml`` in the workspace (the "manifest") says:

* which ontology files belong to the project,
* which SPARQL endpoints Semantic Agent should run for it, and
* which model agents use, and how long a run may take, and
* which tools the assistant may call less freely here than it is built to
  (the table ``[levels]``; see ``tools/levels.py``), and
* which profile of switches the project uses, if any (the table
  ``[switches]``; see ``switches.py``).

The third of these can also be written once for all projects, in the system
settings file (see ``system.py``). A workspace reads both; where both say
something, the manifest wins (``Workspace.settings``).

The models themselves are declared in the file ``models.toml`` beside the
manifest, and in the one beside the system settings file (see
``models_file.py``). A ``[models.NAME]`` table in a manifest is left out
and said.

A project can also stand by itself. With this in its manifest::

    [system]
    system_workspace = false

nothing is read from the system workspace for it: no settings, no name, no
notes for the agents. Everything then comes from the manifest and the
project folder, so the project behaves the same on every machine.

This module does six things:

1. describes what a valid manifest looks like (the ``...Config`` classes;
   those for models and agents are in ``settings.py``),
2. finds the project a folder belongs to (``find_project``), and reads
   and checks its manifest (``Workspace.load``),
3. says where every file of the workspace is, and loads an ontology
   (``Workspace.load_graph``, ``Workspace.load_snapshot``),
4. writes a manifest: a starter one for a new project (``create_manifest``),
   and changed agent settings into an existing one (``save_settings``),
5. writes what a project declares as text (``status_as_text``): the command
   ``status`` and the chat's /status both print it,
6. writes the settings in force as text (``config_as_text``): the command
   ``config`` prints it.

Example manifest::

    [ontologies.people]
    source = "ontologies/people.ttl"     # relative to the project folder

    [endpoints.workspace]
    kind = "managed"
    engine = "oxigraph"
    port = 7878
"""

import logging
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, Field, ValidationError, model_validator
from rdflib import Graph

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.models_file import (
    models_file_beside,
    open_models_file,
    read_models_file,
    save_with_settings,
    write_models_starter,
)
from semantic_agent.ontology import Ontology, Snapshot, load_graph, load_snapshot
from semantic_agent.ontology.formats import read_text_file
from semantic_agent.settings import (
    BUILT_IN,
    PROGRAM_MODELS,
    PROJECT,
    ModelConfig,
    Name,
    Settings,
    SettingsTables,
    StrictModel,
    describe_model,
    describe_problems,
    layer_settings,
    put_agent_settings,
    put_model,
    table_of,
    tables_in_short,
)
from semantic_agent.system import (
    SystemConfig,
    load_system_config,
    system_config_path,
    system_models_path,
)

# ---------------------------------------------------------------------------
# Fixed names and defaults
# ---------------------------------------------------------------------------

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The hidden folder, inside a project folder, that is the project workspace.
# The system workspace has another name (``.semantic-agent``, see
# ``system.py``), so that the two are never taken for each other.
SPACE_DIR_NAME = ".semantic-space"

# The manifest file inside the project workspace. A folder is a project if
# it has this file.
MANIFEST_NAME = "config.toml"

# A folder inside the project workspace for things Semantic Agent creates and
# can always re-create: the endpoint's database, log files, input history.
# It is safe to delete.
CACHE_DIR_NAME = "cache"

# What `semantic-agent init` writes as `.gitignore` into a new project
# workspace: the workspace is made to be kept under version control together
# with the project, all of it except the cache.
SPACE_GITIGNORE = f"""\
# Semantic Agent: everything in this folder is the state of the project and
# worth keeping, except the cache, which is rebuilt when needed.
{CACHE_DIR_NAME}/
"""

# Managed servers only listen on this address. 127.0.0.1 means "this computer
# only", so the server cannot be reached from the network.
MANAGED_HOST = "127.0.0.1"

# The port Oxigraph uses when you do not choose one.
DEFAULT_MANAGED_PORT = 7878

# The text that `semantic-agent init` writes as the manifest of a new project.
DEFAULT_MANIFEST = f"""\
# Semantic Agent: the manifest of this project.

# The ontologies of the project, each in its own table. "semantic-agent add
# FILE" writes the table for you and takes a copy of the file to work from.
# Paths are relative to the project folder: the folder that holds
# {SPACE_DIR_NAME}/.
#
# [ontologies.example]
# source = "ontologies/example.ttl"
# iri = "http://example.org/ontology"   # only if you want to name the ontology yourself:
#                                       # without it, the address the file states is used

# A SPARQL server that Semantic Agent starts, loads and stops itself.
[endpoints.workspace]
kind = "managed"
engine = "oxigraph"
port = {DEFAULT_MANAGED_PORT}

# The language models agents may use are declared in models.toml, beside
# this file. Keys are never written in either file: they are read from the
# environment (ANTHROPIC_API_KEY, OPENAI_API_KEY).
#
# [agents]
# model = "claude"      # which of the models agents use unless told otherwise
# max_steps = 24
# max_seconds = 600
# outline_classes = 150 # how much of each class hierarchy agents are shown up front
# auto_memory = false   # true: the assistant may ask by itself to verify a block
# judge_model = "claude" # which model makes judgments; without it, the model of the run
# judge_effort = "high" # how hard it thinks for a judgment; without it, its own level or the run's
# max_judgments = 50    # how many new judgments one call of 'alignment judge' may make
# max_questions = 20    # how many questions an agent may put to the judge in one run

# A tool can be made stricter for this project, never looser. "ask": you
# are asked in a chat before the assistant runs it. "never": the assistant
# cannot run it. Your own commands are not held back. The names of the
# tools: semantic-agent tool list
#
# [levels]
# write_block = "ask"     # you are asked before the assistant writes a block
# sync_memory = "never"   # the assistant cannot bring the memory up to date

# Models, limits, your name and notes for the agents can also be written once
# for all your projects, in ~/.semantic-agent/ (the system workspace). This
# project reads them, and what is written here wins. To make the project
# stand by itself, turn the system workspace off; everything then comes from
# this file and from the project folder.
#
# [system]
# system_workspace = false
#
# [you]
# name = "Your Name"    # written into what you accept, reject and verify
"""

# ---------------------------------------------------------------------------
# What a valid manifest looks like
# ---------------------------------------------------------------------------
#
# The tables for models and agents are described in ``settings.py``; the
# tables for ontologies and endpoints, and the manifest as a whole, here.


class ManifestError(SemanticAgentError):
    """The manifest is missing, cannot be read, or contains a mistake."""


def _an_address(value: str) -> str:
    """Check that ``value`` is a full address, such as ``http://example.org/ontology``.

    A full address begins with a scheme ("http:", "urn:") and has no space in it.
    """

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*:\S+", value):
        msg = f"write a full address, such as http://example.org/ontology; '{value}' is not one"
        raise ValueError(msg)
    return value


class OntologyConfig(StrictModel):
    """One ``[ontologies.<name>]`` table: where the ontology file is."""

    # Path of the file. If it is relative, it is relative to the project folder.
    source: Path

    # The address the ontology is named by, where you want to say it
    # yourself: it then counts before anything the file says of itself (see
    # ``Workspace.iri_of``). It names the ontology in what the tool shows
    # and writes; the ontology's file is not changed.
    iri: Annotated[str, AfterValidator(_an_address)] | None = None


class ManagedEndpointConfig(StrictModel):
    """One ``[endpoints.<name>]`` table: a SPARQL server we run ourselves.

    "Managed" means Semantic Agent starts the server, loads data into it and
    stops it. You do not have to install or launch a server by hand.
    """

    # `Literal[...]` means the value must be exactly one of the listed strings.
    # Today there is one kind and one engine; more can be added to these lists.
    kind: Literal["managed"]
    engine: Literal["oxigraph"] = "oxigraph"

    # Ports below 1024 are reserved for the operating system, and 65535 is the
    # highest port number that exists. `ge` = greater or equal, `le` = less or equal.
    port: int = Field(default=DEFAULT_MANAGED_PORT, ge=1024, le=65535)

    @property
    def url(self) -> str:
        """Address of the server, for example ``http://127.0.0.1:7878``."""

        return f"http://{MANAGED_HOST}:{self.port}"


class SystemSwitch(StrictModel):
    """The ``[system]`` table: whether this project uses the system workspace."""

    # True: the system workspace (``~/.semantic-agent/``) is read, and this
    # manifest goes on top of it. False: nothing of it is read for this
    # project; the manifest and the project folder hold everything.
    system_workspace: bool = True


def _the_name_of_a_tool(name: str) -> str:
    """Check that ``name``, written in the table ``[levels]``, is the name of a tool."""

    # Imported here, not at the top: the tools read this file for the word
    # "Workspace".
    from semantic_agent.tools import default_registry

    if default_registry().find(name) is None:
        msg = f"there is no tool called '{name}'; see 'semantic-agent tool list'"
        raise ValueError(msg)
    return name


def _a_level_to_set(level: str) -> str:
    """Check that ``level``, written in the table ``[levels]``, is "ask" or "never".

    The settings can make a tool stricter than it is built, never looser:
    "free" and "judge" are refused, like any other word.
    """

    # Imported here, not at the top: the tools read this file for the word
    # "Workspace".
    from semantic_agent.tools.levels import LEVELS_TO_SET

    if level not in LEVELS_TO_SET:
        msg = 'a level can only be made stricter: write "ask" or "never"'
        raise ValueError(msg)
    return level


# What a profile of switches may be called: letters, digits, "-" and "_".
# The name becomes the name of a file, ``profiles/NAME.toml``, so nothing
# that could lead out of that folder is allowed in it.
PROFILE_NAME_PATTERN = r"[A-Za-z0-9_-]+"
PROFILE_NAME_RULE = "a profile's name is made of letters, digits, '-' and '_'"


def _a_profile_name(name: str) -> str:
    """Check that ``name``, written in the table ``[switches]``, can be a profile's name.

    Whether there is a profile of that name is looked up when the switches
    are read (``switches_of`` in ``switches.py``), and not here: a project
    whose profile has gone must still load, so that it can be put right.
    """

    import re

    if not re.fullmatch(PROFILE_NAME_PATTERN, name):
        raise ValueError(PROFILE_NAME_RULE)
    return name


ProfileName = Annotated[str, AfterValidator(_a_profile_name)]


class SwitchesTable(StrictModel):
    """The ``[switches]`` table: the profile of switches this project uses.

    A profile is a file that says which tools and agents are switched on
    (see ``switches.py``). The command ``semantic-agent switches --use NAME``
    writes this line, and ``--use-none`` takes it out.
    """

    # None: no profile is in use, and the project's own switches.toml holds.
    profile: ProfileName | None = None


# One line of the table [levels]: the name of a tool, and the level it is
# to have at least. `AfterValidator` adds a check of our own to a type:
# pydantic runs the function on every value of that type.
ToolName = Annotated[str, AfterValidator(_the_name_of_a_tool)]
LevelToSet = Annotated[str, AfterValidator(_a_level_to_set)]


class WorkspaceConfig(SettingsTables):
    """The whole manifest: ontologies and endpoints by name, and the settings tables.

    The tables ``[you]`` and ``[agents]`` come from ``SettingsTables``, and so
    do the models, which are read from the models file beside the manifest.
    """

    # `default_factory=dict` means: if the section is missing, use an empty dict.
    ontologies: dict[Name, OntologyConfig] = Field(default_factory=dict)
    endpoints: dict[Name, ManagedEndpointConfig] = Field(default_factory=dict)
    system: SystemSwitch = Field(default_factory=SystemSwitch)

    # The table [levels]: the tools that the assistant may call less freely
    # in this project than it is built to. For example
    # {"write_block": "ask"}: the user is asked before a block is written.
    # It is read by ``level_of`` (tools/levels.py). Only a project has this
    # table; the system settings file does not.
    levels: dict[ToolName, LevelToSet] = Field(default_factory=dict)

    # The table [switches]: the profile of switches in use, if any. Only a
    # project has this table.
    switches: SwitchesTable = Field(default_factory=SwitchesTable)

    # A "model validator" is an extra check that pydantic runs after it has
    # checked every field on its own. We need it for a rule that involves
    # several endpoints at once: two servers cannot listen on the same port.
    @model_validator(mode="after")
    def _endpoint_ports_are_distinct(self) -> Self:
        # Remember which endpoint uses which port, e.g. {7878: "workspace"}.
        endpoint_using_port: dict[int, str] = {}

        for name, endpoint in self.endpoints.items():
            if endpoint.port in endpoint_using_port:
                other = endpoint_using_port[endpoint.port]
                msg = f"endpoints '{other}' and '{name}' both use port {endpoint.port}"
                raise ValueError(msg)
            endpoint_using_port[endpoint.port] = name

        return self


# ---------------------------------------------------------------------------
# A loaded workspace
# ---------------------------------------------------------------------------


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Workspace:
    """A project's workspace: its folder, its checked manifest, and the system's settings."""

    root: Path  # the project folder (yours); the workspace is the hidden folder in it
    config: WorkspaceConfig  # the contents of the manifest

    # The contents of the system settings file (see ``system.py``). It is
    # empty if there is no such file, or if the project has turned the
    # system workspace off; then only the manifest counts.
    system_settings: SystemConfig = field(default_factory=SystemConfig)

    # The profile of switches named for this one run, with the option
    # --profile. It holds in place of the profile the manifest names (see
    # ``switches.py``). None: the option was not given.
    profile_of_this_run: str | None = None

    @property
    def uses_system(self) -> bool:
        """True unless the manifest turns the system workspace off for this project."""

        return self.config.system.system_workspace

    @property
    def settings(self) -> Settings:
        """Your name, the models and the agent settings in use.

        They are the manifest's on top of the system's (see ``layer_settings``).
        """

        return layer_settings(self.system_settings, self.config)

    @property
    def space(self) -> Path:
        """The project workspace: the hidden folder that holds everything we record."""

        return space_dir(self.root)

    @property
    def manifest(self) -> Path:
        """Path of the manifest file."""

        return manifest_path(self.root)

    @property
    def models_file(self) -> Path:
        """Path of the project's models file, beside the manifest. It may not exist."""

        return models_file_beside(self.manifest)

    @property
    def cache_dir(self) -> Path:
        """Folder for things we create and can re-create (see CACHE_DIR_NAME)."""

        return self.space / CACHE_DIR_NAME

    @property
    def blocks_dir(self) -> Path:
        """Folder in which blocks are kept (see ``blocks/store.py``).

        Unlike ``cache_dir``, this folder holds permanent records and belongs
        under version control together with the project.
        """

        return self.space / "blocks"

    @property
    def replaced_dir(self) -> Path:
        """Folder in which the earlier content of files the assistant wrote again is kept.

        Only the program writes here (see ``assistant_files.py``): a copy of
        each file as it was, under the path it has in the project folder and
        the moment. It may not exist yet.
        """

        return self.space / "replaced"

    @property
    def proposals_dir(self) -> Path:
        """Folder in which proposals are kept (see ``proposals/store.py``).

        Like ``blocks_dir`` it holds permanent records.
        """

        return self.space / "proposals"

    @property
    def switches_file(self) -> Path:
        """The project's own file of switches (see ``switches.py``). It may not exist."""

        return self.space / "switches.toml"

    @property
    def profiles_dir(self) -> Path:
        """Folder of the project's profiles of switches. It may not exist."""

        return self.space / "profiles"

    @property
    def alignments_dir(self) -> Path:
        """Folder in which alignments are kept (see ``alignments/store.py``).

        Like ``blocks_dir`` it holds permanent records.
        """

        return self.space / "alignments"

    @property
    def judgments_dir(self) -> Path:
        """Folder in which judgments are kept (see ``agents/judge.py``).

        A judgment is an answer a model gave to one question. It cost
        something to ask, so its record is permanent, like blocks.
        """

        return self.space / "judgments"

    @property
    def runs_dir(self) -> Path:
        """Folder in which the records of agent runs are kept (see ``agents/record.py``).

        A run cannot be made again, so its record is permanent, like blocks.
        """

        return self.space / "runs"

    @property
    def change_log(self) -> Path:
        """The file that records every accepted and rejected proposal.

        One line is added per decision; nothing in it is ever changed.
        """

        return self.space / "history" / "changes.jsonl"

    @classmethod
    def load(cls, root: Path, *, profile: str | None = None) -> Self:
        """Read and check the manifest of the project folder ``root``, and the system's settings.

        ``profile`` is the profile of switches named for this one run, with
        the option --profile; it is kept as ``profile_of_this_run``.

        Raises:
            ManifestError: if the manifest is missing, cannot be read, is
                not valid TOML, or breaks one of the rules described by the
                config classes.
            SystemConfigError: if the system settings file has a mistake.
        """

        manifest = manifest_path(root)

        # Step 1: read the TOML file into plain Python dictionaries. (A file
        # that cannot be read, or is not UTF-8, is a ManifestError.)
        try:
            data = tomllib.loads(read_text_file(manifest, ManifestError))
        except FileNotFoundError:
            # `from None` hides the original low-level error; our message
            # already says everything the user needs.
            # `resolve()` gives the full path, which says more than ".".
            msg = (
                f"{root.resolve()} is not a project: it has no {SPACE_DIR_NAME}/{MANIFEST_NAME}. "
                "Run 'semantic-agent init' in it to make it one, "
                "or name your project folder with --project FOLDER"
            )
            raise ManifestError(msg) from None
        except tomllib.TOMLDecodeError as error:
            msg = f"{manifest} is not valid TOML: {error}"
            raise ManifestError(msg) from error

        # Step 2: let pydantic check the dictionaries against WorkspaceConfig,
        # together with the models of the models file beside the manifest.
        # A model's table that is wrong is left out, and does not stop the
        # tool (see ``SettingsTables.read``); any other mistake does.
        try:
            config = check_manifest(data, manifest)
        except ValidationError as error:
            msg = f"{manifest} is not valid:\n{describe_problems(error)}"
            raise ManifestError(msg) from error

        for wrong in config.left_out:
            # The rule that refused the table is said in its own words.
            # Those never repeat a value of the file.
            log.debug("left out, and not to be used: %s", wrong.said)
        log.log(DETAIL, "read the manifest %s: %s", manifest, manifest_in_short(config))

        # Step 3: read the settings shared by all projects, unless this
        # project has turned the system workspace off. An empty SystemConfig
        # stands for "the system says nothing".
        project_models = models_file_beside(manifest)
        if config.system.system_workspace:
            system = load_system_config()
            elsewhere = f"in {project_models} or in {system_models_path()}"
        else:
            log.log(
                DETAIL, "this project does not use the system workspace: only its manifest counts"
            )
            system = SystemConfig()
            elsewhere = f"in {project_models} (this project does not use the system workspace)"

        # Step 4: check a rule that involves the files of both. The model a
        # manifest names for agents must be declared, in the project's
        # models file or in the system's.
        # (What [agents] names may be NAME:MODEL-ID: the table is what must
        # be declared.)
        named = config.agents.model
        chosen = table_of(named) if named is not None else None
        declared_somewhere = chosen in config.models or chosen in system.models
        # A model whose table was left out because it is wrong is declared
        # all the same: what is wrong is said about the table, and using
        # the model is refused where it is asked for (see ``model``).
        left_out = {wrong.name for wrong in (*config.left_out, *system.left_out)}
        if chosen in left_out:
            declared_somewhere = True
        # (A model of one of the two programs is there without being declared.)
        if chosen is not None and not declared_somewhere and chosen not in PROGRAM_MODELS:
            declared = ", ".join(sorted({*config.models, *system.models})) or "none"
            msg = (
                f"{manifest} is not valid:\n"
                f"  agents.model is '{named}', but no [models.{chosen}] is declared, "
                f"{elsewhere} (declared: {declared})"
            )
            raise ManifestError(msg)

        return cls(root=root, config=config, system_settings=system, profile_of_this_run=profile)

    def loaded_again(self) -> Self:
        """Read the project's files again, and keep what was said for this run.

        A chat does this after something may have changed what the project
        declares. The profile named with --profile is not in any file, so
        it is handed on here.
        """

        return type(self).load(self.root, profile=self.profile_of_this_run)

    def ontology_origin(self, name: str) -> Path:
        """Return the path of *your* file of the ontology called ``name``.

        It is where the ontology came from. A relative path in the manifest
        is taken relative to the project folder. (If ``source`` is an
        absolute path, ``/`` keeps it as it is.)
        """

        return self.root / self.config.ontologies[name].source

    def ontology_base(self, name: str) -> Path:
        """Return the path of the tool's own copy of the ontology called ``name``.

        ``semantic-agent add`` takes this copy, the *base*, when an ontology
        joins the project. From then on the tool reads the base, so the
        project stays the same whatever happens to your file. The base keeps
        your file's ending (``base.owl`` for ``people.owl``), because the
        ending helps to tell the format. An ontology that was only declared
        in the manifest has no base; this method returns the path either way.
        """

        # `suffix` is the file's ending, with its dot: ".owl" for "people.owl".
        return self.ontology_dir(name) / f"base{self.ontology_origin(name).suffix}"

    def ontology_source(self, name: str) -> Path:
        """Return the file the ontology called ``name`` is read from.

        That is the tool's own copy if it has one (see ``ontology_base``),
        and your file otherwise. Either way it is never modified.
        """

        base = self.ontology_base(name)
        if base.is_file():
            return base
        return self.ontology_origin(name)

    def ontology_dir(self, name: str) -> Path:
        """Return the folder in the workspace that holds what we keep about one ontology."""

        return self.space / "ontologies" / name

    def ontology_overlay(self, name: str) -> Path:
        """Return the path of the overlay file of the ontology called ``name``.

        The overlay holds the statements that accepted changes added to an
        ontology. It is kept in the workspace, not beside your file. The file
        exists only once a change has been accepted; this method returns its
        path either way.
        """

        return self.ontology_dir(name) / "accepted.ttl"

    def ontology_removed(self, name: str) -> Path:
        """Return the path of the removed list of the ontology called ``name``.

        The removed list names the statements that accepted changes took out
        of an ontology. Like the overlay it is kept in the workspace. The
        file exists only once something has been removed; this method returns
        its path either way.
        """

        return self.ontology_dir(name) / "removed.json"

    def require_ontology(self, name: str) -> None:
        """Make sure the manifest declares an ontology called ``name``.

        Raises:
            ManifestError: if it does not. The message lists the names it
                does declare.
        """

        if name not in self.config.ontologies:
            declared = ", ".join(sorted(self.config.ontologies)) or "none"
            msg = f"no ontology named '{name}' in {self.manifest} (declared: {declared})"
            raise ManifestError(msg)

    def usual_model_name(self) -> str | None:
        """Return the name of the model that is used when none is named.

        That is the model named in [agents]; else the only model there is.
        (With no model declared anywhere, the only one is Claude, through
        Anthropic.) The two models that are built in for the ``claude`` and
        the ``codex`` program do not count here: they are used only when
        somebody names them.

        With several models and none named in [agents] there is no usual
        one, and this returns ``None``: somebody has to say which. A chat
        then starts without a model, and the person chooses one in it. The
        same holds when the only model a file declares was left out because
        its table is wrong: no other model is taken in its place.

        The model that [agents] names is returned though its table was left
        out: whoever asks for it is told what is wrong (see ``model``).
        """

        settings = self.settings
        if settings.agents.model is not None:
            return settings.agents.model
        candidates = settings.chosen_from()
        if len(candidates) != 1:
            return None
        return candidates[0]

    def model(self, name: str | None = None) -> tuple[str, ModelConfig]:
        """Return the model agents should use, with its name.

        ``name`` names one of the models declared in the project's models
        file or in the system's. Without it, the usual model is taken (see
        ``usual_model_name``).

        A name may be followed by a colon and the ID of another model that
        is reached the same way: ``claude:claude-haiku-5-5`` is the table
        ``claude`` with that model asked for, and everything else of the
        table as it is. The name returned is the table's. The ID is taken
        as it is written: whoever is asked for the model says whether it
        exists, when the first request is sent.

        Raises:
            ManifestError: if there is no model of that name, there are
                several and none is chosen, the model's table was left out
                because it is wrong, or nothing follows the colon.
        """

        settings = self.settings
        models = settings.models

        chosen = name or self.usual_model_name()
        if chosen is None:
            # A person chooses with an option of the command, or in the
            # settings. A model that runs a specialist (the tool run_agent)
            # has an argument, and the settings are the user's (see errors.py).
            names = ", ".join(sorted(models))
            # If a table was left out, that may be why none is chosen: say it.
            left_out = "".join(f". Left out: {wrong.said}" for wrong in settings.left_out.values())
            raise ManifestError(
                "there are several models; choose one with --model, "
                "or set model in [agents]: " + names + left_out,
                for_a_model=(
                    "there are several models; choose one with the argument model, "
                    "or the user sets model in [agents]: " + names + left_out
                ),
            )

        # NAME:MODEL-ID: the table, and another model of the same kind.
        named = chosen
        chosen, colon, model_id = named.partition(":")
        if colon and (not model_id or any(sign.isspace() for sign in model_id)):
            msg = (
                f"'{named}' does not say which model: after the colon comes the ID of a "
                f"model, without spaces, such as {chosen}:MODEL-ID"
            )
            raise ManifestError(msg)

        if chosen in settings.left_out:
            # Its table is wrong. The tool runs without it, and using it is
            # what is refused, with what is wrong and where.
            msg = f"the model '{chosen}' cannot be used: {settings.left_out[chosen].said}"
            raise ManifestError(msg)

        if chosen not in models:
            where = str(self.manifest)
            if self.uses_system:
                where += f" and in {system_config_path()}"
            msg = (
                f"no model named '{chosen}' (there is: {', '.join(sorted(models))}). "
                f"Models are declared in {where}"
            )
            raise ManifestError(msg)
        declared = models[chosen]
        if not model_id or model_id == declared.model:
            return chosen, declared
        # Out of the ordinary: the table is used with another model than it
        # declares. (The ID is the name of a model, and no secret.)
        log.debug(
            "the model '%s' is asked for '%s' in place of '%s', as '%s' names it",
            chosen,
            model_id,
            declared.model,
            named,
        )
        # `model_copy(update=...)` makes a copy with one setting replaced.
        return chosen, declared.model_copy(update={"model": model_id})

    def load_graph(self, name: str) -> tuple[Graph, str]:
        """Read the ontology called ``name`` as it is now, as one graph of statements.

        "As it is now" means: the original file, minus the removed list,
        plus the overlay (see ``ontology/graph.py``).

        Returns:
            The graph, and the fingerprint of the files it was read from.

        Raises:
            ManifestError: if the manifest declares no such ontology.
            OntologyError: if the ontology cannot be read.
        """

        self.require_ontology(name)
        return load_graph(
            self.ontology_source(name), self.ontology_overlay(name), self.ontology_removed(name)
        )

    def iri_of(self, name: str, ontology: Ontology) -> str | None:
        """Return the address by which the ontology called ``name`` is named; None if it has none.

        ``ontology`` are its records. The first of these that there is:

        1. the line ``iri`` of its table in the manifest: the user's own word;
        2. what its file states: its owl:Ontology, or else its one SKOS
           concept scheme (see ``ontology/loader.py``).

        An export in a form that must name each ontology has a third way
        of its own (see ``alignments/export.py``).
        """

        stated_in_the_manifest = (
            self.config.ontologies[name].iri if name in self.config.ontologies else None
        )
        return stated_in_the_manifest or ontology.iri

    def load_snapshot(self, name: str) -> Snapshot:
        """Read the ontology called ``name`` as it is now, as records and Python classes.

        A snapshot holds the two together (see ``ontology/snapshot.py``).

        Raises:
            ManifestError: if the manifest declares no such ontology.
            OntologyError: if the ontology cannot be read.
        """

        self.require_ontology(name)
        return load_snapshot(
            self.ontology_source(name), self.ontology_overlay(name), self.ontology_removed(name)
        )


# ---------------------------------------------------------------------------
# What a project declares, as text
# ---------------------------------------------------------------------------


def status_as_text(workspace: Workspace) -> tuple[str, str | None]:
    """Write as text what a project declares: its folders, ontologies and endpoints.

    The command ``status`` and the chat's /status both print this text, so
    the two cannot come to differ. The command gets it from the tool
    ``show_status`` (``tools/project_tools.py``), which an assistant can
    call as well.

    Returns:
        The text, and the problem: None when every ontology file is there,
        otherwise one sentence that says how many are missing and what to
        do about it.
    """

    # resolve() gives the full path. The workspace is the hidden folder in the project.
    lines = [
        f"Project:   {workspace.root.resolve()}",
        f"Workspace: {workspace.space.resolve()}",
    ]

    # List the ontologies, and count the ones whose file does not exist.
    missing_files = 0
    lines.append(f"Ontologies ({len(workspace.config.ontologies)}):")
    for name in sorted(workspace.config.ontologies):
        # The file the ontology is read from: the tool's own copy if it
        # has one, and your file otherwise.
        source = workspace.ontology_source(name)
        if not source.is_file():
            lines.append(f"  {name}: {source}  [file not found]")
            missing_files += 1
        elif source == workspace.ontology_base(name):
            origin = workspace.ontology_origin(name)
            lines.append(f"  {name}: {source}  (the tool's copy of {origin})")
        else:
            lines.append(f"  {name}: {source}")

    # List the endpoints.
    lines.append(f"Endpoints ({len(workspace.config.endpoints)}):")
    for name in sorted(workspace.config.endpoints):
        endpoint = workspace.config.endpoints[name]
        lines.append(f"  {name}: {endpoint.kind} {endpoint.engine} at {endpoint.url}")

    text = "\n".join(lines)
    if missing_files == 0:
        return text, None
    # Say what to do next: a missing file can be put back, or the manifest
    # can be told where the file is now.
    problem = (
        f"{missing_files} ontology file(s) not found; put each file back at the place "
        f"shown above, or correct its source in {workspace.manifest}"
    )
    return text, problem


# ---------------------------------------------------------------------------
# The settings in force, as text
# ---------------------------------------------------------------------------

# One line of the listing: the setting's name, its value, and where it comes from.
Row = tuple[str, str, str]


def config_as_text(
    settings: Settings,
    *,
    manifest: Path | None,
    uses_system: bool,
    folder: Path,
    levels: dict[str, str] | None = None,
    profile: str | None = None,
    needs: dict[str, str] | None = None,
    only_models: bool = False,
) -> str:
    """Write as text the settings in force, and which file each one comes from.

    The command ``config`` prints this text, and nothing else writes the
    listing. Inside a project the command gets it from the tool
    ``show_config`` (``tools/project_tools.py``), which an assistant can
    call as well. Outside any project there is no workspace, and so no
    tool: the command calls this function itself, for the settings of the
    system settings file alone. The text looks like this::

        Settings files
          system   /home/ann/.semantic-agent/config.toml
          project  /data/coins/.semantic-space/config.toml
        What the project says wins over the system; what neither says is built in.

        You
          name             Ann                                           system

        Models
          claude           claude-opus-5-5, at Anthropic, effort medium  built in

        Agents
          model            not set (claude is used)                      built in
          max_steps        10                                            project

    Because the text is given to a language model too, it must never hold a
    password. A model's address may have one in it
    (``http://ann:secret@host/v1``); every model is described with
    ``describe_model``, which writes such a password as ``***``.

    Args:
        settings: the settings in force.
        manifest: the manifest of the project; None outside any project.
        uses_system: whether the system settings file counts. A project can
            turn it off; outside any project it always counts.
        folder: the project folder. Outside any project: the folder that is
            in none, which the listing then names.
            (A group "Alignments" stands before it if ``[alignments]`` sets
            a line: the licence and the base of an exported alignment.)
        levels: the table ``[levels]`` of the project: the tools it makes
            stricter. If it holds a line, a fourth group follows, "Levels",
            with a row for each tool::

                Levels
                  write_block      ask                                           project
        profile: the profile of switches the project uses (the table
            ``[switches]``). If it names one, a group "Switches" follows,
            with the one row ``profile``.
        needs: for each model by name, a line that says whether what it
            needs is there: its key, a sign-in, or a program
            (``what_models_need`` in ``agents/providers.py``). It stands
            under the model's row::

                Models
                  openai           gpt-thinker, at OpenAI                        system
                                   key: OPENAI_API_KEY is not set in this shell

            The caller hands it over, because this file knows nothing of
            the providers. A line names a variable and never holds a key.
        only_models: leave out every group but "Models". The command
            ``models`` prints the listing so.
    """

    # The files: a settings file and a models file, of the system and of the project.
    lines = ["Settings files"]
    if not uses_system:
        lines.append("  system          turned off for this project (system_workspace = false)")
    else:
        for title, path in (
            ("system", system_config_path()),
            ("system models", system_models_path()),
        ):
            if path.exists():
                lines.append(f"  {title:<15} {path}")
            else:
                lines.append(f"  {title:<15} {path}  (not there yet; 'config --create' makes it)")
    if manifest is not None:
        lines.append(f"  {'project':<15} {manifest.resolve()}")
        models_file = models_file_beside(manifest).resolve()
        if models_file.exists():
            lines.append(f"  {'project models':<15} {models_file}")
        else:
            lines.append(
                f"  {'project models':<15} {models_file}  (not there; 'models init' makes it)"
            )
    else:
        lines.append(f"  {'project':<15} none: {folder.resolve()} is not in a project")
    lines.append("What the project says wins over the system; what neither says is built in.")

    # The settings, in three groups.
    groups = {
        "You": _rows_about_you(settings),
        "Models": _rows_about_models(settings),
        "Agents": _rows_about_agents(settings),
    }
    about_alignments = _rows_about_alignments(settings)
    if about_alignments:
        groups["Alignments"] = about_alignments
    if levels:
        # Only a project can set a level, so each row comes from the project.
        groups["Levels"] = [(tool, level, PROJECT) for tool, level in levels.items()]
    if profile:
        # Only a project names a profile in use.
        groups["Switches"] = [("profile", profile, PROJECT)]
    if only_models:
        groups = {"Models": groups["Models"]}
    # Every value is padded to the width of the longest one, so that the
    # sources line up in one column.
    width = max(len(value) for rows in groups.values() for _name, value, _origin in rows)
    for title, rows in groups.items():
        lines.append("")
        lines.append(title)
        for name, value, origin in rows:
            lines.append(f"  {name:<16} {value:<{width}}  {origin}")
            if title == "Models" and needs and name in needs:
                # Whether the model's key, sign-in or program is there.
                lines.append(f"  {'':<16} {needs[name]}")
    # The tables of models that are not used: said here with what is wrong
    # and where.
    left_out = settings.left_out_lines()
    if left_out:
        lines.append("")
        lines.extend(left_out)
    return "\n".join(lines)


def _rows_about_you(settings: Settings) -> list[Row]:
    """The ``[you]`` table: your name."""

    if settings.your_name is not None:
        return [("name", settings.your_name, settings.origins["you.name"])]
    return [("name", "not set (--by says who you are)", BUILT_IN)]


def _rows_about_models(settings: Settings) -> list[Row]:
    """Every model that can be used, in order of name.

    ``describe_model`` leaves out a password written into a model's address.
    """

    return [
        (name, describe_model(settings.models[name]), settings.origins[f"models.{name}"])
        for name in sorted(settings.models)
    ]


def _rows_about_alignments(settings: Settings) -> list[Row]:
    """The ``[alignments]`` table: the lines that are set. None is set by itself."""

    return [
        (field, value, settings.origins[f"alignments.{field}"])
        for field in ("license", "base")
        if (value := getattr(settings.alignments, field)) is not None
    ]


def _rows_about_agents(settings: Settings) -> list[Row]:
    """The ``[agents]`` table: the model agents use, and the limits of a run."""

    agents = settings.agents

    # Which model agents use. If no file names one, say what happens then.
    if agents.model is not None:
        model = agents.model
    elif len(settings.chosen_from()) == 1:
        # (The models built in for the two programs are not chosen by themselves.)
        only = settings.chosen_from()[0]
        model = f"not set ({only} is used)"
    else:
        model = "not set (choose with --model)"

    return [
        ("model", model, settings.origins["agents.model"]),
        ("max_steps", str(agents.max_steps), settings.origins["agents.max_steps"]),
        # `:g` writes 600.0 as "600".
        ("max_seconds", f"{agents.max_seconds:g}", settings.origins["agents.max_seconds"]),
        (
            "outline_classes",
            str(agents.outline_classes),
            settings.origins["agents.outline_classes"],
        ),
        # Written as in the file: true or false.
        (
            "auto_memory",
            "true" if agents.auto_memory else "false",
            settings.origins["agents.auto_memory"],
        ),
        # Which model makes judgments, and how many one call may make.
        (
            "judge_model",
            agents.judge_model or "not set (the model of the run is used)",
            settings.origins["agents.judge_model"],
        ),
        (
            "judge_effort",
            agents.judge_effort or "not set (the level of the judge's model is used)",
            settings.origins["agents.judge_effort"],
        ),
        ("max_judgments", str(agents.max_judgments), settings.origins["agents.max_judgments"]),
        ("max_questions", str(agents.max_questions), settings.origins["agents.max_questions"]),
    ]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def ontology_graph(name: str) -> str:
    """Return the name of the graph that holds the ontology called ``name``.

    Inside the SPARQL server every ontology is stored in its own "named graph",
    so that ontologies never mix. A named graph is identified by an IRI; ours
    look like ``urn:semantic-agent:ontology:people``.
    """

    return f"urn:semantic-agent:ontology:{name}"


def space_dir(root: Path) -> Path:
    """Return the project workspace of the project folder ``root``. It may not exist yet."""

    return root / SPACE_DIR_NAME


def manifest_path(root: Path) -> Path:
    """Return the path of the manifest of the project folder ``root``. It may not exist yet."""

    return space_dir(root) / MANIFEST_NAME


def find_project(start: Path) -> Path | None:
    """Return the project folder that the folder ``start`` belongs to, or None.

    That is ``start`` itself if it is a project folder, else the nearest
    folder above it that is one. So a command works from anywhere inside a
    project, the way ``git`` finds its repository.
    """

    # `resolve()` gives the full path; `parents` are the folders above it,
    # nearest first, up to the top of the file system.
    start = start.resolve()
    for folder in (start, *start.parents):
        if manifest_path(folder).is_file():
            log.log(DETAIL, "looked for a project from %s upwards: it is %s", start, folder)
            return folder
    log.log(DETAIL, "looked for a project from %s upwards: there is none", start)
    return None


def manifest_in_short(config: WorkspaceConfig) -> str:
    """Say in one line what a manifest declares. Written into the debug log.

    Example: ``ontologies: crm; endpoints: workspace (port 7878); models: local``.
    """

    ontologies = ", ".join(sorted(config.ontologies)) or "none"
    endpoints = [
        f"{name} (port {config.endpoints[name].port})" for name in sorted(config.endpoints)
    ]
    return (
        f"ontologies: {ontologies}; endpoints: {', '.join(endpoints) or 'none'}; "
        f"{tables_in_short(config)}"
    )


def write_manifest(root: Path, text: str) -> Path:
    """Write ``text`` as the manifest of the project folder ``root`` and return its path.

    The project folder and the workspace inside it are created if they do
    not exist yet. An existing manifest is replaced.
    """

    manifest = manifest_path(root)
    # parents=True also creates missing parent folders;
    # exist_ok=True means "no error if the folder is already there".
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(text, encoding="utf-8")
    log.debug("wrote the manifest %s", manifest)
    return manifest


def create_manifest(root: Path, *, force: bool = False) -> Path:
    """Make the folder ``root`` a project: write a starter manifest and return its path.

    The workspace gets a ``.gitignore`` too, which leaves the cache out of
    version control.

    Raises:
        ManifestError: if a manifest is already there and ``force`` is false.
            We refuse so that nobody loses their manifest by accident.
    """

    manifest = manifest_path(root)
    if manifest.exists() and not force:
        msg = f"{manifest} already exists; pass --force to replace it"
        raise ManifestError(msg)

    write_manifest(root, DEFAULT_MANIFEST)
    (space_dir(root) / ".gitignore").write_text(SPACE_GITIGNORE, encoding="utf-8")
    return manifest


def check_manifest(data: dict[str, Any], manifest: Path) -> WorkspaceConfig:
    """Check what the manifest ``manifest`` holds, with the models file beside it.

    ``data`` is the manifest as nested dictionaries: as it is in the file,
    or as a change would leave it. Whoever changes a manifest checks the
    result with this function before writing it.

    Raises:
        ValidationError: if anything but a model's table is wrong (see
            ``SettingsTables.read``).
        ManifestError: if the models file cannot be read.
    """

    models = read_models_file(models_file_beside(manifest), ManifestError)
    return WorkspaceConfig.read(data, manifest, models)


def create_models_file(root: Path, *, replace: bool = False) -> bool:
    """Write the starter models file of the project folder ``root``.

    Returns whether it was written. A file that is there already is left
    as it is, unless ``replace`` is true: then the starter takes its place,
    whole (see ``write_models_starter`` in ``models_file.py``).

    Raises:
        ManifestError: if the file cannot be written.
        LockError: if another program is changing the project for too long.
    """

    return write_models_starter(
        models_file_beside(manifest_path(root)), ManifestError, replace=replace
    )


def save_settings(
    workspace: Workspace, *, model_name: str, model: ModelConfig, max_steps: int, auto_memory: bool
) -> None:
    """Write agent settings into the project's files, as this workspace's defaults.

    Which model agents use, and the limits, go into the manifest (see
    ``put_agent_settings`` in ``settings.py``). The model's own table goes
    into the project's models file (see ``put_model``), if the project
    needs one of its own. Everything else in both files stays as it is,
    comments and layout included.

    Raises:
        ManifestError: if a file cannot be read or written, or the settings
            would not be valid afterwards. In each case both files are left
            as they were (see ``save_with_settings`` in ``models_file.py``).
        SystemConfigError: if the system settings file has a mistake. The
            project's files are then left as they were too.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        # tomlkit's own types are loose, so the document is treated as `Any`:
        # it behaves like nested dictionaries.
        document: Any
        try:
            # A file that cannot be read, or is not UTF-8, is a ManifestError.
            document = tomlkit.parse(read_text_file(workspace.manifest, ManifestError))
        except (FileNotFoundError, TOMLKitError) as error:
            msg = f"cannot read {workspace.manifest}: {error}"
            raise ManifestError(msg) from error
        models_document = open_models_file(workspace.models_file, ManifestError)

        # Does the project need a table of its own for this model? Not if the
        # system's models file declares the model exactly as it is used now: a
        # copy here would hide later changes made there. The file is read
        # afresh: it may have changed since the workspace was loaded, and a
        # manifest naming a model that the file no longer declares would not
        # load again.
        if workspace.uses_system:
            system_models = load_system_config().models
        else:
            system_models = {}
        known_to_system = system_models.get(model_name) == model

        put_model(
            models_document,
            model_name=model_name,
            model=model,
            declare_model=not known_to_system,
        )
        put_agent_settings(
            document, model_name=model_name, max_steps=max_steps, auto_memory=auto_memory
        )

        # Check the result before writing it: a manifest we cannot load again
        # would lock the user out of their workspace. (A model's table that
        # is wrong does not: it is left out when the files are read.)
        models_now = models_document.unwrap().get("models", {})
        try:
            WorkspaceConfig.read(document.unwrap(), workspace.manifest, models_now)
        except ValidationError as error:
            problems = describe_problems(error)
            msg = f"these settings would make {workspace.manifest} invalid:\n{problems}"
            raise ManifestError(msg) from error

        # The models file is written only if it declares the model: a
        # project that leaves the model to the system gets no file for it.
        # The two files are written as one step: both, or neither.
        try:
            save_with_settings(
                workspace.models_file,
                models_document if model_name in models_now else None,
                workspace.manifest,
                tomlkit.dumps(document),
                ManifestError,
            )
        except OSError as error:
            msg = f"cannot write {workspace.manifest}: {error.strerror or error}"
            raise ManifestError(msg) from error
        log.debug(
            "wrote the agent settings into the manifest %s: model %s, max_steps %d",
            workspace.manifest,
            model_name,
            max_steps,
        )
