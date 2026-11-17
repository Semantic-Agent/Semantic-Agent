"""The workspace: a folder with a ``semantic-agent.toml`` file in it.

A workspace is simply a directory. The file ``semantic-agent.toml`` inside it
(the "manifest") says:

* which ontology files belong to the workspace,
* which SPARQL endpoints Semantic Agent should run for it, and
* which language models agents may use, and how long a run may take.

This module does four things:

1. describes what a valid manifest looks like (the ``...Config`` classes),
2. reads and checks a manifest (``Workspace.load``),
3. says where the files of each ontology are, and loads an ontology from
   them (``Workspace.load_graph``, ``Workspace.load_snapshot``),
4. writes a starter manifest for a new workspace (``create_manifest``), and
   writes changed agent settings back into a manifest (``save_settings``).

Example manifest::

    [ontologies.people]
    source = "ontologies/people.ttl"

    [endpoints.workspace]
    kind = "managed"
    engine = "oxigraph"
    port = 7878
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)
from rdflib import Graph

from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology import Snapshot, load_graph, load_snapshot
from semantic_agent.ontology.formats import write_safely

# ---------------------------------------------------------------------------
# Fixed names and defaults
# ---------------------------------------------------------------------------

# The manifest file that marks a directory as a workspace.
MANIFEST_NAME = "semantic-agent.toml"

# A hidden folder inside the workspace for things Semantic Agent creates and
# can always re-create: the endpoint's database, log files, caches.
# It is safe to delete.
STATE_DIR_NAME = ".semantic-agent"

# Managed servers only listen on this address. 127.0.0.1 means "this computer
# only", so the server cannot be reached from the network.
MANAGED_HOST = "127.0.0.1"

# The port Oxigraph uses when you do not choose one.
DEFAULT_MANAGED_PORT = 7878

# The model agents use when the manifest declares none.
DEFAULT_MODEL_NAME = "claude"
DEFAULT_MODEL_ID = "claude-opus-5-5"

# The text that `semantic-agent init` writes into a new workspace.
DEFAULT_MANIFEST = f"""\
# Semantic Agent workspace manifest.

# Declare each ontology to load in its own table. Paths are relative to this file.
#
# [ontologies.example]
# source = "ontologies/example.ttl"

# A SPARQL server that Semantic Agent starts, loads and stops itself.
[endpoints.workspace]
kind = "managed"
engine = "oxigraph"
port = {DEFAULT_MANAGED_PORT}

# The language models agents may use. Keys are never written here: they are
# read from the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY). Without any
# [models] table, agents use Claude ({DEFAULT_MODEL_ID}) through Anthropic.
#
# [models.claude]
# provider = "anthropic"
# model = "{DEFAULT_MODEL_ID}"
# effort = "medium"
#
# [models.local]
# provider = "openai"                     # vLLM and Ollama speak this protocol too
# base_url = "http://localhost:8000/v1"   # where the server listens
# model = "the-name-the-server-uses"
#
# [agents]
# model = "claude"      # which of the models above agents use unless told otherwise
# max_steps = 24
# max_seconds = 600
# outline_classes = 150 # how much of each class hierarchy agents are shown up front
"""

# ---------------------------------------------------------------------------
# What a valid manifest looks like
# ---------------------------------------------------------------------------
#
# These classes use the pydantic library. A pydantic class lists the fields a
# piece of data may have and their types. When we hand it the data read from
# the TOML file, pydantic checks every field and raises a ValidationError
# that says exactly what is wrong.

# The type of an ontology name or endpoint name, for example "people".
#
# `Annotated[str, ...]` means "a string, with extra rules". The rule here is a
# pattern: the name must start with a lowercase letter or digit, and may then
# contain lowercase letters, digits, "-" and "_". We are strict because names
# end up inside graph IRIs and folder names, where spaces or slashes would
# cause trouble.
Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=64)]


class ManifestError(SemanticAgentError):
    """The manifest is missing, cannot be read, or contains a mistake."""


class _StrictModel(BaseModel):
    """Base class for every manifest section.

    Two settings apply to all sections:

    * ``extra="forbid"``: a key we do not know is an error. Without this a
      typing mistake such as ``prot = 7878`` would be silently ignored.
    * ``frozen=True``: once loaded, the configuration cannot be changed by
      accident from somewhere else in the program.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class OntologyConfig(_StrictModel):
    """One ``[ontologies.<name>]`` table: where the ontology file is."""

    # Path of the file. If it is relative, it is relative to the workspace folder.
    source: Path


class ManagedEndpointConfig(_StrictModel):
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


class ModelConfig(_StrictModel):
    """One ``[models.<name>]`` table: a language model agents may use.

    Keys are never written in the manifest, because it is shared and kept
    under version control. They are read from the environment.
    """

    # Which protocol the model is reached with:
    #   "anthropic"  Claude, through Anthropic's API
    #   "openai"     the OpenAI protocol, which OpenAI and many servers that
    #                run models locally (vLLM, Ollama) speak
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
    max_tokens: int | None = Field(default=None, ge=256, le=128000)

    # Anthropic only: if Claude's safety filter declines a request, let the
    # API answer it with another Claude model instead of stopping. Every
    # step of a run records which model answered.
    fallback: bool = True

    @model_validator(mode="after")
    def _effort_is_for_anthropic(self) -> Self:
        if self.effort is not None and self.provider != "anthropic":
            msg = 'effort can only be set for provider = "anthropic"'
            raise ValueError(msg)
        return self


class AgentsConfig(_StrictModel):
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


# The model agents use when the manifest declares none: Claude, through Anthropic.
DEFAULT_MODEL = ModelConfig(provider="anthropic", model=DEFAULT_MODEL_ID, effort="medium")


class WorkspaceConfig(_StrictModel):
    """The whole manifest: ontologies, endpoints and models by name, and agent settings."""

    # `default_factory=dict` means: if the section is missing, use an empty dict.
    ontologies: dict[Name, OntologyConfig] = Field(default_factory=dict)
    endpoints: dict[Name, ManagedEndpointConfig] = Field(default_factory=dict)
    models: dict[Name, ModelConfig] = Field(default_factory=dict)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)

    @model_validator(mode="after")
    def _agents_use_a_declared_model(self) -> Self:
        chosen = self.agents.model
        if chosen is not None and chosen not in self.models:
            declared = ", ".join(sorted(self.models)) or "none"
            msg = (
                f"agents.model is '{chosen}', but no [models.{chosen}] is declared "
                f"(declared: {declared})"
            )
            raise ValueError(msg)
        return self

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
    """A workspace folder together with its checked manifest."""

    root: Path  # the workspace folder
    config: WorkspaceConfig  # the contents of its manifest

    @property
    def manifest(self) -> Path:
        """Path of the manifest file."""

        return self.root / MANIFEST_NAME

    @property
    def state_dir(self) -> Path:
        """Folder for things we create and can re-create (see STATE_DIR_NAME)."""

        return self.root / STATE_DIR_NAME

    @property
    def blocks_dir(self) -> Path:
        """Folder in which blocks are kept (see ``blocks/store.py``).

        Unlike ``state_dir``, this folder holds permanent records and belongs
        under version control together with the workspace.
        """

        return self.root / "blocks"

    @property
    def proposals_dir(self) -> Path:
        """Folder in which proposals are kept (see ``proposals/store.py``).

        Like ``blocks_dir`` it holds permanent records.
        """

        return self.root / "proposals"

    @property
    def runs_dir(self) -> Path:
        """Folder in which the records of agent runs are kept (see ``agents/record.py``).

        A run cannot be made again, so its record is permanent, like blocks.
        """

        return self.root / "runs"

    @property
    def change_log(self) -> Path:
        """The file that records every accepted and rejected proposal.

        One line is added per decision; nothing in it is ever changed.
        """

        return self.root / "history" / "changes.jsonl"

    @classmethod
    def load(cls, root: Path) -> Self:
        """Read and check the manifest in the folder ``root``.

        Raises:
            ManifestError: if the manifest is missing, is not valid TOML, or
                breaks one of the rules described by the config classes.
        """

        manifest = root / MANIFEST_NAME

        # Step 1: read the TOML file into plain Python dictionaries.
        try:
            with manifest.open("rb") as stream:
                data = tomllib.load(stream)
        except FileNotFoundError:
            # `from None` hides the original low-level error; our message
            # already says everything the user needs.
            # `resolve()` gives the full path, which says more than ".".
            msg = (
                f"no {MANIFEST_NAME} in {root.resolve()}, so it is not a workspace. "
                "Name your workspace with --workspace FOLDER (or -w), "
                "or run 'semantic-agent init' to make this folder one"
            )
            raise ManifestError(msg) from None
        except tomllib.TOMLDecodeError as error:
            msg = f"{manifest} is not valid TOML: {error}"
            raise ManifestError(msg) from error

        # Step 2: let pydantic check the dictionaries against WorkspaceConfig.
        try:
            config = WorkspaceConfig.model_validate(data)
        except ValidationError as error:
            msg = f"{manifest} is not valid:\n{_describe_problems(error)}"
            raise ManifestError(msg) from error

        return cls(root=root, config=config)

    def ontology_source(self, name: str) -> Path:
        """Return the file path of the ontology called ``name``.

        A relative path in the manifest is taken relative to the workspace
        folder. (If ``source`` is an absolute path, ``/`` keeps it as it is.)
        """

        return self.root / self.config.ontologies[name].source

    def ontology_overlay(self, name: str) -> Path:
        """Return the path of the overlay file of the ontology called ``name``.

        The overlay holds the accepted changes to an ontology. It sits next to
        the original file and is named after it: ``people.owl`` has the
        overlay ``people.accepted.ttl``. The file exists only once a change
        has been accepted; this method returns its path either way.
        """

        source = self.ontology_source(name)
        # `stem` is the file name without its ending: "people" for "people.owl".
        return source.with_name(f"{source.stem}.accepted.ttl")

    def ontology_removed(self, name: str) -> Path:
        """Return the path of the removed list of the ontology called ``name``.

        The removed list names the statements that have been taken out of an
        ontology. Like the overlay it sits next to the original file:
        ``people.owl`` has the removed list ``people.removed.json``. The file
        exists only once something has been removed; this method returns its
        path either way.
        """

        source = self.ontology_source(name)
        return source.with_name(f"{source.stem}.removed.json")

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

    def model(self, name: str | None = None) -> tuple[str, ModelConfig]:
        """Return the model agents should use, with its name.

        ``name`` names one of the manifest's [models] tables. Without it, the
        choice is: the model named in [agents]; else the only model declared;
        else, if none is declared, Claude through Anthropic.

        Raises:
            ManifestError: if there is no model of that name, or several are
                declared and none is chosen.
        """

        models = self.config.models
        if not models:
            # Nothing declared: the built-in default, under its usual name.
            if name is not None and name != DEFAULT_MODEL_NAME:
                msg = f"no model named '{name}' in {self.manifest} (declared: none)"
                raise ManifestError(msg)
            return DEFAULT_MODEL_NAME, DEFAULT_MODEL

        chosen = name or self.config.agents.model
        if chosen is None:
            if len(models) > 1:
                msg = (
                    f"{self.manifest} declares several models; choose one with --model, "
                    "or set model in [agents]: " + ", ".join(sorted(models))
                )
                raise ManifestError(msg)
            chosen = next(iter(models))

        if chosen not in models:
            declared = ", ".join(sorted(models))
            msg = f"no model named '{chosen}' in {self.manifest} (declared: {declared})"
            raise ManifestError(msg)
        return chosen, models[chosen]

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
# Helper functions
# ---------------------------------------------------------------------------


def ontology_graph(name: str) -> str:
    """Return the name of the graph that holds the ontology called ``name``.

    Inside the SPARQL server every ontology is stored in its own "named graph",
    so that ontologies never mix. A named graph is identified by an IRI; ours
    look like ``urn:semantic-agent:ontology:people``.
    """

    return f"urn:semantic-agent:ontology:{name}"


def create_manifest(root: Path, *, force: bool = False) -> Path:
    """Write a starter manifest into the folder ``root`` and return its path.

    The folder is created if it does not exist yet.

    Raises:
        ManifestError: if a manifest is already there and ``force`` is false.
            We refuse so that nobody loses their manifest by accident.
    """

    manifest = root / MANIFEST_NAME
    if manifest.exists() and not force:
        msg = f"{manifest} already exists; pass --force to replace it"
        raise ManifestError(msg)

    # parents=True also creates missing parent folders;
    # exist_ok=True means "no error if the folder is already there".
    root.mkdir(parents=True, exist_ok=True)
    manifest.write_text(DEFAULT_MANIFEST, encoding="utf-8")
    return manifest


def save_settings(
    workspace: Workspace, *, model_name: str, model: ModelConfig, max_steps: int
) -> None:
    """Write agent settings into the manifest, as the defaults for next time.

    Three things are written: which model agents use (``[agents] model``),
    how many steps they may take (``[agents] max_steps``), and, if the model
    has one, its effort. A model the manifest does not declare yet (the
    built-in default) gets a ``[models.<name>]`` table.

    Everything else in the manifest stays as it is, comments and layout
    included. That is what the ``tomlkit`` library is for: it changes single
    values of a TOML file and leaves the rest untouched.

    Raises:
        ManifestError: if the manifest cannot be read, or would not be valid
            afterwards. In both cases it is left as it was.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    # tomlkit's own types are loose, so the document is treated as `Any`:
    # it behaves like nested dictionaries.
    document: Any
    try:
        document = tomlkit.parse(workspace.manifest.read_text(encoding="utf-8"))
    except (OSError, TOMLKitError) as error:
        msg = f"cannot read {workspace.manifest}: {error}"
        raise ManifestError(msg) from error

    # The model's own table.
    if "models" not in document:
        document["models"] = tomlkit.table(is_super_table=True)
    if model_name not in document["models"]:
        entry = tomlkit.table()
        entry["provider"] = model.provider
        entry["model"] = model.model
        if model.base_url is not None:
            entry["base_url"] = model.base_url
        document["models"][model_name] = entry
    if model.effort is not None:
        document["models"][model_name]["effort"] = model.effort

    # What agents use unless told otherwise.
    if "agents" not in document:
        document["agents"] = tomlkit.table()
    document["agents"]["model"] = model_name
    document["agents"]["max_steps"] = max_steps

    # Check the result before writing it: a manifest we cannot load again
    # would lock the user out of their workspace.
    try:
        WorkspaceConfig.model_validate(document.unwrap())
    except ValidationError as error:
        msg = (
            f"these settings would make {workspace.manifest} invalid:\n{_describe_problems(error)}"
        )
        raise ManifestError(msg) from error

    write_safely(workspace.manifest, tomlkit.dumps(document).encode("utf-8"))


def _describe_problems(error: ValidationError) -> str:
    """Turn pydantic's error report into short lines a person can read.

    Example output line::

        endpoints.workspace.port: Input should be greater than or equal to 1024
    """

    lines = []
    for problem in error.errors():
        # `loc` is the path to the bad value, e.g. ("endpoints", "workspace", "port").
        # We join the parts with dots. An empty path means the problem concerns
        # the manifest as a whole.
        location = ".".join(str(part) for part in problem["loc"])
        if not location:
            location = "(whole manifest)"
        lines.append(f"  {location}: {problem['msg']}")
    return "\n".join(lines)
