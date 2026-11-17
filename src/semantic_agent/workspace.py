"""The workspace: a folder with a ``semantic-agent.toml`` file in it.

A workspace is simply a directory. The file ``semantic-agent.toml`` inside it
(the "manifest") says:

* which ontology files belong to the workspace, and
* which SPARQL endpoints Semantic Agent should run for it.

This module does four things:

1. describes what a valid manifest looks like (the ``...Config`` classes),
2. reads and checks a manifest (``Workspace.load``),
3. says where the files of each ontology are, and loads an ontology from
   them (``Workspace.load_graph``, ``Workspace.load_snapshot``),
4. writes a starter manifest for a new workspace (``create_manifest``).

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
from typing import Annotated, Literal, Self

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


class WorkspaceConfig(_StrictModel):
    """The whole manifest: all ontologies and all endpoints, by name."""

    # `default_factory=dict` means: if the section is missing, use an empty dict.
    ontologies: dict[Name, OntologyConfig] = Field(default_factory=dict)
    endpoints: dict[Name, ManagedEndpointConfig] = Field(default_factory=dict)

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
            msg = f"no {MANIFEST_NAME} in {root}; run 'semantic-agent init' to create one"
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
