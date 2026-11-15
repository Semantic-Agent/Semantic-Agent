"""Workspace manifest: what a workspace declares and where it lives.

A workspace is a directory holding a ``semantic-agent.toml`` manifest. The
manifest names the ontologies to load and the endpoints to run. Everything
else in the directory is either user data or disposable derived state.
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

MANIFEST_NAME = "semantic-agent.toml"
STATE_DIR_NAME = ".semantic-agent"
MANAGED_HOST = "127.0.0.1"
DEFAULT_MANAGED_PORT = 7878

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

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=64)]
"""Identifier for an ontology or endpoint; safe to embed in IRIs and file names."""


class ManifestError(Exception):
    """The workspace manifest is missing, unreadable or invalid."""


class _StrictModel(BaseModel):
    """Immutable manifest section that rejects unknown keys, so typos surface."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class OntologyConfig(_StrictModel):
    """One ontology source file declared in the workspace."""

    source: Path


class ManagedEndpointConfig(_StrictModel):
    """A local SPARQL server that Semantic Agent starts, loads and stops itself.

    The server always binds to the loopback interface; only the port is
    configurable.
    """

    kind: Literal["managed"]
    engine: Literal["oxigraph"] = "oxigraph"
    port: int = Field(default=DEFAULT_MANAGED_PORT, ge=1024, le=65535)

    @property
    def url(self) -> str:
        """Base URL the server listens on."""

        return f"http://{MANAGED_HOST}:{self.port}"


class WorkspaceConfig(_StrictModel):
    """Validated contents of ``semantic-agent.toml``."""

    ontologies: dict[Name, OntologyConfig] = Field(default_factory=dict)
    endpoints: dict[Name, ManagedEndpointConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _endpoint_ports_are_distinct(self) -> Self:
        owner_by_port: dict[int, str] = {}
        for name, endpoint in self.endpoints.items():
            owner = owner_by_port.setdefault(endpoint.port, name)
            if owner != name:
                msg = f"endpoints '{owner}' and '{name}' both use port {endpoint.port}"
                raise ValueError(msg)
        return self


@dataclass(frozen=True, slots=True)
class Workspace:
    """A workspace directory together with its validated manifest."""

    root: Path
    config: WorkspaceConfig

    @property
    def manifest(self) -> Path:
        """Path of the manifest file."""

        return self.root / MANIFEST_NAME

    @property
    def state_dir(self) -> Path:
        """Directory for disposable derived state: endpoint stores, logs, caches."""

        return self.root / STATE_DIR_NAME

    @classmethod
    def load(cls, root: Path) -> Self:
        """Read and validate the manifest in ``root``.

        Raises:
            ManifestError: if the manifest is missing, is not valid TOML, or
                does not match the expected structure.
        """

        manifest = root / MANIFEST_NAME
        try:
            with manifest.open("rb") as stream:
                data = tomllib.load(stream)
        except FileNotFoundError:
            msg = f"no {MANIFEST_NAME} in {root}; run 'semantic-agent init' to create one"
            raise ManifestError(msg) from None
        except tomllib.TOMLDecodeError as exc:
            msg = f"{manifest} is not valid TOML: {exc}"
            raise ManifestError(msg) from exc

        try:
            config = WorkspaceConfig.model_validate(data)
        except ValidationError as exc:
            msg = f"{manifest} is not valid:\n{_describe_problems(exc)}"
            raise ManifestError(msg) from exc
        return cls(root=root, config=config)

    def ontology_source(self, name: str) -> Path:
        """Return the file path of a declared ontology, resolved against the root."""

        return self.root / self.config.ontologies[name].source


def ontology_graph(name: str) -> str:
    """Return the IRI of the named graph that holds the ontology called ``name``."""

    return f"urn:semantic-agent:ontology:{name}"


def create_manifest(root: Path, *, force: bool = False) -> Path:
    """Write a starter manifest into ``root``, creating the directory if needed.

    Raises:
        ManifestError: if a manifest already exists and ``force`` is false.
    """

    manifest = root / MANIFEST_NAME
    if manifest.exists() and not force:
        msg = f"{manifest} already exists; pass --force to replace it"
        raise ManifestError(msg)
    root.mkdir(parents=True, exist_ok=True)
    manifest.write_text(DEFAULT_MANIFEST, encoding="utf-8")
    return manifest


def _describe_problems(error: ValidationError) -> str:
    """Render validation problems as one indented ``location: message`` line each."""

    lines = []
    for problem in error.errors():
        location = ".".join(str(part) for part in problem["loc"]) or "(top level)"
        lines.append(f"  {location}: {problem['msg']}")
    return "\n".join(lines)
