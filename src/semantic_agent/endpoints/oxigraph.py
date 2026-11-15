"""Managed endpoint backed by an Oxigraph server process."""

from __future__ import annotations

import json
import re
import shutil
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from semantic_agent.endpoints.driver import EndpointError, EndpointStatus
from semantic_agent.endpoints.process import ManagedProcess
from semantic_agent.workspace import MANAGED_HOST

if TYPE_CHECKING:
    from semantic_agent.workspace import ManagedEndpointConfig

_BINARY_NAME = "oxigraph"
_READY_QUERY = "/query?query=ASK%20%7B%7D"
_POLL_INTERVAL_S = 0.1
_REQUEST_TIMEOUT_S = 300.0

_MEDIA_TYPES = {
    ".jsonld": "application/ld+json",
    ".nt": "application/n-triples",
    ".owl": "application/rdf+xml",
    ".rdf": "application/rdf+xml",
    ".ttl": "text/turtle",
    ".xml": "application/rdf+xml",
}
"""RDF serialisation assumed for each file extension."""

_IRI_FORBIDDEN = re.compile(r'[\s<>"{}|\\^`]')
"""Characters that may not appear in an IRI, and would break out of ``<...>`` in SPARQL."""


@dataclass(frozen=True, slots=True)
class OxigraphDriver:
    """Runs ``oxigraph serve`` as a detached process with an on-disk store.

    Attributes:
        name: Endpoint name from the workspace manifest.
        config: The endpoint's manifest entry.
        state_dir: Directory owned by this endpoint; holds its store, pid file and log.
    """

    engine: ClassVar[str] = "oxigraph"

    name: str
    config: ManagedEndpointConfig
    state_dir: Path

    @property
    def store_dir(self) -> Path:
        """Directory in which Oxigraph persists its data."""

        return self.state_dir / "store"

    @property
    def log_file(self) -> Path:
        """File receiving the server's output."""

        return self.state_dir / "server.log"

    @property
    def sparql_url(self) -> str:
        """URL of the SPARQL query service."""

        return f"{self.config.url}/query"

    def start(self, *, timeout_s: float = 15.0) -> EndpointStatus:
        """Start the server and return once it answers queries.

        Raises:
            EndpointError: if Oxigraph is not installed, the port is taken, or
                the server does not become ready within ``timeout_s``.
        """

        process = self._process()
        if process.pid() is not None:
            return self.status()

        binary = _find_binary()
        if binary is None:
            msg = (
                "the 'oxigraph' program was not found; "
                "install it with 'uv sync' (or 'pip install oxigraph')"
            )
            raise EndpointError(msg)
        if _port_is_taken(self.config.port):
            msg = (
                f"port {self.config.port} is already in use by another program; "
                f"change 'port' for endpoint '{self.name}' in the workspace manifest"
            )
            raise EndpointError(msg)

        self.store_dir.mkdir(parents=True, exist_ok=True)
        process.spawn(
            [
                binary,
                "serve",
                "--location",
                self.store_dir.resolve(),
                "--bind",
                f"{MANAGED_HOST}:{self.config.port}",
            ]
        )
        if not self._wait_until_ready(process, timeout_s):
            still_running = process.pid() is not None
            process.terminate()
            reason = f"did not answer within {timeout_s:g}s" if still_running else "exited"
            msg = f"endpoint '{self.name}' {reason} during start-up; see {self.log_file}"
            if tail := process.log_tail():
                msg = f"{msg}\n{tail}"
            raise EndpointError(msg)
        return self.status()

    def stop(self) -> EndpointStatus:
        """Stop the server; its store stays on disk for the next start."""

        self._process().terminate()
        return self.status()

    def status(self) -> EndpointStatus:
        """Report whether the server is running, without changing it."""

        pid = self._process().pid()
        return EndpointStatus(
            name=self.name,
            engine=self.engine,
            running=pid is not None,
            sparql_url=self.sparql_url,
            pid=pid,
        )

    def load(self, graph_iri: str, source: Path) -> int:
        """Replace the contents of ``graph_iri`` with the triples in ``source``.

        Loading the same file again leaves the graph unchanged, and other
        graphs are never touched.

        Returns:
            The number of triples in the graph after loading.

        Raises:
            EndpointError: if the endpoint is not running, the file type is
                not supported, or the server cannot read or parse the file.
        """

        if _IRI_FORBIDDEN.search(graph_iri):
            msg = f"not a valid graph IRI: {graph_iri!r}"
            raise ValueError(msg)
        media_type = _MEDIA_TYPES.get(source.suffix.lower())
        if media_type is None:
            supported = ", ".join(sorted(_MEDIA_TYPES))
            msg = f"cannot load {source}: unsupported file type (supported: {supported})"
            raise EndpointError(msg)
        if self._process().pid() is None:
            msg = (
                f"endpoint '{self.name}' is not running; start it with 'semantic-agent endpoint up'"
            )
            raise EndpointError(msg)

        try:
            with source.open("rb") as body:
                self._send(
                    urllib.request.Request(
                        f"{self.config.url}/store?graph={urllib.parse.quote(graph_iri, safe='')}",
                        data=body,
                        method="PUT",
                        headers={
                            "Content-Type": media_type,
                            "Content-Length": str(source.stat().st_size),
                        },
                    ),
                    action=f"could not load {source}",
                )
        except OSError as exc:
            msg = f"cannot read {source}: {exc.strerror or exc}"
            raise EndpointError(msg) from exc
        return self._count_triples(graph_iri)

    def _count_triples(self, graph_iri: str) -> int:
        query = f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{graph_iri}> {{ ?s ?p ?o }} }}"
        body = self._send(
            urllib.request.Request(
                self.sparql_url,
                data=query.encode(),
                method="POST",
                headers={
                    "Content-Type": "application/sparql-query",
                    "Accept": "application/sparql-results+json",
                },
            ),
            action=f"could not count the triples in <{graph_iri}>",
        )
        return int(json.loads(body)["results"]["bindings"][0]["n"]["value"])

    def _send(self, request: urllib.request.Request, *, action: str) -> bytes:
        """Send ``request`` and return the response body.

        Raises:
            EndpointError: prefixed with ``action``, carrying the server's own
                explanation when it rejects the request.
        """

        try:
            with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT_S) as response:
                return bytes(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace").strip() or exc.reason
            msg = f"endpoint '{self.name}' {action}: {detail}"
            raise EndpointError(msg) from exc
        except urllib.error.URLError as exc:
            msg = f"endpoint '{self.name}' {action}: {exc.reason}"
            raise EndpointError(msg) from exc

    def _process(self) -> ManagedProcess:
        return ManagedProcess(
            pid_file=self.state_dir / "server.pid",
            log_file=self.log_file,
            marker=str(self.store_dir.resolve()),
        )

    def _wait_until_ready(self, process: ManagedProcess, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if process.pid() is None:
                return False
            if _answers(self.config.url + _READY_QUERY):
                return True
            time.sleep(_POLL_INTERVAL_S)
        return False


def _find_binary() -> Path | None:
    """Locate the Oxigraph program: beside the running interpreter first, then on ``PATH``.

    The ``oxigraph`` package installs the program into the environment's
    script directory, which is not on ``PATH`` when the environment is used
    without being activated.
    """

    beside_interpreter = Path(sys.executable).parent / _BINARY_NAME
    if beside_interpreter.is_file():
        return beside_interpreter
    found = shutil.which(_BINARY_NAME)
    return Path(found) if found else None


def _port_is_taken(port: int) -> bool:
    try:
        with socket.create_connection((MANAGED_HOST, port), timeout=0.5):
            return True
    except OSError:
        return False


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.0) as response:
            return bool(response.status == 200)
    except (urllib.error.URLError, OSError):
        return False
