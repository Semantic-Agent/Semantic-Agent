"""What every endpoint engine must be able to do.

An "endpoint" is a SPARQL server that Semantic Agent runs for a workspace.
Today the only engine is Oxigraph (see ``oxigraph.py``), but others, such as
Fuseki or GraphDB, should be easy to add.

To make that possible, the rest of the program never talks to Oxigraph
directly. It only uses the four actions listed in ``EndpointDriver`` below:
start, stop, status and load. A "driver" is the piece of code that carries
out those actions for one particular engine. To support a new engine, write a
new driver with the same four methods; nothing else has to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from semantic_agent.errors import SemanticAgentError

# Only needed by the type checker, not when the program runs.
if TYPE_CHECKING:
    from pathlib import Path


class EndpointError(SemanticAgentError):
    """Something went wrong with an endpoint: starting, stopping or loading.

    The message is written for the user and is shown as it is by the command line.
    """


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class EndpointStatus:
    """A snapshot of one endpoint at the moment it was asked."""

    name: str  # the endpoint's name in the manifest, e.g. "workspace"
    engine: str  # which server software, e.g. "oxigraph"
    running: bool  # True if the server is running right now
    sparql_url: str  # where to send SPARQL queries
    pid: int | None = None  # process id of the server; None when it is not running


# A `Protocol` is a checklist of methods. It contains no working code (the
# `...` bodies are intentionally empty). Any class that has these methods,
# with these parameters, counts as an EndpointDriver; it does not need to
# inherit from this class. The type checker uses the checklist to make sure
# every driver is complete.
class EndpointDriver(Protocol):
    """The four actions every engine must support."""

    def start(self) -> EndpointStatus:
        """Start the server and return once it answers queries.

        Starting a server that is already running is fine: nothing happens.

        Raises:
            EndpointError: if the server cannot be started.
        """
        ...

    def stop(self) -> EndpointStatus:
        """Stop the server.

        Stopping a server that is not running is fine: nothing happens.
        The stored data is kept for the next start.
        """
        ...

    def status(self) -> EndpointStatus:
        """Say whether the server is running. Changes nothing."""
        ...

    def load(self, graph_iri: str, source: Path) -> int:
        """Put the contents of the file ``source`` into the graph ``graph_iri``.

        Whatever was in that graph before is replaced, so loading the same
        file twice does not create duplicates. Other graphs are not touched.

        Returns:
            How many triples the graph contains after loading.

        Raises:
            EndpointError: if the server is not running or the file cannot be loaded.
        """
        ...
