"""What every endpoint engine must be able to do.

An "endpoint" is a SPARQL server that Semantic Agent runs for a workspace.
Today the only engine is Oxigraph (see ``oxigraph.py``), but others, such as
Fuseki or GraphDB, should be easy to add.

To make that possible, the rest of the program never talks to Oxigraph
directly. It only uses the seven actions listed in ``EndpointDriver`` below:
start, stop and status for the server; load, load_dataset and drop_graph for
what it holds; and query. A "driver" is the piece of code that carries out
those actions for one particular engine. To support a new engine, write a
new driver with the same seven methods; nothing else has to change.

What ``status`` gives is described in one line by ``status_line``, which
every command and tool that shows an endpoint's status uses.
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


def status_line(status: EndpointStatus) -> str:
    """Return the line that describes one endpoint, as the endpoint commands print it.

    Examples::

        workspace: running at http://127.0.0.1:7878/query (pid 4242)
        workspace: stopped

    ``endpoint up``, ``endpoint down`` and the tool ``endpoint_status`` all
    describe an endpoint with this line, so they cannot come to differ.
    """

    if status.running:
        return f"{status.name}: running at {status.sparql_url} (pid {status.pid})"
    return f"{status.name}: stopped"


# A `Protocol` is a checklist of methods. It contains no working code (the
# `...` bodies are intentionally empty). Any class that has these methods,
# with these parameters, counts as an EndpointDriver; it does not need to
# inherit from this class. The type checker uses the checklist to make sure
# every driver is complete.
class EndpointDriver(Protocol):
    """The actions every engine must support."""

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
        """Say whether the server is running. The server and its data are not touched.

        A driver may put its own notes right while it looks: Oxigraph's
        removes a pid file left behind by a server that is gone.
        """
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

    def load_dataset(self, source: Path) -> None:
        """Add the contents of the N-Quads file ``source`` to the endpoint.

        An N-Quads file says for every statement which graph it belongs to,
        so one file can fill many graphs. The statements are *added*: nothing
        is replaced. Loading the same file twice is harmless for statements
        between named things, but statements on nameless nodes would then be
        there twice, so callers should only send graphs that are new.

        Raises:
            EndpointError: if the server is not running or the file cannot be loaded.
        """
        ...

    def drop_graph(self, graph_iri: str) -> None:
        """Remove the graph ``graph_iri`` and everything in it.

        Raises:
            EndpointError: if the server is not running, or refuses (for
                example because there is no such graph).
        """
        ...

    def query(self, query: str, accept: str) -> bytes:
        """Send one SPARQL query and return the server's answer as it came.

        ``accept`` is the format wanted for the answer, as a media type:
        "application/sparql-results+json" for SELECT and ASK, "text/turtle"
        for CONSTRUCT and DESCRIBE. The query address of a server only reads;
        it does not carry out updates.

        Raises:
            EndpointError: if the server is not running or refuses the query.
        """
        ...
