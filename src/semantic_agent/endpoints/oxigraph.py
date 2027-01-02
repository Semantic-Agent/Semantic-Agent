"""The Oxigraph driver: runs an Oxigraph server as the workspace's endpoint.

Oxigraph is a small, fast SPARQL database. It comes as a single program,
``oxigraph``, which is installed together with Semantic Agent (it is listed
as a dependency in pyproject.toml).

This driver starts that program in the background like this::

    oxigraph serve --location <data folder> --bind 127.0.0.1:<port>

and then talks to it over HTTP, the same way a web browser talks to a web
site. The server offers two addresses that we use:

* ``/query``  answers SPARQL queries.
* ``/store``  uploads or replaces a whole graph (the standard
  "SPARQL Graph Store Protocol").

Everything that belongs to one endpoint lives in one folder inside the
workspace's cache, ``.semantic-space/cache/endpoints/<name>/``::

    store/        Oxigraph's database files
    server.pid    the process id of the running server
    server.log    what the server printed

The methods of ``OxigraphDriver`` are the seven actions required by
``EndpointDriver`` in ``driver.py``.

**Every request goes straight to this machine, never through a proxy.** The
server is our own and listens on this machine only. A proxy that is set in
the shell (the variable ``http_proxy``) would otherwise be sent all of it:
the ontology, the memory and every query. See ``_straight``.
"""

from __future__ import annotations

import functools
import http.client
import json
import logging
import os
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
from typing import TYPE_CHECKING

from semantic_agent.debug import DETAIL, level_for
from semantic_agent.endpoints.driver import EndpointError, EndpointStatus
from semantic_agent.endpoints.process import ManagedProcess
from semantic_agent.workspace import MANAGED_HOST

# Only needed by the type checker, not when the program runs.
if TYPE_CHECKING:
    from semantic_agent.workspace import ManagedEndpointConfig

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

ENGINE = "oxigraph"

# File name of the server program.
_PROGRAM_NAME = "oxigraph"

# While waiting for the server to start, check this often (in seconds).
_CHECK_EVERY_S = 0.1

# How long one upload or query may take before we give up (in seconds).
# Loading a large ontology can take a while, so this is generous.
_REQUEST_TIMEOUT_S = 300.0

# Which RDF format we assume for each file ending. The server needs to be
# told the format (the "media type") of a file we upload.
# Note: ".owl" is assumed to be RDF/XML, the most common case.
# (The tool itself uploads only ".nt" and ".ttl" files that it wrote; the
# other endings are for a file handed to `load` by other code.)
_MEDIA_TYPE_FOR_SUFFIX = {
    ".jsonld": "application/ld+json",
    ".nt": "application/n-triples",
    ".owl": "application/rdf+xml",
    ".rdf": "application/rdf+xml",
    ".ttl": "text/turtle",
    ".xml": "application/rdf+xml",
}

# Characters that are not allowed inside an IRI: spaces and < > " { } | \ ^ `
# We check graph IRIs against this before putting them into a SPARQL query,
# because a ">" inside the IRI would end the <...> early and let the rest of
# the text be read as SPARQL commands.
_NOT_ALLOWED_IN_IRI = re.compile(r'[\s<>"{}|\\^`]')

# Where a running server listens is on its command line: `start` gives it
# "--bind 127.0.0.1:<port>" as its last two arguments. The round brackets
# catch the port.
_BIND_ON_COMMAND_LINE = re.compile(rf"--bind {re.escape(MANAGED_HOST)}:(\d+)$")


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class OxigraphDriver:
    """Carries out start, stop, status and load for one Oxigraph endpoint."""

    name: str  # the endpoint's name in the manifest, e.g. "workspace"
    config: ManagedEndpointConfig  # its settings from the manifest (the port)
    state_dir: Path  # the endpoint's own folder (see the top of this file)

    # ----- where things are -------------------------------------------------

    @property
    def store_dir(self) -> Path:
        """Folder in which Oxigraph keeps its database files."""

        return self.state_dir / "store"

    @property
    def log_file(self) -> Path:
        """File that receives everything the server prints."""

        return self.state_dir / "server.log"

    @property
    def sparql_url(self) -> str:
        """Address for SPARQL queries, e.g. ``http://127.0.0.1:7878/query``."""

        return f"{self.config.url}/query"

    def _process(self) -> ManagedProcess:
        """Return the helper that starts, finds and stops the server process.

        The marker is the full path of our data folder. It appears on the
        server's command line (after ``--location``), and on no other
        program's, which is how we recognise our server later. See
        ``process.py`` for the full explanation.
        """

        return ManagedProcess(
            pid_file=self.state_dir / "server.pid",
            log_file=self.log_file,
            marker=str(self.store_dir.resolve()),  # resolve() gives the full, absolute path
        )

    def _command(self, program: Path) -> list[str | Path]:
        """Return the command that runs our server: the program and its arguments."""

        return [
            program,
            "serve",
            "--location",
            self.store_dir.resolve(),
            "--bind",
            f"{MANAGED_HOST}:{self.config.port}",
        ]

    def _server_pid(self) -> int | None:
        """Return the pid of our server if it is running, otherwise ``None``.

        The pid normally comes from the pid file. That file can get lost
        while the server runs (see ``process.py``). So when there is none
        and yet something listens on our port, we look whether that is our
        own server, and take it back if it is beyond doubt.
        """

        process = self._process()
        pid = process.running_pid()
        if pid is None and _port_is_in_use(self.config.port):
            program = _find_program()
            if program is not None:
                pid = process.find_again(self._command(program))
        return pid

    # ----- the four actions -------------------------------------------------

    def start(self, *, timeout_s: float = 15.0) -> EndpointStatus:
        """Start the server and return once it answers queries.

        Raises:
            EndpointError: if Oxigraph is not installed, the port is already
                used by another program, the server is not ready within
                ``timeout_s`` seconds, or it runs already at another port
                than the manifest now names.
        """

        process = self._process()

        # Step 1: if our server is already running, there is nothing to do,
        # unless the manifest now names another port than the one it runs at.
        if self._server_pid() is not None:
            self._require_the_port_of_the_manifest()
            log.debug("the server of the endpoint '%s' is running already", self.name)
            return self.status()

        # Step 2: find the oxigraph program.
        program = _find_program()
        if program is None:
            msg = (
                "the 'oxigraph' program was not found; "
                "install it with 'uv sync' (or 'pip install oxigraph')"
            )
            raise EndpointError(msg)

        # Step 3: make sure nothing else is using our port. If we skipped this
        # check, the server would fail to start with a less helpful message.
        if _port_is_in_use(self.config.port):
            msg = (
                f"port {self.config.port} is already in use by another program; "
                f"change 'port' for endpoint '{self.name}' in the workspace manifest"
            )
            raise EndpointError(msg)

        log.log(DETAIL, "the oxigraph program is %s; port %d is free", program, self.config.port)

        # Step 4: start the server in the background.
        started = time.monotonic()  # for the debug log: how long until it answers
        try:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            process.start(self._command(program))
        except OSError as error:
            # The operating system refused: for example the program file may
            # not be run, or the workspace folder cannot be written to.
            msg = f"endpoint '{self.name}' could not be started: {error.strerror or error}"
            raise EndpointError(msg) from error

        # Step 5: the server needs a moment before it can answer. Wait for it.
        if self._wait_until_ready(process, timeout_s):
            log.debug(
                "the server of the endpoint '%s' answers at %s, %.2f s after it was started",
                self.name,
                self.sparql_url,
                time.monotonic() - started,
            )
            return self.status()

        # Step 6: it did not become ready. Work out why, clean up, and report.
        if process.running_pid() is None:
            reason = "exited"  # the program stopped by itself, e.g. a broken data folder
        else:
            reason = f"did not answer within {timeout_s:g}s"
            process.stop()
        log.debug("the server of the endpoint '%s' %s during start-up", self.name, reason)

        msg = f"endpoint '{self.name}' {reason} during start-up; see {self.log_file}"
        log_lines = process.last_log_lines()
        if log_lines:
            # Add the server's own last words; they usually name the cause.
            msg = f"{msg}\n{log_lines}"
        raise EndpointError(msg)

    def stop(self) -> EndpointStatus:
        """Stop the server. The database files stay on disk for the next start."""

        self._server_pid()  # finds the server again if its pid file was lost
        self._process().stop()
        return self.status()

    def status(self) -> EndpointStatus:
        """Say whether the server is running. The server and its data are not touched.

        Only the pid file may change: one that is out of date is removed,
        and one that was lost while the server runs is written anew.
        """

        pid = self._server_pid()
        sparql_url = self.sparql_url
        if pid is None:
            log.log(DETAIL, "the endpoint '%s' is not running", self.name)
        else:
            # A running server answers at the port it was started with, also
            # if the port in the manifest has been changed since.
            running_port = self._running_port()
            if running_port is not None:
                sparql_url = f"http://{MANAGED_HOST}:{running_port}/query"
            log.log(
                DETAIL,
                "the endpoint '%s' is running at %s (pid %d)",
                self.name,
                sparql_url,
                pid,
            )
        return EndpointStatus(
            name=self.name,
            engine=ENGINE,
            running=pid is not None,
            sparql_url=sparql_url,
            pid=pid,
        )

    def load(self, graph_iri: str, source: Path) -> int:
        """Put the contents of the file ``source`` into the graph ``graph_iri``.

        Whatever was in that graph before is replaced. Other graphs are not
        touched.

        Returns:
            How many triples the graph contains after loading.

        Raises:
            EndpointError: if the endpoint is not running, the file type is
                not supported, or the server cannot read the file.
            ValueError: if ``graph_iri`` is not a valid IRI.
        """

        # Check 1: the graph IRI must be safe to put into a URL and a query.
        if _NOT_ALLOWED_IN_IRI.search(graph_iri):
            msg = f"not a valid graph IRI: {graph_iri!r}"
            raise ValueError(msg)

        # Check 2: we must know the format of the file from its ending.
        media_type = _MEDIA_TYPE_FOR_SUFFIX.get(source.suffix.lower())
        if media_type is None:
            supported = ", ".join(sorted(_MEDIA_TYPE_FOR_SUFFIX))
            msg = f"cannot load {source}: unsupported file type (supported: {supported})"
            raise EndpointError(msg)

        # Check 3: the server must be running.
        self._require_running()

        # Build the upload address. The graph IRI travels inside the address as
        # "?graph=...". Characters such as ":" have a special meaning in an
        # address, so `quote` replaces them with safe codes (":" becomes "%3A").
        upload_url = f"{self.config.url}/store?graph={urllib.parse.quote(graph_iri, safe='')}"

        # Upload the file. The HTTP method "PUT" means "replace what is there
        # with this". (The method "POST" would add to the graph instead.)
        try:
            with source.open("rb") as file:  # "rb" = read the raw bytes
                request = urllib.request.Request(
                    upload_url,
                    data=file,  # the file is sent piece by piece, not read into memory first
                    method="PUT",
                    headers={
                        "Content-Type": media_type,  # the format of what we send
                        "Content-Length": str(source.stat().st_size),  # its size in bytes
                    },
                )
                self._send(request, problem=f"could not load {source}")
        except OSError as error:
            # The file could not be opened or read (missing, no permission, ...).
            msg = f"cannot read {source}: {error.strerror or error}"
            raise EndpointError(msg) from error

        # Finally, ask the server how many triples the graph now holds.
        count = self._count_triples(graph_iri)
        log.log(
            DETAIL,
            "loaded %s (%d bytes, %s) into the graph <%s>, in place of what was there: "
            "it now holds %d triples",
            source,
            source.stat().st_size,
            media_type,
            graph_iri,
            count,
        )
        return count

    def load_dataset(self, source: Path) -> None:
        """Add the contents of the N-Quads file ``source`` to the endpoint.

        Every line of an N-Quads file names the graph its statement belongs
        to, so one upload can fill many graphs. Nothing is replaced.

        Raises:
            EndpointError: if the endpoint is not running or the server
                cannot read the file.
        """

        self._require_running()

        # No "?graph=..." in the address this time: the file itself says
        # which graph each statement goes into. The HTTP method "POST" means
        # "add this to what is there".
        try:
            with source.open("rb") as file:  # "rb" = read the raw bytes
                request = urllib.request.Request(
                    f"{self.config.url}/store",
                    data=file,
                    method="POST",
                    headers={
                        "Content-Type": "application/n-quads",
                        "Content-Length": str(source.stat().st_size),
                    },
                )
                self._send(request, problem=f"could not load {source}")
        except OSError as error:
            msg = f"cannot read {source}: {error.strerror or error}"
            raise EndpointError(msg) from error
        log.log(
            DETAIL,
            "added the statements of %s (%d bytes) to the graphs it names",
            source,
            source.stat().st_size,
        )

    def drop_graph(self, graph_iri: str) -> None:
        """Remove the graph ``graph_iri`` and everything in it.

        Raises:
            EndpointError: if the endpoint is not running, or the server
                refuses (for example because there is no such graph).
            ValueError: if ``graph_iri`` is not a valid IRI.
        """

        if _NOT_ALLOWED_IN_IRI.search(graph_iri):
            msg = f"not a valid graph IRI: {graph_iri!r}"
            raise ValueError(msg)
        self._require_running()

        # The HTTP method "DELETE" on a graph's address removes that graph.
        address = f"{self.config.url}/store?graph={urllib.parse.quote(graph_iri, safe='')}"
        request = urllib.request.Request(address, method="DELETE")
        self._send(request, problem=f"could not remove <{graph_iri}>")
        log.log(DETAIL, "removed the graph <%s> and everything in it", graph_iri)

    def query(self, query: str, accept: str) -> bytes:
        """Send one SPARQL query and return the server's answer as it came.

        The query goes to the server's ``/query`` address, which only reads:
        the server refuses an update sent there.

        Raises:
            EndpointError: if the endpoint is not running or refuses the query.
        """

        self._require_running()

        log.log(DETAIL, "query:\n%s", query)
        request = urllib.request.Request(
            self.sparql_url,
            data=query.encode(),  # text must be turned into bytes before sending
            method="POST",
            headers={
                "Content-Type": "application/sparql-query",  # we are sending a SPARQL query
                "Accept": accept,  # the format we want the answer in
            },
        )
        answer = self._send(request, problem="could not answer the query")
        # errors="replace": an answer is text; bytes that are not show as a placeholder.
        log.log(DETAIL, "the answer:\n%s", answer.decode(errors="replace").rstrip())
        return answer

    # ----- helpers that talk to the server ------------------------------------

    def _require_running(self) -> None:
        """Raise EndpointError unless the server is running, at the port the manifest names."""

        if self._server_pid() is None:
            # A person starts the server with a command. A model that uses
            # tools asks for it with the tool start_endpoint, where it has
            # that tool; otherwise the user does it (see errors.py).
            msg = f"endpoint '{self.name}' is not running; "
            how = "'semantic-agent endpoint up'"
            raise EndpointError(
                msg + f"start it with {how}",
                for_a_model=(
                    msg + f"ask to start it with start_endpoint, or the user starts it with {how}"
                ),
            )
        self._require_the_port_of_the_manifest()

    def _running_port(self) -> int | None:
        """Return the port our running server listens on, or None if that cannot be told.

        The port in the manifest says where the next server will listen. A
        server that runs already listens where it was started, whatever the
        manifest says now, and that port is on its command line.
        """

        found = _BIND_ON_COMMAND_LINE.search(self._process().command_line())
        if found is None:
            return None  # no server of ours is running, or its command line names no port
        return int(found.group(1))

    def _require_the_port_of_the_manifest(self) -> None:
        """Raise EndpointError if the server runs at another port than the manifest names.

        That happens when the port is changed in the manifest while the
        server runs. Every request would go to the new port, where nobody
        listens, so we say what is the matter before sending one.
        """

        running_port = self._running_port()
        if running_port is not None and running_port != self.config.port:
            msg = (
                f"endpoint '{self.name}' is running at port {running_port}, but the manifest "
                f"now says port {self.config.port}; stop it with 'semantic-agent endpoint down' "
                "and start it again with 'semantic-agent endpoint up'"
            )
            raise EndpointError(msg)

    def _count_triples(self, graph_iri: str) -> int:
        """Ask the server how many triples are in the graph ``graph_iri``."""

        # In an f-string, {{ and }} produce a single { and } in the result.
        query = f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{graph_iri}> {{ ?s ?p ?o }} }}"

        answer = self.query(query, "application/sparql-results+json")  # please answer in JSON

        # The JSON answer looks like this:
        #   {"results": {"bindings": [ {"n": {"value": "5", ...}} ]}}
        # One row, with one column "n", holding the count as text.
        first_row = json.loads(answer)["results"]["bindings"][0]
        return int(first_row["n"]["value"])

    def _send(self, request: urllib.request.Request, *, problem: str) -> bytes:
        """Send one HTTP request to the server and return the server's answer.

        ``problem`` is the start of the error message to use if it fails,
        for example ``"could not load people.ttl"``.

        Raises:
            EndpointError: if the server refuses the request, cannot be
                reached, does not answer in time, or the connection is lost.
        """

        # For the debug log: what was asked of the server, and how long it took.
        asked = f"{request.get_method()} {request.full_url}"
        started = time.monotonic()

        try:
            with _straight().open(request, timeout=_REQUEST_TIMEOUT_S) as response:
                answer = bytes(response.read())
                # A request that went well is a detail, unless it was slow.
                seconds = time.monotonic() - started
                log.log(
                    level_for(seconds),
                    "%s: status %d, %d bytes back (%.2f s)",
                    asked,
                    response.status,
                    len(answer),
                    seconds,
                )
                return answer
        except urllib.error.HTTPError as error:
            # The server answered, but with an error (for example: the file
            # is not valid Turtle). Its answer contains the explanation.
            #
            # The error is itself an open reply, like `response` above, and
            # must be closed as well: `with` closes it once it has been read.
            # Left open, Python closes it later by itself and warns about it.
            with error:
                explanation = error.read().decode(errors="replace").strip()
            if not explanation:
                explanation = str(error.reason)
            log.debug(
                "%s: status %d (%.2f s)\nthe server says: %s",
                asked,
                error.code,
                time.monotonic() - started,
                explanation,
            )
            msg = f"endpoint '{self.name}' {problem}: {explanation}"
            raise EndpointError(msg) from error
        except urllib.error.URLError as error:
            # We could not reach the server at all.
            log.debug("%s: the server could not be reached: %s", asked, error.reason)
            msg = f"endpoint '{self.name}' {problem}: {error.reason}"
            raise EndpointError(msg) from error
        except TimeoutError as error:
            # The server took the request, and its answer did not come in time.
            # (urllib turns only the errors of *sending* into a URLError. What
            # goes wrong while waiting for the answer, or while reading it,
            # arrives here and below as it is.)
            log.debug("%s: no answer within %g s", asked, _REQUEST_TIMEOUT_S)
            msg = (
                f"endpoint '{self.name}' {problem}: the server did not answer within "
                f"{_REQUEST_TIMEOUT_S:g} seconds"
            )
            raise EndpointError(msg) from error
        except (OSError, http.client.HTTPException) as error:
            # The connection broke before the whole answer was here: the
            # server was stopped meanwhile, or it closed the connection.
            log.debug("%s: the connection was lost: %r", asked, error)
            msg = (
                f"endpoint '{self.name}' {problem}: the connection to the server was lost "
                f"({error}); 'semantic-agent endpoint status' says whether it still runs"
            )
            raise EndpointError(msg) from error

    def _wait_until_ready(self, process: ManagedProcess, timeout_s: float) -> bool:
        """Wait until the server answers a query. Return False if it never does."""

        # "ASK {}" is the smallest possible SPARQL query. %20, %7B and %7D are
        # the address-safe codes for a space, "{" and "}".
        test_url = f"{self.sparql_url}?query=ASK%20%7B%7D"

        # time.monotonic() is a clock that only goes forward, which makes it
        # the right clock for measuring how long we have waited.
        give_up_at = time.monotonic() + timeout_s

        while time.monotonic() < give_up_at:
            if process.running_pid() is None:
                return False  # the server program has exited; no point in waiting
            if _answers(test_url):
                return True
            time.sleep(_CHECK_EVERY_S)
        return False


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------


def _find_program() -> Path | None:
    """Find the ``oxigraph`` program on this computer, or return None."""

    # First look in the same folder as the Python that is running us.
    # Installing the `oxigraph` package puts the program there. We look here
    # ourselves because this folder is not always on the PATH (the list of
    # folders the system searches for programs).
    next_to_python = Path(sys.executable).parent / _PROGRAM_NAME
    if next_to_python.is_file():
        return next_to_python

    # Otherwise search the PATH, as typing "oxigraph" in a terminal would.
    found = shutil.which(_PROGRAM_NAME)
    if found is None:
        return None
    return Path(found)


def _port_is_in_use(port: int) -> bool:
    """Return True if some program is already listening on ``port``."""

    # Try to connect. If the connection succeeds, somebody is listening.
    try:
        connection = socket.create_connection((MANAGED_HOST, port), timeout=0.5)
    except OSError:
        return False  # connection refused: the port is free
    connection.close()
    return True


# `functools.cache` keeps what the function returns: it runs at the first
# request of a run, and every later request gets the same opener. So the
# line for the debug log is written once in a run as well.
@functools.cache
def _straight() -> urllib.request.OpenerDirector:
    """Return what sends a request straight to our server, never through a proxy.

    ``urllib.request.urlopen``, the usual way to send a request, obeys the
    shell's variable ``http_proxy`` for every address, this machine's own
    too. Where that variable was set, as it is on many a university's or
    company's network, each request for our server went to the proxy: the
    whole ontology, the memory and every query. And a proxy on another
    machine cannot reach this one's 127.0.0.1, so the server seemed not to
    answer (``no_proxy=localhost`` does not help either: our address is
    written 127.0.0.1).

    Our server is on this machine, so there is nothing a proxy is needed
    for. An "opener" with an empty table of proxies sends each request to
    the address it names.

    When the variable is set, the debug log is told that it is left aside.
    The line names the variable and never its value: the address of a proxy
    can hold a password.
    """

    for variable, value in os.environ.items():
        # Python takes the name in capitals, in small letters or mixed.
        if variable.lower() == "http_proxy" and value:
            log.debug(
                "requests to the endpoint go straight to this machine: "
                "the proxy set with %s is not used for them",
                variable,
            )
            break
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _answers(url: str) -> bool:
    """Return True if ``url`` can be fetched successfully right now."""

    try:
        with _straight().open(url, timeout=1.0) as response:
            # 200 is the HTTP code for "OK".
            return bool(response.status == 200)
    except OSError:
        # Not reachable yet. (All of urllib's errors are kinds of OSError.)
        return False
