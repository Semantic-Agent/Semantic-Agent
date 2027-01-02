"""Tests for starting, stopping and inspecting an endpoint (no data loading).

The fixtures ``driver`` and ``endpoint_workspace`` come from ``conftest.py``.
Tests marked ``@needs_oxigraph`` start a real Oxigraph server on a free port;
the others never start one. The tests about a connection that fails send
a query and an empty file to a stand-in server. The last tests are about a
proxy that is set in the shell: nothing for the endpoint may go to it.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from semantic_agent.endpoints import EndpointDriver, EndpointError, EndpointStatus, driver_for
from semantic_agent.endpoints import oxigraph as oxigraph_module
from semantic_agent.workspace import MANAGED_HOST, Workspace, write_manifest

# Put `@needs_oxigraph` above a test to skip it when Oxigraph is not installed.
needs_oxigraph = pytest.mark.usefixtures("oxigraph_installed")


def record_pid(workspace: Workspace, content: str) -> Path:
    """Write a pid file for the "main" endpoint, as an earlier run might have left it."""

    recorded = workspace.cache_dir / "endpoints" / "main" / "server.pid"
    recorded.parent.mkdir(parents=True)
    recorded.write_text(content, encoding="ascii")
    return recorded


def ask(sparql_url: str) -> bool:
    """Send the smallest SPARQL query, ``ASK {}``, and return the server's answer.

    A working server answers True. If no server is listening, this raises an error.
    """

    request = urllib.request.Request(
        f"{sparql_url}?query=ASK%20%7B%7D",
        headers={"Accept": "application/sparql-results+json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return bool(json.load(response)["boolean"])


def another_free_port() -> int:
    """A second port that no program is using right now (``free_port`` gives the first)."""

    # As in the fixture ``free_port``: the operating system picks one.
    with socket.socket() as probe:
        probe.bind((MANAGED_HOST, 0))
        port: int = probe.getsockname()[1]
    return port


def wait_until_it_answers(sparql_url: str) -> None:
    """Wait until a server that was just started answers at ``sparql_url``."""

    give_up_at = time.monotonic() + 15
    while True:
        try:
            ask(sparql_url)
        except OSError:
            assert time.monotonic() < give_up_at, "the server did not start"
            time.sleep(0.05)
        else:
            return


def test_unknown_endpoint_name_lists_the_declared_ones(endpoint_workspace: Workspace) -> None:
    with pytest.raises(EndpointError, match=r"no endpoint named 'other'.*declared: main"):
        driver_for(endpoint_workspace, "other")


def test_endpoint_that_was_never_started_is_stopped(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    state = driver.status()

    assert (state.name, state.engine, state.running, state.pid) == ("main", "oxigraph", False, None)
    assert state.sparql_url == f"{endpoint_workspace.config.endpoints['main'].url}/query"


def test_pid_file_of_an_unrelated_live_process_is_ignored_and_never_signalled(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    # Pretend a stale pid file points at a live program that is not our server.
    # The handiest such program is the one running this test: os.getpid().
    recorded = record_pid(endpoint_workspace, f"{os.getpid()}\n")

    # If stop() trusted the pid file blindly, it would kill the test run here.
    assert driver.stop().running is False

    assert not recorded.exists()


def test_unreadable_pid_file_counts_as_stopped(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    record_pid(endpoint_workspace, "not a pid\n")

    assert driver.status().running is False


def test_start_explains_how_to_install_a_missing_oxigraph(
    driver: EndpointDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `monkeypatch` (a pytest fixture) replaces something for the duration of
    # one test. Here we replace the function that looks for the oxigraph
    # program with one that always answers "not found".
    monkeypatch.setattr(oxigraph_module, "_find_program", lambda: None)

    with pytest.raises(EndpointError, match="uv sync"):
        driver.start()


@needs_oxigraph
def test_start_refuses_a_port_another_program_is_using(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    port = endpoint_workspace.config.endpoints["main"].port

    # Play the role of "another program": listen on the endpoint's port ourselves.
    with socket.socket() as occupant:
        occupant.bind((MANAGED_HOST, port))
        occupant.listen()

        with pytest.raises(EndpointError, match=f"port {port} is already in use"):
            driver.start()

    assert driver.status().running is False


@needs_oxigraph
def test_started_endpoint_answers_sparql_until_stopped(driver: EndpointDriver) -> None:
    started = driver.start()

    assert started.running is True
    assert started.pid is not None
    assert ask(started.sparql_url) is True

    again = driver.start()
    assert again.pid == started.pid  # starting twice keeps the same server

    stopped = driver.stop()
    assert (stopped.running, stopped.pid) == (False, None)
    with pytest.raises(OSError):  # any connection failure will do
        ask(started.sparql_url)

    assert driver.stop().running is False  # stopping twice is harmless


@needs_oxigraph
def test_endpoint_can_be_restarted_on_its_existing_store(driver: EndpointDriver) -> None:
    first = driver.start()
    driver.stop()

    second = driver.start()

    assert second.running is True
    assert second.pid != first.pid
    assert ask(second.sparql_url) is True


@needs_oxigraph
def test_a_port_changed_in_the_manifest_is_noticed_while_the_server_runs(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    started = driver.start()
    old_port = endpoint_workspace.config.endpoints["main"].port
    # The port is changed in the manifest while the server runs.
    new_port = another_free_port()
    write_manifest(
        endpoint_workspace.root, f'[endpoints.main]\nkind = "managed"\nport = {new_port}\n'
    )
    changed = driver_for(Workspace.load(endpoint_workspace.root), "main")

    # The server is still where it was started, and the status says so.
    state = changed.status()
    assert (state.running, state.pid, state.sparql_url) == (True, started.pid, started.sparql_url)

    # Nothing is sent to the new port, where nobody listens: the tool says
    # where the server runs, and what to do.
    explained = f"is running at port {old_port}, but the manifest now says port {new_port}"
    with pytest.raises(EndpointError, match=explained):
        changed.start()
    with pytest.raises(EndpointError, match=explained):
        changed.query("ASK {}", "application/sparql-results+json")

    # As the message says: stopped and started again, it is at the new port.
    assert changed.stop().running is False
    assert ask(changed.start().sparql_url) is True
    assert changed.status().sparql_url == f"http://{MANAGED_HOST}:{new_port}/query"


# ----- when the pid file is lost while the server runs ----------------------------
#
# The pid file is in the cache, and can get lost: the cache is tidied up, or a
# program that syncs folders removes the file. The server then still runs and
# holds its port. The tool finds it again among the running processes, and it
# is strict about what it takes for its own server.


def start_and_lose_the_pid_file(driver: EndpointDriver, workspace: Workspace) -> EndpointStatus:
    """Start the "main" endpoint, then remove its pid file. Returns how it was started."""

    started = driver.start()
    (workspace.cache_dir / "endpoints" / "main" / "server.pid").unlink()
    return started


def command_of_the_server(workspace: Workspace, program: Path | str) -> list[str]:
    """Return ``program`` with the arguments the driver gives the "main" endpoint's server."""

    store = (workspace.cache_dir / "endpoints" / "main" / "store").resolve()
    port = workspace.config.endpoints["main"].port
    return [str(program), "serve", "--location", str(store), "--bind", f"{MANAGED_HOST}:{port}"]


@needs_oxigraph
def test_status_finds_the_server_again_without_its_pid_file(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    started = start_and_lose_the_pid_file(driver, endpoint_workspace)

    assert driver.status() == started  # running, under the same pid, at the same address


@needs_oxigraph
def test_start_finds_the_server_again_without_its_pid_file(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    started = start_and_lose_the_pid_file(driver, endpoint_workspace)

    # The port is taken, but by our own server: that is no reason to refuse.
    assert driver.start() == started
    assert ask(started.sparql_url) is True


@needs_oxigraph
def test_stop_finds_the_server_again_without_its_pid_file(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    started = start_and_lose_the_pid_file(driver, endpoint_workspace)

    assert driver.stop().running is False

    with pytest.raises(OSError):  # nobody answers any more: it really was stopped
        ask(started.sparql_url)


def test_another_program_with_the_arguments_of_our_server_is_never_taken_for_it(
    driver: EndpointDriver, endpoint_workspace: Workspace, tmp_path: Path
) -> None:
    # A program of ours runs with exactly the arguments of our server, in a
    # session of its own, and something listens on our port. But the program
    # is Python, running a script called "serve", and not oxigraph.
    port = endpoint_workspace.config.endpoints["main"].port
    (tmp_path / "serve").write_text("import time; time.sleep(60)\n", encoding="utf-8")
    other_program = subprocess.Popen(
        command_of_the_server(endpoint_workspace, sys.executable),
        cwd=tmp_path,  # where Python finds the script "serve"
        start_new_session=True,
    )
    try:
        with socket.socket() as occupant:
            occupant.bind((MANAGED_HOST, port))
            occupant.listen()

            assert driver.status().running is False
            with pytest.raises(EndpointError, match="already in use by another program"):
                driver.start()
            assert driver.stop().running is False

        assert other_program.poll() is None  # it still runs: it was never signalled
    finally:
        other_program.kill()
        other_program.wait()


@needs_oxigraph
def test_a_server_started_by_hand_is_never_taken_for_our_server(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    # Somebody runs the oxigraph program by hand, with the very arguments of
    # our server. Started from a terminal, it does not lead a session of its
    # own, as a server started by the tool does. So it is left alone.
    program = oxigraph_module._find_program()
    assert program is not None
    command = command_of_the_server(endpoint_workspace, program)
    Path(command[3]).mkdir(parents=True)  # the folder for its data
    by_hand = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        sparql_url = f"{endpoint_workspace.config.endpoints['main'].url}/query"
        wait_until_it_answers(sparql_url)

        assert driver.status().running is False
        with pytest.raises(EndpointError, match="already in use by another program"):
            driver.start()
        assert driver.stop().running is False

        assert ask(sparql_url) is True  # it still answers: it was never signalled
    finally:
        by_hand.terminate()
        by_hand.wait()


# ----- when the server program misbehaves ---------------------------------------
#
# These tests replace the oxigraph program with a small stand-in script, so
# they run without Oxigraph and can make the "server" fail in a chosen way.


def use_stand_in_program(
    monkeypatch: pytest.MonkeyPatch, folder: Path, python_code: str, *, executable: bool = True
) -> None:
    """Make the driver start a script containing ``python_code`` instead of oxigraph."""

    script = folder / "stand-in-server"
    # The first line tells the system to run the script with this Python.
    script.write_text(f"#!{sys.executable}\n{python_code}\n", encoding="utf-8")
    if executable:
        script.chmod(0o755)  # mark the file as a program that may be run
    monkeypatch.setattr(oxigraph_module, "_find_program", lambda: script)


def test_server_that_exits_at_once_is_reported_with_its_last_words(
    driver: EndpointDriver, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_stand_in_program(monkeypatch, tmp_path, "raise SystemExit('disk is full')")

    with pytest.raises(EndpointError) as caught:
        driver.start()

    assert "exited during start-up" in str(caught.value)
    assert "disk is full" in str(caught.value)  # taken from the server's log
    assert driver.status().running is False


def test_server_that_never_answers_is_stopped_and_reported(
    endpoint_workspace: Workspace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_stand_in_program(monkeypatch, tmp_path, "import time; time.sleep(60)")
    silent_driver = oxigraph_module.OxigraphDriver(
        name="main",
        config=endpoint_workspace.config.endpoints["main"],
        state_dir=endpoint_workspace.cache_dir / "endpoints" / "main",
    )

    with pytest.raises(EndpointError, match=r"did not answer within 0\.5s"):
        silent_driver.start(timeout_s=0.5)

    assert silent_driver.status().running is False  # not left running


def test_server_program_that_may_not_be_run_is_reported(
    driver: EndpointDriver, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_stand_in_program(monkeypatch, tmp_path, "pass", executable=False)

    with pytest.raises(EndpointError, match="could not be started"):
        driver.start()

    assert driver.status().running is False


# ----- when the connection to the server fails ----------------------------------
#
# The stand-in below is a server that is ready when the driver asks, and then
# lets every query and every upload down, in the way a test chooses.

MISBEHAVING_SERVER = """
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # The driver's question "are you ready?" gets a proper answer.
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        # A query or an upload: take what was sent, then let the driver down.
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        HOW

    do_PUT = do_POST

    def log_message(self, *arguments):
        pass  # print nothing


# The driver names the port at the end of the command line: "--bind 127.0.0.1:<port>".
port = int(sys.argv[-1].rpartition(":")[2])
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

# Three ways to let the driver down, as lines of Python for the place marked HOW.
CLOSES_THE_CONNECTION = "return  # without a word"
DOES_NOT_ANSWER_IN_TIME = "time.sleep(3)"
SENDS_HALF_AN_ANSWER = (
    'self.send_response(200); self.send_header("Content-Length", "100"); '
    'self.end_headers(); self.wfile.write(b"half")'
)


# Each way, with what the driver says about it.
WAYS_TO_FAIL = pytest.mark.parametrize(
    ("how", "explanation"),
    [
        (CLOSES_THE_CONNECTION, "the connection to the server was lost"),
        (DOES_NOT_ANSWER_IN_TIME, r"the server did not answer within 0\.3 seconds"),
        (SENDS_HALF_AN_ANSWER, "the connection to the server was lost"),
    ],
    ids=["closes the connection", "does not answer in time", "sends half an answer"],
)


def start_misbehaving_server(
    driver: EndpointDriver, monkeypatch: pytest.MonkeyPatch, folder: Path, how: str
) -> None:
    """Start the stand-in as the endpoint's server; the driver gives up on it after 0.3 s."""

    use_stand_in_program(monkeypatch, folder, MISBEHAVING_SERVER.replace("HOW", how))
    monkeypatch.setattr(oxigraph_module, "_REQUEST_TIMEOUT_S", 0.3)  # no long wait in a test
    driver.start()


@WAYS_TO_FAIL
def test_a_query_on_a_failed_connection_is_a_problem_of_the_endpoint(
    driver: EndpointDriver,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    how: str,
    explanation: str,
) -> None:
    start_misbehaving_server(driver, monkeypatch, tmp_path, how)

    refused = pytest.raises(
        EndpointError, match=f"endpoint 'main' could not answer the query: {explanation}"
    )
    with refused:
        driver.query("ASK {}", "application/sparql-results+json")


@WAYS_TO_FAIL
def test_an_upload_on_a_failed_connection_is_a_problem_of_the_endpoint(
    driver: EndpointDriver,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    how: str,
    explanation: str,
) -> None:
    start_misbehaving_server(driver, monkeypatch, tmp_path, how)
    people = tmp_path / "people.ttl"
    people.write_text("", encoding="utf-8")

    # The message names the endpoint, not the file: the file could be read.
    refused = pytest.raises(
        EndpointError, match=rf"endpoint 'main' could not load .*people\.ttl: {explanation}"
    )
    with refused:
        driver.load("urn:example:people", people)


# ---------------------------------------------------------------------------
# A proxy that is set in the shell
# ---------------------------------------------------------------------------
#
# The endpoint's server is on this machine, so no request for it may go to a
# proxy (see ``_straight`` in oxigraph.py). Python's usual way to send a
# request obeys the variable http_proxy for every address, 127.0.0.1 too.


@dataclass
class StandInProxy:
    """A stand-in for a proxy: its address, and what it has received."""

    url: str
    # The first line of each request, such as "PUT http://127.0.0.1:4321/store?graph=...".
    received: list[str] = field(default_factory=list)


@pytest.fixture
def proxy() -> Iterator[StandInProxy]:
    """A small HTTP server on this machine that keeps what it is sent, as a proxy would get it.

    It answers every request with the status 502: "the proxy could not
    reach the server". No variable names it yet: a test does that.
    """

    class KeepsWhatItGets(BaseHTTPRequestHandler):
        def keep(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))  # the body, if any
            stand_in.received.append(f"{self.command} {self.path}")
            self.send_response(502)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = do_PUT = do_DELETE = keep

        def log_message(self, *arguments: object) -> None:
            pass  # print nothing

    # Port 0 lets the operating system pick a free port.
    server = ThreadingHTTPServer((MANAGED_HOST, 0), KeepsWhatItGets)
    stand_in = StandInProxy(url=f"http://{MANAGED_HOST}:{server.server_address[1]}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield stand_in
    server.shutdown()
    server.server_close()


@needs_oxigraph
@pytest.mark.parametrize(
    "shell",
    [
        {"http_proxy": "PROXY"},
        {"HTTP_PROXY": "PROXY"},
        # "localhost" is not how the endpoint's address is written: 127.0.0.1.
        {"http_proxy": "PROXY", "no_proxy": "localhost"},
    ],
    ids=["http_proxy", "in-capitals", "no_proxy-names-localhost-only"],
)
def test_nothing_for_the_endpoint_goes_to_a_proxy(
    driver: EndpointDriver,
    proxy: StandInProxy,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shell: dict[str, str],
) -> None:
    for variable, value in shell.items():
        monkeypatch.setenv(variable, proxy.url if value == "PROXY" else value)
    people = tmp_path / "people.ttl"
    people.write_text(
        "<http://example.org/ann> a <http://example.org/Person> .\n"
        "<http://example.org/bob> a <http://example.org/Person> .\n",
        encoding="utf-8",
    )

    # Everything the driver sends: the question whether the server is ready,
    # a file, a query, and the removal of a graph.
    assert driver.start().running
    loaded = driver.load("urn:example:people", people)
    answer = driver.query(
        "ASK { GRAPH <urn:example:people> { ?who a <http://example.org/Person> } }",
        "application/sparql-results+json",
    )
    driver.drop_graph("urn:example:people")

    # The server itself answered, and the proxy was sent nothing.
    assert loaded == 2
    assert json.loads(answer)["boolean"] is True
    assert proxy.received == []


@needs_oxigraph
def test_the_endpoint_starts_though_nobody_answers_at_the_proxy(
    driver: EndpointDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before, every request went to the proxy, and the server seemed not to
    # answer: "did not answer within 15s during start-up".
    monkeypatch.setenv("http_proxy", f"http://{MANAGED_HOST}:{another_free_port()}")

    assert driver.start().running

    answer = driver.query("ASK {}", "application/sparql-results+json")
    assert json.loads(answer)["boolean"] is True
