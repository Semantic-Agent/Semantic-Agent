"""Shared test helpers ("fixtures") for all test files.

pytest reads this file automatically; its name must be ``conftest.py``.

A *fixture* is a function that prepares something a test needs. A test asks
for a fixture simply by having a parameter with the fixture's name. For
example, a test written as ``def test_x(free_port): ...`` receives the value
returned by the ``free_port`` function below.

pytest also provides fixtures of its own. The one used most here is
``tmp_path``: a fresh, empty temporary folder, different for every test.
"""

import ipaddress
import os
import re
import shutil
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import typer.rich_utils

from semantic_agent import debug
from semantic_agent.agents import program_provider
from semantic_agent.agents import provider as provider_module
from semantic_agent.alignments.by_letters import forget_candidates
from semantic_agent.endpoints import EndpointDriver, driver_for
from semantic_agent.endpoints import oxigraph as oxigraph_module
from semantic_agent.endpoints import process as process_module
from semantic_agent.models_file import models_file_beside
from semantic_agent.ontology.snapshot import forget_snapshots
from semantic_agent.system import HOME_VARIABLE
from semantic_agent.workspace import MANAGED_HOST, Workspace, manifest_path, write_manifest

# A line of progress, shown while a model judges thing by thing: "  3 of 61  class ...".
_PROGRESS = re.compile(r"  \d+ of \d+  .*")


def progress_in(lines: list[str]) -> list[str]:
    """Return the lines of progress among what a command printed, in their order."""

    return [line for line in lines if _PROGRESS.fullmatch(line)]


def without_progress(lines: list[str]) -> list[str]:
    """Return what a command printed without its lines of progress.

    A command that asks a model about many things shows a line for each
    answer as it comes. Most tests are about what the command says at the
    end; the tests of the progress itself read the lines with ``progress_in``.
    """

    return [line for line in lines if not _PROGRESS.fullmatch(line)]


def write_models_file(root: Path, text: str) -> Path:
    """Write ``text`` as the models file of the project folder ``root`` and return its path.

    A project's models are declared there, and not in its manifest (see
    ``models_file.py``). The project workspace is created if it does not
    exist yet. (The system's models file is written as any file is:
    ``(system_home / "models.toml").write_text(...)``.)
    """

    path = models_file_beside(manifest_path(root))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def servers_started_so_far() -> set[int]:
    """Return the pids of every server this run of the tests has started so far."""

    # The tool keeps each server it starts, by its pid, for as long as the
    # program runs (see ``endpoints/process.py``).
    return set(process_module._started_by_this_program)


def stop_servers_left_running(started_before: set[int]) -> list[str]:
    """Stop every server started since ``started_before`` that is still running.

    Returns one line for each: its pid and its command line.
    """

    left = []
    for pid, server in list(process_module._started_by_this_program.items()):
        if pid in started_before:
            continue
        # `poll` returns None while the program still runs.
        if server.poll() is not None:
            continue
        # The command it was started with: the tool hands it over as a list of words.
        words = server.args
        command = " ".join(str(word) for word in words) if isinstance(words, list) else str(words)
        left.append(f"pid {pid}: {command}")
        server.kill()  # stops it at once; it cannot refuse
        server.wait(timeout=10)
    return left


# `autouse=True` means: every test gets this fixture, without asking for it.
@pytest.fixture(autouse=True)
def no_server_left_running() -> Iterator[None]:
    """After every test: no server that the test started is still running.

    A test that starts a server stops it, or asks for a fixture that does
    (``driver``). Should one still run when the test is over, it would go
    on running after the tests have ended, for as long as the machine is
    on. That happened once, on 8 December 2026, with a stand-in server of
    ``tests/test_endpoints.py``; why it was not stopped is not known. So
    this fixture looks after every test. It stops what is left, and fails
    the test with the server's pid and command line: the next time, the
    test and the server are known.

    It is the first fixture in this file, and given to every test: pytest
    sets such a fixture up before the others and ends it after them, so it
    looks when every other fixture has stopped what it started.
    """

    started_before = servers_started_so_far()
    yield
    left = stop_servers_left_running(started_before)
    if left:
        pytest.fail(
            "this test left a server running, which was stopped now:\n  " + "\n  ".join(left)
        )


@pytest.fixture(autouse=True)
def no_ontology_in_memory() -> None:
    """Let every test begin as a program does that was just started: with nothing loaded."""

    forget_snapshots()
    forget_candidates()


@pytest.fixture(autouse=True)
def system_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty system workspace, different for every test.

    The real one is ``~/.semantic-agent/`` and belongs to the developer: a
    test must neither read it (its result would depend on the machine) nor
    write to it. So every test runs with the environment variable that puts
    the system workspace elsewhere. Programs a test starts inherit it.

    A test that wants system settings asks for this fixture and writes a
    ``config.toml`` into the folder it returns.
    """

    home = tmp_path_factory.mktemp("system-home")
    # `monkeypatch` sets the variable for this test only and restores it after.
    monkeypatch.setenv(HOME_VARIABLE, str(home))
    return home


@pytest.fixture(autouse=True)
def private_sign_in_folder(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """An empty folder for a saved ChatGPT sign-in, different for every test.

    The real one is under ``~/.config/`` and holds the developer's own
    sign-in. A test that found it could send requests on the developer's
    ChatGPT plan. So every test runs with the environment variable that puts
    per-user settings elsewhere (see ``chatgpt_auth.py``): for a test, nobody
    is signed in unless the test signs in itself, against a stand-in.
    """

    folder = tmp_path_factory.mktemp("private-settings")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(folder))
    return folder


# The variables in which a shell may hold a key for a model service, or the
# address requests to it are sent to. The Anthropic and OpenAI libraries
# read them by themselves, whatever our own settings say.
MODEL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


@pytest.fixture(autouse=True)
def no_model_keys(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test holds the developer's keys for a model service.

    The developer's shell usually has a key set, such as ``ANTHROPIC_API_KEY``.
    A test that builds a client for a model service would hold that real key,
    and one mistake in what is being tested could send a request with it:
    that costs money, and it sends text off the machine. So the variables are
    taken away for each test. A test that needs a key sets a made-up one
    itself.

    The home folder is replaced as well, by an empty one. The Anthropic
    library also looks under the home folder for a saved sign-in, and
    anything else that looks there finds nothing of the developer's.
    Programs a test starts inherit all of this.
    """

    for name in MODEL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


# The variables in which a shell may name a proxy, and the one that lists
# the addresses a proxy is not used for. Each counts in capitals as well.
PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


@pytest.fixture(autouse=True)
def no_proxy_in_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test begins without a proxy, and as a run that has said nothing of one yet.

    The developer's shell may name a proxy, as many do on the network of a
    university or a company. A test's own requests for a stand-in on this
    machine would then go to that proxy, and the tool would write a line
    about the proxy into a debug log whose lines a test counts. So the
    variables are taken away for each test. A test about a proxy sets one
    itself.

    The tool says once in a run that a proxy is left aside: for the
    endpoint (``_straight`` in ``endpoints/oxigraph.py``), and for each
    model on this machine (``straight_to_this_machine`` in
    ``agents/provider.py``). A test is a run of its own, so what an earlier
    test made it say is forgotten here.
    """

    for name in list(os.environ):
        if name.lower() in PROXY_VARIABLES:
            monkeypatch.delenv(name)
    oxigraph_module._straight.cache_clear()
    provider_module._said_to_go_straight.clear()


@pytest.fixture(autouse=True)
def help_without_terminal_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let typer print its help and its errors as plain text, whatever the environment says.

    Typer adds the codes of a terminal (bold, colours) to what it prints when
    one of the variables ``GITHUB_ACTIONS``, ``FORCE_COLOR`` and ``PY_COLORS``
    is set, also where nothing is a terminal. GitHub sets the first in every
    run of a workflow, and a person may have set the second. A test that
    reads help text, such as ``"No such option: -p" in result.output``, would
    then find the codes between the words and fail.

    Typer reads the three variables once, when it is loaded, and keeps the
    answer in ``FORCE_TERMINAL``. Taking the variables away for a test would
    come too late, so the answer itself is set: ``False`` means "never a
    terminal". Only commands that a test runs in this program are covered. A
    program a test starts decides for itself.
    """

    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


@pytest.fixture(autouse=True)
def no_real_programs(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test finds the developer's own ``claude`` or ``codex`` program.

    A model can be reached through one of these two programs
    (``agents/program_provider.py``), and a chat's ``/model`` asks an
    installed one which models it offers. A test that found the real
    program would start it, with whatever the developer has signed in to,
    and would print something else on a machine without it.

    So a program is found only if a test has put a stand-in for it on the
    ``PATH`` (``program_standin.py``): only the folders of stand-ins are
    looked in.
    """

    def find_a_stand_in(name: str) -> str | None:
        folders = [
            folder
            for folder in os.environ.get("PATH", "").split(os.pathsep)
            if "standin-" in folder
        ]
        if not folders:
            return None
        return shutil.which(name, path=os.pathsep.join(folders))

    monkeypatch.setattr(program_provider, "find_program", find_a_stand_in)


def _is_this_machine(host: object) -> bool:
    """Say whether ``host`` names this machine: "localhost", or an address such as 127.0.0.1."""

    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a name, and not "localhost": some other machine


def _is_an_address_in_numbers(host: str) -> bool:
    """Say whether ``host`` is an address written in numbers, such as 192.0.2.1, not a name."""

    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


@pytest.fixture(autouse=True)
def no_connection_to_another_machine(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """No test reaches another machine. One that tries is stopped, and fails.

    Tests talk to stand-in servers on this machine only. A test that reached
    a real model service would send text off the machine, and with a real
    key it would cost money. Taking the keys away (``no_model_keys``) is one
    guard; this is the other, and it does not depend on what a test or the
    code under test intends.

    Two things are watched, in the test's own program:

    * **connecting**: a connection to an address that is not this machine is
      refused with an ``OSError``;
    * **looking up a name**: asking for the address of a name other than
      "localhost" is refused too, because the question itself is sent to
      another machine.

    The code under test may catch that error and report "cannot reach the
    server". So what was tried is also kept in a list, and at the end the
    test fails if the list is not empty. The list is what a test receives
    when it asks for this fixture by name; a test that tries on purpose
    empties it.

    Not watched: a program that a test starts. It is a separate program, and
    is kept from harm by having no key and no settings of the developer's.
    """

    tried: list[str] = []
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def refusal(host: object) -> OSError:
        """Note that ``host`` was tried, and make the error that stops the try."""

        name = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
        tried.append(name)
        return OSError(f"a test tried to reach another machine: {name}")

    def host_of(address: Any) -> object:
        """Return the machine an address names, or "localhost" for a socket file."""

        # Internet addresses are (host, port, ...). Anything else, such as
        # the path of a Unix socket, cannot lead to another machine.
        return address[0] if isinstance(address, tuple) else "localhost"

    def connect(self: socket.socket, address: Any) -> None:
        if not _is_this_machine(host_of(address)):
            raise refusal(host_of(address))
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_this_machine(host_of(address)):
            raise refusal(host_of(address))
        return real_connect_ex(self, address)

    def getaddrinfo(host: Any, *arguments: Any, **named: Any) -> Any:
        # No host at all means "this machine" (a server asking where to
        # listen). An address in numbers needs no question to anyone; if it
        # is another machine's, connecting to it is refused above.
        local = host is None or host == "" or _is_this_machine(host)
        if not local and not _is_an_address_in_numbers(str(host)):
            raise refusal(host)
        return real_getaddrinfo(host, *arguments, **named)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)

    yield tried

    if tried:
        pytest.fail(
            "this test tried to reach another machine: "
            + ", ".join(tried)
            + ". Tests use stand-in servers on 127.0.0.1 only."
        )


@pytest.fixture(autouse=True)
def the_same_terminal_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test sees a terminal of 80 columns and 24 lines.

    A command wraps what it prints to the width of the terminal, and several
    tests compare that text. Started in a narrow window, or with ``COLUMNS``
    set in the shell, those tests would fail though nothing is wrong. So the
    size is fixed for each test. Programs a test starts inherit it.
    """

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "24")


@pytest.fixture(autouse=True)
def debug_mode_off(system_home: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test runs in debug mode unless it switches the mode on itself.

    The developer may have ``SEMANTIC_AGENT_DEBUG=1`` set in the shell for an
    afternoon of testing by hand. With it, every command a test runs would
    print debug lines and write a log file, and tests that compare what a
    command prints would fail. So the variable is taken away for each test.

    After the test, a debug mode that the test switched on and did not
    switch off is ended, so that it cannot reach the next test. (This
    fixture asks for ``system_home`` so that the system workspace is still
    the test's own folder at that moment: a last log file may be written
    there.)
    """

    monkeypatch.delenv(debug.DEBUG_VARIABLE, raising=False)
    yield
    debug.end()


@pytest.fixture
def free_port() -> int:
    """A port number that no program is using right now.

    Tests must not use the default port 7878: a real endpoint might be
    running there on the developer's machine.
    """

    # Asking for port 0 makes the operating system pick any free port.
    # We read which one it picked, then close the socket to free it again.
    with socket.socket() as probe:
        probe.bind((MANAGED_HOST, 0))
        port: int = probe.getsockname()[1]
    return port


@pytest.fixture
def endpoint_workspace(tmp_path: Path, free_port: int) -> Workspace:
    """A temporary workspace with one endpoint, called "main", on a free port."""

    manifest_text = f'[endpoints.main]\nkind = "managed"\nport = {free_port}\n'
    write_manifest(tmp_path, manifest_text)
    return Workspace.load(tmp_path)


@pytest.fixture
def driver(endpoint_workspace: Workspace) -> Iterator[EndpointDriver]:
    """The driver for the "main" endpoint. The server is not started yet.

    A fixture that uses ``yield`` has two halves: the part before ``yield``
    runs before the test, the part after it runs when the test has finished,
    even if the test failed. Here the second half stops the server, so no
    test can leave a server running.
    """

    endpoint_driver = driver_for(endpoint_workspace, "main")
    yield endpoint_driver
    endpoint_driver.stop()


@pytest.fixture
def oxigraph_installed() -> None:
    """Skip the test if the Oxigraph program is not installed.

    Tests that start a real server ask for this fixture. On a machine without
    Oxigraph they are reported as "skipped" instead of failing.
    """

    if oxigraph_module._find_program() is None:
        pytest.skip("the oxigraph program is not installed")
