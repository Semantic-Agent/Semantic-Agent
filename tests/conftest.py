"""Shared test helpers ("fixtures") for all test files.

pytest reads this file automatically; its name must be ``conftest.py``.

A *fixture* is a function that prepares something a test needs. A test asks
for a fixture simply by having a parameter with the fixture's name. For
example, a test written as ``def test_x(free_port): ...`` receives the value
returned by the ``free_port`` function below.

pytest also provides fixtures of its own. The one used most here is
``tmp_path``: a fresh, empty temporary folder, different for every test.
"""

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from semantic_agent import debug
from semantic_agent.endpoints import EndpointDriver, driver_for
from semantic_agent.endpoints import oxigraph as oxigraph_module
from semantic_agent.system import HOME_VARIABLE
from semantic_agent.workspace import MANAGED_HOST, Workspace, write_manifest


# `autouse=True` means: every test gets this fixture, without asking for it.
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
