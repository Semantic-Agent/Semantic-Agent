"""Tests of the tests' own surroundings.

A test must not reach what belongs to the developer: the keys for the model
services, the home folder, the real settings. ``conftest.py`` has a fixture
for each of these, given to every test without asking. The tests here look
at what those fixtures leave behind, so that a fixture which is removed or
weakened by mistake is noticed.

A test must not leave anything behind either: a server it started is
stopped when the test is over. The last tests here look at the guard for that.

To see one of them fail, run it with a made-up key in the shell and the
fixture switched off:

    ANTHROPIC_API_KEY=made-up uv run pytest tests/test_isolation.py
"""

import os
import pwd
import re
import shutil
import socket
import sys
from pathlib import Path

import anthropic
import openai
import pytest

from conftest import servers_started_so_far, stop_servers_left_running
from semantic_agent.endpoints.process import ManagedProcess

# The variables in which the developer's shell may hold a key for a model
# service, or the address requests are sent to.
MODEL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


# ----- no key for a model service ------------------------------------------------------


def test_no_model_variable_of_the_shell_reaches_a_test() -> None:
    found = [name for name in MODEL_VARIABLES if name in os.environ]

    assert found == []


def test_the_home_folder_of_a_test_is_empty_and_not_the_developers() -> None:
    # The real home folder, as the system's list of users has it. It does not
    # depend on the HOME variable, which is what the fixture changes.
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)

    assert Path.home() != real_home
    assert Path.home().is_dir()
    assert list(Path.home().iterdir()) == []


def test_the_anthropic_library_finds_no_key() -> None:
    # The library looks in the environment, and in a folder under the home
    # folder where Anthropic's own sign-in is kept. A test has neither.
    client = anthropic.Anthropic()

    assert client.api_key is None
    assert client.auth_token is None
    assert client.base_url.host == "api.anthropic.com"  # not an address from the shell
    client.close()


def test_the_openai_library_finds_no_key() -> None:
    with pytest.raises(openai.OpenAIError, match="api_key"):
        openai.OpenAI()


# ----- no connection to another machine ------------------------------------------------
#
# These tests ask for the fixture by name, to be handed its list of what was
# tried. A test that tries on purpose empties the list again: otherwise the
# fixture would fail it at its end, as it fails any test that tried.


def test_a_connection_to_this_machine_is_let_through(
    no_connection_to_another_machine: list[str],
) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        with socket.create_connection(listener.getsockname(), timeout=2):
            pass

    assert no_connection_to_another_machine == []


def test_a_connection_to_another_machine_is_refused(
    no_connection_to_another_machine: list[str],
) -> None:
    # 192.0.2.1 is one of the addresses set aside for examples: no machine has it.
    refused = re.escape("a test tried to reach another machine: 192.0.2.1")
    with pytest.raises(OSError, match=refused):
        socket.create_connection(("192.0.2.1", 80), timeout=1)

    assert no_connection_to_another_machine == ["192.0.2.1"]
    no_connection_to_another_machine.clear()  # tried on purpose


def test_looking_up_the_name_of_another_machine_is_refused(
    no_connection_to_another_machine: list[str],
) -> None:
    # Asking for a name's address already sends a question off this machine.
    refused = re.escape("a test tried to reach another machine: api.anthropic.com")
    with pytest.raises(OSError, match=refused):
        socket.create_connection(("api.anthropic.com", 443), timeout=1)

    assert no_connection_to_another_machine == ["api.anthropic.com"]
    no_connection_to_another_machine.clear()  # tried on purpose


def test_the_anthropic_library_cannot_send_a_request(
    no_connection_to_another_machine: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The case the guard is for: a client that holds a key and is asked to
    # send. The key is made up; even so, nothing may leave.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up-key")
    client = anthropic.Anthropic(max_retries=0)

    with pytest.raises(anthropic.APIConnectionError):
        client.messages.create(
            model="any", max_tokens=1, messages=[{"role": "user", "content": "Hello"}]
        )
    client.close()

    assert no_connection_to_another_machine == ["api.anthropic.com"]
    no_connection_to_another_machine.clear()  # tried on purpose


# ----- the same terminal for every test ------------------------------------------------


def test_the_terminal_of_a_test_is_80_columns_wide() -> None:
    # Whatever the window the tests are started in: text that a command wraps
    # to the width of the terminal comes out the same everywhere.
    assert shutil.get_terminal_size() == (80, 24)


# ----- no server left running ------------------------------------------------------------


def test_a_server_that_a_test_leaves_running_is_stopped_and_named(tmp_path: Path) -> None:
    # A server is started as the tool starts one, and its pid file is taken
    # away: nothing can find the server by it any more, and nothing stops it.
    started_before = servers_started_so_far()
    managed = ManagedProcess(
        pid_file=tmp_path / "server.pid", log_file=tmp_path / "server.log", marker="left-behind"
    )
    pid = managed.start([sys.executable, "-c", "import time; time.sleep(60)", "left-behind"])
    managed.pid_file.unlink()
    assert managed.running_pid() is None

    left = stop_servers_left_running(started_before)

    # It is named with its pid and its command line, and it is gone.
    assert len(left) == 1
    assert left[0].startswith(f"pid {pid}: ")
    assert left[0].endswith("left-behind")
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # signal 0 only asks whether the process exists
    # Asked again, nothing is left to stop.
    assert stop_servers_left_running(started_before) == []


def test_a_server_that_a_test_stops_itself_is_not_named(tmp_path: Path) -> None:
    started_before = servers_started_so_far()
    managed = ManagedProcess(
        pid_file=tmp_path / "server.pid", log_file=tmp_path / "server.log", marker="stopped"
    )
    managed.start([sys.executable, "-c", "import time; time.sleep(60)", "stopped"])
    managed.stop(timeout_s=5)

    assert stop_servers_left_running(started_before) == []
