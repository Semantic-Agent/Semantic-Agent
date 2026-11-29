"""Tests for the ``semantic-agent endpoint up / down / status`` commands.

The fixtures ``driver`` and ``endpoint_workspace`` come from ``conftest.py``.
"""

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.workspace import MANAGED_HOST, Workspace, write_manifest

runner = CliRunner()

# What another program runs: "semantic-agent endpoint up" in the project named
# on its command line, each time it is sent a line. After each run it prints,
# as one line of JSON, the exit code and what the command printed.
#
# The command typed in a terminal ends at once, and the server it started
# goes on alone. This program stays. So it tells the system not to keep a
# record of a server of its own that has stopped (SIGCHLD set to "ignore"):
# to the test, such a record would look like a server that still runs.
ENDPOINT_UP_WHEN_TOLD = """
import json
import signal
import sys
from typer.testing import CliRunner
from semantic_agent.cli import app

signal.signal(signal.SIGCHLD, signal.SIG_IGN)
runner = CliRunner()
print("ready", flush=True)
for _line in sys.stdin:
    result = runner.invoke(app, ["endpoint", "up", "--project", sys.argv[1]])
    print(json.dumps([result.exit_code, result.output]), flush=True)
"""


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_is_brought_up_and_down(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    workspace = ["--project", str(endpoint_workspace.root)]

    up = runner.invoke(app, ["endpoint", "up", *workspace])
    assert up.exit_code == 0
    assert f"main: running at {driver.status().sparql_url} (pid " in up.output

    # "up" prints the same status line as "status", then what it loaded.
    status = runner.invoke(app, ["endpoint", "status", "main", *workspace])
    assert up.output.startswith(status.output)
    assert "long-term memory: 0 verified block version(s)" in up.output

    down = runner.invoke(app, ["endpoint", "down", *workspace])
    assert down.exit_code == 0
    assert down.output.strip() == "main: stopped"


@pytest.mark.usefixtures("oxigraph_installed")
def test_two_endpoint_up_at_once_start_one_server_that_both_report(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    port = endpoint_workspace.config.endpoints["main"].port
    programs = [
        subprocess.Popen(
            [sys.executable, "-c", ENDPOINT_UP_WHEN_TOLD, str(endpoint_workspace.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]

    try:
        for program in programs:
            assert program.stdout is not None
            assert program.stdout.readline().strip() == "ready"
        for _round in range(4):
            for program in programs:
                assert program.stdin is not None
                program.stdin.write("go\n")  # both are released together
                program.stdin.flush()
            results = []
            for program in programs:
                assert program.stdout is not None
                exit_code, output = json.loads(program.stdout.readline())
                results.append((exit_code, output.splitlines()[0]))

            # Both commands went well and report the same server.
            status = driver.status()
            running = f"main: running at {status.sparql_url} (pid {status.pid})"
            assert results == [(0, running), (0, running)]
            # It is the only one: once it is stopped, nobody listens on the port.
            driver.stop()
            with pytest.raises(OSError), socket.create_connection((MANAGED_HOST, port)):
                pass
    finally:
        for program in programs:
            program.communicate()  # closes its input, which ends it


def test_unknown_endpoint_name_is_rejected(endpoint_workspace: Workspace) -> None:
    result = runner.invoke(
        app, ["endpoint", "status", "other", "--project", str(endpoint_workspace.root)]
    )

    assert result.exit_code == 1
    assert "no endpoint named 'other'" in result.output


def test_workspace_without_endpoints_is_reported(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")

    result = runner.invoke(app, ["endpoint", "status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "declares no endpoints" in result.output
