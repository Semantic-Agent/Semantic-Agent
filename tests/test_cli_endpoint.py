"""Tests for the ``semantic-agent endpoint up / down / status`` commands.

The fixtures ``driver`` and ``endpoint_workspace`` come from ``conftest.py``.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.workspace import MANIFEST_NAME, Workspace

runner = CliRunner()


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_is_brought_up_and_down(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    workspace = ["--workspace", str(endpoint_workspace.root)]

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


def test_unknown_endpoint_name_is_rejected(endpoint_workspace: Workspace) -> None:
    result = runner.invoke(
        app, ["endpoint", "status", "other", "--workspace", str(endpoint_workspace.root)]
    )

    assert result.exit_code == 1
    assert "no endpoint named 'other'" in result.output


def test_workspace_without_endpoints_is_reported(tmp_path: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_text("", encoding="utf-8")

    result = runner.invoke(app, ["endpoint", "status", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "declares no endpoints" in result.output
