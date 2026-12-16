"""Tests for what is said when an optional part of the tool is missing.

The libraries for the models and for MCP are optional. Without one of them the
rest of the tool works, and whoever needs it is told how to add it: both for
an installed tool and for a checkout of the code (``how_to_add_a_part`` in
``errors.py``).
"""

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.chatgpt_oauth import INSTALL_HELP
from semantic_agent.cli import app
from semantic_agent.workspace import write_manifest

runner = CliRunner()

# A model for each of the two libraries that reach a service.
MODELS = """\
[models.claude]
provider = "anthropic"
model = "claude-opus-5-5"

[models.local]
provider = "openai-compatible"
base_url = "http://localhost:8000/v1"
model = "small-model"
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with no ontology, and the two models."""

    write_manifest(tmp_path, '[agents]\nmodel = "claude"\n')
    (tmp_path / ".semantic-space" / "models.toml").write_text(MODELS, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(("model", "library"), [("local", "openai"), ("claude", "anthropic")])
def test_a_missing_library_is_said_with_both_ways_to_add_it(
    project: Path, monkeypatch: pytest.MonkeyPatch, model: str, library: str
) -> None:
    # (None in the list of loaded modules makes Python's "import" fail.)
    monkeypatch.setitem(sys.modules, library, None)

    result = runner.invoke(
        app, ["agent", "run", "explorer", "Hello?", "--model", model, "--project", str(project)]
    )

    assert result.exit_code == 1
    assert (
        f"Ended: error. the {library} library is not installed. Install semantic-agent again with "
        f"the part '{library}' beside those you use (README, \"Install\"); in a checkout of the "
        f"code, run 'uv sync --extra {library}'"
    ) in result.output.splitlines()


def test_the_same_is_said_for_mcp_and_for_the_sign_in_with_chatgpt(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "semantic_agent.mcp_server", None)

    result = runner.invoke(app, ["mcp", "--project", str(project)])

    assert result.exit_code == 1
    assert "the MCP library is not installed. Install semantic-agent again with" in result.output
    assert "with the part 'chatgpt' beside those you use" in INSTALL_HELP
