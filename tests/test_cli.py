from importlib.metadata import version

from typer.testing import CliRunner

from semantic_agent import __version__
from semantic_agent.cli import app

runner = CliRunner()


def test_package_version_matches_installed_metadata() -> None:
    assert __version__ == version("semantic-agent")


def test_version_option_prints_version_and_exits_cleanly() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"semantic-agent {__version__}"


def test_help_describes_the_program() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Usage" in result.output
    assert "--version" in result.output
