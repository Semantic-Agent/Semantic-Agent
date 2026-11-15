"""Tests for the top-level commands: --version, --help, init and status.

These tests run the command line inside Python, without opening a terminal.
``runner.invoke(app, ["status", "--workspace", "x"])`` does the same as typing
``semantic-agent status --workspace x``. The returned ``result`` holds what
the command printed (``result.output``) and its exit code (``result.exit_code``).
"""

from importlib.metadata import version
from pathlib import Path

from typer.testing import CliRunner

from semantic_agent import __version__
from semantic_agent.cli import app
from semantic_agent.workspace import MANIFEST_NAME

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


def test_init_creates_a_manifest_that_status_accepts(tmp_path: Path) -> None:
    created = runner.invoke(app, ["init", "--workspace", str(tmp_path)])
    assert created.exit_code == 0
    assert (tmp_path / MANIFEST_NAME).is_file()

    result = runner.invoke(app, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "Ontologies (0):" in result.output
    assert "workspace: managed oxigraph at http://127.0.0.1:7878" in result.output


def test_init_refuses_to_overwrite_an_existing_manifest(tmp_path: Path) -> None:
    runner.invoke(app, ["init", "--workspace", str(tmp_path)])

    result = runner.invoke(app, ["init", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "already exists" in result.output


def test_status_without_a_manifest_fails_with_a_hint(tmp_path: Path) -> None:
    result = runner.invoke(app, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "semantic-agent init" in result.output


def test_status_reports_an_invalid_manifest_without_a_traceback(tmp_path: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_text(
        '[endpoints.main]\nkind = "managed"\nport = 80\n', encoding="utf-8"
    )

    result = runner.invoke(app, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "endpoints.main.port" in result.output
    assert "Traceback" not in result.output


def test_status_fails_when_an_ontology_file_is_missing(tmp_path: Path) -> None:
    (tmp_path / "present.ttl").write_text("", encoding="utf-8")
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.present]\nsource = "present.ttl"\n'
        '[ontologies.absent]\nsource = "absent.ttl"\n',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "absent.ttl  [file not found]" in result.output
    assert "present.ttl  [file not found]" not in result.output
    assert "1 ontology file(s) not found" in result.output
