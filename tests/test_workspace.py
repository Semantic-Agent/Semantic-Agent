"""Tests for reading, checking and creating the workspace manifest.

``tmp_path`` is a pytest fixture: a fresh, empty temporary folder for each test.
"""

from pathlib import Path

import pytest

from semantic_agent.workspace import (
    DEFAULT_MANAGED_PORT,
    MANIFEST_NAME,
    ManifestError,
    Workspace,
    create_manifest,
)


def write_manifest(root: Path, text: str) -> None:
    """Write ``text`` as the manifest of the workspace folder ``root``."""

    (root / MANIFEST_NAME).write_text(text, encoding="utf-8")


def test_starter_manifest_loads_with_one_managed_endpoint(tmp_path: Path) -> None:
    manifest = create_manifest(tmp_path)

    workspace = Workspace.load(tmp_path)

    assert manifest == workspace.manifest
    assert workspace.config.ontologies == {}
    endpoint = workspace.config.endpoints["workspace"]
    assert endpoint.engine == "oxigraph"
    assert endpoint.url == f"http://127.0.0.1:{DEFAULT_MANAGED_PORT}"


def test_create_manifest_makes_missing_directories(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "workspace"

    create_manifest(root)

    assert (root / MANIFEST_NAME).is_file()


def test_create_manifest_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    write_manifest(tmp_path, "# mine\n")

    with pytest.raises(ManifestError, match="already exists"):
        create_manifest(tmp_path)
    assert (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8") == "# mine\n"

    create_manifest(tmp_path, force=True)
    assert "[endpoints.workspace]" in (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")


def test_managed_endpoint_defaults_engine_and_port(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[endpoints.main]\nkind = "managed"\n')

    endpoint = Workspace.load(tmp_path).config.endpoints["main"]

    assert (endpoint.engine, endpoint.port) == ("oxigraph", DEFAULT_MANAGED_PORT)


def test_ontology_source_is_resolved_against_the_workspace_root(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[ontologies.cmt]\nsource = "ontologies/cmt.owl"\n')

    workspace = Workspace.load(tmp_path)

    assert workspace.ontology_source("cmt") == tmp_path / "ontologies" / "cmt.owl"


def test_missing_manifest_points_to_init(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="semantic-agent init"):
        Workspace.load(tmp_path)


def test_malformed_toml_is_reported_as_a_manifest_error(tmp_path: Path) -> None:
    write_manifest(tmp_path, "[endpoints\n")

    with pytest.raises(ManifestError, match="not valid TOML"):
        Workspace.load(tmp_path)


# `parametrize` runs the test below once for every entry in the list. Each entry
# gives a broken manifest (`text`), the location we expect the error message to
# name (`expected`), and a short label (`id`) that pytest shows in its report.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("unexpected = true\n", "unexpected", id="unknown-top-level-key"),
        pytest.param(
            '[endpoints.main]\nkind = "managed"\nprot = 7878\n',
            "endpoints.main.prot",
            id="misspelt-endpoint-key",
        ),
        pytest.param(
            '[endpoints.main]\nkind = "fuseki"\n', "endpoints.main.kind", id="unknown-kind"
        ),
        pytest.param(
            '[endpoints.main]\nkind = "managed"\nengine = "virtuoso"\n',
            "endpoints.main.engine",
            id="unknown-engine",
        ),
        pytest.param(
            '[endpoints.main]\nkind = "managed"\nport = 80\n',
            "endpoints.main.port",
            id="privileged-port",
        ),
        pytest.param("[ontologies.cmt]\n", "ontologies.cmt.source", id="ontology-without-source"),
        pytest.param(
            '[ontologies."My Ontology"]\nsource = "a.ttl"\n', "ontologies", id="unsafe-name"
        ),
    ],
)
def test_invalid_manifest_names_the_offending_location(
    tmp_path: Path, text: str, expected: str
) -> None:
    write_manifest(tmp_path, text)

    with pytest.raises(ManifestError) as caught:
        Workspace.load(tmp_path)

    assert expected in str(caught.value)


def test_two_endpoints_cannot_share_a_port(tmp_path: Path) -> None:
    write_manifest(
        tmp_path,
        '[endpoints.a]\nkind = "managed"\nport = 9000\n'
        '[endpoints.b]\nkind = "managed"\nport = 9000\n',
    )

    with pytest.raises(ManifestError, match="both use port 9000"):
        Workspace.load(tmp_path)
