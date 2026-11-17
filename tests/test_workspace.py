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
    save_settings,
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


# ----- loading an ontology of the workspace ----------------------------------------


def test_an_ontology_is_loaded_with_its_accepted_changes(tmp_path: Path) -> None:
    prefixes = (
        "@prefix : <http://example.org/lib#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    )
    (tmp_path / "library.ttl").write_text(prefixes + ":Book a owl:Class .\n", encoding="utf-8")
    # The overlay sits next to the original and adds one class.
    (tmp_path / "library.accepted.ttl").write_text(
        prefixes + ":Novel a owl:Class .\n", encoding="utf-8"
    )
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    workspace = Workspace.load(tmp_path)

    graph, fingerprint = workspace.load_graph("library")
    snapshot = workspace.load_snapshot("library")

    assert len(graph) == 2
    assert snapshot.content_hash == fingerprint  # both read the same files
    assert sorted(snapshot.ontology.classes) == [
        "http://example.org/lib#Book",
        "http://example.org/lib#Novel",
    ]


def test_loading_an_undeclared_ontology_names_the_declared_ones(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    workspace = Workspace.load(tmp_path)

    with pytest.raises(ManifestError, match=r"no ontology named 'films' .* \(declared: library\)"):
        workspace.load_graph("films")
    with pytest.raises(ManifestError, match="no ontology named 'films'"):
        workspace.load_snapshot("films")


# ----- choosing a model -------------------------------------------------------------


def test_without_models_agents_use_claude(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    workspace = Workspace.load(tmp_path)

    name, config = workspace.model()

    assert name == "claude"
    assert (config.provider, config.model) == ("anthropic", "claude-opus-5-5")
    with pytest.raises(ManifestError, match="no model named 'local'"):
        workspace.model("local")


def test_the_only_model_declared_is_used(tmp_path: Path) -> None:
    write_manifest(
        tmp_path,
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )

    name, config = Workspace.load(tmp_path).model()

    assert name == "local"
    assert config.base_url == "http://localhost:8000/v1"


def test_with_several_models_one_must_be_chosen(tmp_path: Path) -> None:
    models = (
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
    )
    write_manifest(tmp_path, models)
    workspace = Workspace.load(tmp_path)

    with pytest.raises(ManifestError, match="several models; choose one with --model"):
        workspace.model()
    assert workspace.model("local")[0] == "local"

    write_manifest(tmp_path, models + '[agents]\nmodel = "claude"\n')
    assert Workspace.load(tmp_path).model()[0] == "claude"


def test_agents_must_name_a_declared_model(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[agents]\nmodel = "gpt"\n')

    with pytest.raises(ManifestError, match=r"no \[models.gpt\] is declared"):
        Workspace.load(tmp_path)


def test_effort_is_only_for_anthropic(tmp_path: Path) -> None:
    write_manifest(
        tmp_path, '[models.local]\nprovider = "openai"\nmodel = "qwen"\neffort = "high"\n'
    )

    with pytest.raises(ManifestError, match="effort can only be set"):
        Workspace.load(tmp_path)


def test_the_starter_manifest_explains_models(tmp_path: Path) -> None:
    create_manifest(tmp_path)

    text = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")

    assert "# [models.claude]" in text
    assert "ANTHROPIC_API_KEY" in text
    assert Workspace.load(tmp_path).model()[0] == "claude"  # still valid as written


# ----- writing settings back into the manifest ---------------------------------------


def test_settings_are_saved_and_the_rest_of_the_manifest_is_kept(tmp_path: Path) -> None:
    create_manifest(tmp_path)  # the starter manifest, with its comments
    workspace = Workspace.load(tmp_path)
    before = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
    name, model = workspace.model()

    save_settings(
        workspace,
        model_name=name,
        model=model.model_copy(update={"effort": "high"}),
        max_steps=40,
    )

    after = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
    assert after.startswith(before.rstrip())  # everything that was there is still there
    saved = Workspace.load(tmp_path)
    assert saved.config.agents.model == "claude"
    assert saved.config.agents.max_steps == 40
    assert saved.model()[1].effort == "high"


def test_settings_that_would_break_the_manifest_are_not_written(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[models.local]\nprovider = "openai"\nmodel = "qwen"\n')
    workspace = Workspace.load(tmp_path)
    before = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
    _name, model = workspace.model()

    with pytest.raises(ManifestError, match=r"would make .* invalid"):
        save_settings(workspace, model_name="local", model=model, max_steps=100000)

    assert (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8") == before
