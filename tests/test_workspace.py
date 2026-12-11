"""Tests for the project workspace: where its files are, and its manifest.

``tmp_path`` is a pytest fixture: a fresh, empty temporary folder for each test.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.cli import app
from semantic_agent.settings import describe_model
from semantic_agent.workspace import (
    DEFAULT_MANAGED_PORT,
    ManifestError,
    Workspace,
    create_manifest,
    create_models_file,
    find_project,
    manifest_path,
    save_settings,
    write_manifest,
)

runner = CliRunner()


# ----- where things are ---------------------------------------------------------------


def test_everything_recorded_is_in_the_hidden_folder(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')

    workspace = Workspace.load(tmp_path)

    space = tmp_path / ".semantic-space"
    assert workspace.space == space
    assert workspace.manifest == space / "config.toml"
    assert workspace.blocks_dir == space / "blocks"
    assert workspace.proposals_dir == space / "proposals"
    assert workspace.runs_dir == space / "runs"
    assert workspace.change_log == space / "history" / "changes.jsonl"
    assert workspace.cache_dir == space / "cache"
    assert workspace.ontology_overlay("library") == space / "ontologies/library/accepted.ttl"
    assert workspace.ontology_removed("library") == space / "ontologies/library/removed.json"
    # Your own file is where you put it: in the project folder.
    assert workspace.ontology_source("library") == tmp_path / "library.ttl"


def test_working_on_a_project_leaves_your_folder_as_it_was(tmp_path: Path) -> None:
    # A project folder with one file of yours.
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    project = ["--project", str(tmp_path)]

    # Take a block, propose a change, accept it: each of these records something.
    taken = runner.invoke(app, ["block", "get", "library", "--about", "Book", *project])
    proposed = runner.invoke(
        app, ["propose", "add", "library", "-", *project], input=":Essay a owl:Class .\n"
    )
    proposal_id = proposed.output.split()[1]  # the output starts with "Proposal p-..."
    accepted = runner.invoke(app, ["proposal", "accept", proposal_id, *project])
    assert (taken.exit_code, proposed.exit_code, accepted.exit_code) == (0, 0, 0)

    # The only thing added to your folder is the hidden workspace.
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [".semantic-space", "library.ttl"]
    assert sorted(entry.name for entry in (tmp_path / ".semantic-space").iterdir()) == [
        "blocks",
        "cache",  # holds the lock file that accepting used
        "config.toml",
        "history",
        "ontologies",
        "proposals",
        "state.json",  # where the ontology stands after the accepted change
    ]


def test_a_folder_without_the_hidden_folder_is_not_a_project(tmp_path: Path) -> None:
    with pytest.raises(
        ManifestError, match=r"is not a project: it has no \.semantic-space/config\.toml"
    ) as refused:
        Workspace.load(tmp_path)

    # The message says how to name a project, with the option in full: "-p"
    # is the mode in which the assistant is given one task, never a short
    # form of --project.
    assert str(refused.value).endswith("or name your project folder with --project FOLDER")


def test_a_project_is_found_from_any_folder_inside_it(tmp_path: Path) -> None:
    project = tmp_path / "coins"
    write_manifest(project, "")
    deep = project / "records" / "2024"
    deep.mkdir(parents=True)

    assert find_project(project) == project
    assert find_project(deep) == project
    assert find_project(tmp_path) is None  # above the project: not part of it


def test_the_nearest_project_above_is_the_one(tmp_path: Path) -> None:
    # A project inside a folder of another project.
    write_manifest(tmp_path, "")
    inner = tmp_path / "study"
    write_manifest(inner, "")

    assert find_project(inner / "notes") == inner
    assert find_project(tmp_path / "other") == tmp_path


# ----- the manifest -------------------------------------------------------------------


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

    assert manifest_path(root).is_file()


def test_a_new_workspace_keeps_its_cache_out_of_version_control(tmp_path: Path) -> None:
    create_manifest(tmp_path)

    ignored = (tmp_path / ".semantic-space" / ".gitignore").read_text(encoding="utf-8")

    assert "cache/" in ignored.splitlines()


def test_create_manifest_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    write_manifest(tmp_path, "# mine\n")

    with pytest.raises(ManifestError, match="already exists"):
        create_manifest(tmp_path)
    assert manifest_path(tmp_path).read_text(encoding="utf-8") == "# mine\n"

    create_manifest(tmp_path, force=True)
    assert "[endpoints.workspace]" in manifest_path(tmp_path).read_text(encoding="utf-8")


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


def test_a_manifest_saved_in_another_encoding_is_reported(tmp_path: Path) -> None:
    # An editor saved the manifest as Latin-1: the "ë" is one byte that is not UTF-8.
    write_manifest(tmp_path, "")
    manifest_path(tmp_path).write_bytes('[you]\nname = "Zoë"\n'.encode("latin-1"))

    with pytest.raises(ManifestError, match=r"config\.toml: it is not text in UTF-8"):
        Workspace.load(tmp_path)


def test_a_manifest_that_may_not_be_read_is_reported(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    manifest_path(tmp_path).chmod(0o000)  # nobody may read it

    try:
        with pytest.raises(ManifestError, match=r"cannot read .*config\.toml: Permission denied"):
            Workspace.load(tmp_path)
    finally:
        manifest_path(tmp_path).chmod(0o644)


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


def test_a_name_that_cannot_be_used_is_told_in_plain_words(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[ontologies."My Ontology"]\nsource = "a.ttl"\n')

    with pytest.raises(ManifestError) as caught:
        Workspace.load(tmp_path)

    message = str(caught.value)
    assert "  ontologies.My Ontology: a name starts with a lowercase letter or a digit" in message
    # Not in the words of the library that checks the file.
    assert "pattern" not in message
    assert "[key]" not in message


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
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    workspace = Workspace.load(tmp_path)
    # The overlay is kept in the workspace, and adds one class.
    overlay = workspace.ontology_overlay("library")
    overlay.parent.mkdir(parents=True)
    overlay.write_text(prefixes + ":Novel a owl:Class .\n", encoding="utf-8")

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
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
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
    write_manifest(tmp_path, "")
    write_models_file(tmp_path, models)
    workspace = Workspace.load(tmp_path)

    with pytest.raises(ManifestError, match="several models; choose one with --model"):
        workspace.model()
    assert workspace.model("local")[0] == "local"

    write_manifest(tmp_path, '[agents]\nmodel = "claude"\n')
    assert Workspace.load(tmp_path).model()[0] == "claude"


def test_the_usual_model_is_the_one_named_or_the_only_one(tmp_path: Path) -> None:
    models = (
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
    )

    # No model declared: the only one there is, is Claude.
    write_manifest(tmp_path, "")
    assert Workspace.load(tmp_path).usual_model_name() == "claude"

    # Several, and none named in [agents]: there is no usual one.
    write_models_file(tmp_path, models)
    assert Workspace.load(tmp_path).usual_model_name() is None

    # Several, and one named in [agents].
    write_manifest(tmp_path, '[agents]\nmodel = "local"\n')
    assert Workspace.load(tmp_path).usual_model_name() == "local"


def test_agents_must_name_a_declared_model(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[agents]\nmodel = "gpt"\n')

    with pytest.raises(ManifestError, match=r"no \[models.gpt\] is declared"):
        Workspace.load(tmp_path)


def test_effort_is_not_for_a_model_of_a_chatgpt_plan(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path, '[models.plan]\nprovider = "chatgpt"\nmodel = "gpt-thinker"\neffort = "high"\n'
    )

    # The table is left out; using the model is what is refused.
    with pytest.raises(ManifestError, match='effort cannot be set for provider = "chatgpt"'):
        Workspace.load(tmp_path).model("plan")


def test_a_model_reached_through_a_program_takes_the_levels_of_its_program(
    tmp_path: Path,
) -> None:
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path,
        '[models.claude-code]\nprovider = "claude-code"\neffort = "max"\n'
        '[models.codex]\nprovider = "codex"\neffort = "ultra"\n',
    )

    models = Workspace.load(tmp_path).settings.models

    assert models["claude-code"].effort == "max"
    assert models["codex"].effort == "ultra"  # a level that only the codex program has
    assert describe_model(models["codex"]) == (
        "its usual model, at the codex program on this machine, effort ultra"
    )


@pytest.mark.parametrize(
    ("table", "why"),
    [
        (
            'provider = "codex"\neffort = "none"\n',
            'effort = "none" is not a level of the codex program; '
            "it takes low, medium, high, xhigh, max or ultra",
        ),
        (
            'provider = "claude-code"\neffort = "ultra"\n',
            'effort = "ultra" is not a level of the claude program; '
            "it takes low, medium, high, xhigh or max",
        ),
        (
            'provider = "anthropic"\nmodel = "claude-opus-5-5"\neffort = "ultra"\n',
            'effort = "ultra" is not a level of Claude; it takes low, medium, high, xhigh or max',
        ),
        (
            'provider = "openai"\nmodel = "gpt-thinker"\neffort = "ultra"\n',
            'effort = "ultra" is not a level of a model at OpenAI; '
            "it takes none, minimal, low, medium, high, xhigh or max",
        ),
    ],
)
def test_a_level_that_a_model_does_not_take_says_which_it_takes(
    tmp_path: Path, table: str, why: str
) -> None:
    write_manifest(tmp_path, "")
    models_file = write_models_file(tmp_path, "[models.mine]\n" + table)

    with pytest.raises(ManifestError) as refused:
        Workspace.load(tmp_path).model("mine")

    assert str(refused.value) == (
        f"the model 'mine' cannot be used: [models.mine] in {models_file}: {why}"
    )


def test_a_server_of_ones_own_takes_the_levels_of_effort_that_openai_has(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\neffort = "none"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )

    _name, config = Workspace.load(tmp_path).model("local")

    assert config.effort == "none"
    assert describe_model(config) == "qwen, at http://localhost:8000/v1, effort none"


def test_a_model_at_openai_takes_two_levels_of_effort_that_claude_does_not(
    tmp_path: Path,
) -> None:
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path, '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\neffort = "none"\n'
    )

    _name, config = Workspace.load(tmp_path).model("thinker")

    assert config.effort == "none"
    assert describe_model(config) == "gpt-thinker, at OpenAI, effort none"

    # The same level for Claude is refused, and the message says whose it is.
    write_models_file(
        tmp_path,
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\neffort = "minimal"\n',
    )
    with pytest.raises(
        ManifestError,
        match='effort = "minimal" is for a model at OpenAI; '
        "Claude takes low, medium, high, xhigh or max",
    ):
        Workspace.load(tmp_path).model("claude")


def test_the_starter_manifest_says_where_models_are_declared(tmp_path: Path) -> None:
    create_manifest(tmp_path)

    text = manifest_path(tmp_path).read_text(encoding="utf-8")

    # It declares no model itself, not even as an example.
    assert "declared in models.toml, beside" in text
    assert "[models." not in text
    assert "ANTHROPIC_API_KEY" in text
    assert Workspace.load(tmp_path).model()[0] == "claude"  # still valid as written


def test_the_starter_models_file_declares_three_models_the_tool_takes(tmp_path: Path) -> None:
    create_manifest(tmp_path)

    assert create_models_file(tmp_path) is True

    workspace = Workspace.load(tmp_path)
    models = workspace.settings.models
    assert {name: model.provider for name, model in models.items() if name != "claude-code"} == {
        "claude": "anthropic",
        "openai": "openai",  # OpenAI itself: no address
        "local": "openai-compatible",  # a server of one's own, with its address
        "codex": "codex",  # built in
    }
    assert models["openai"].model == "gpt-6-luna"
    assert models["openai"].base_url is None
    assert models["local"].base_url == "http://localhost:8000/v1"
    # None of the three tables is left out, and each comes from the project.
    assert workspace.settings.left_out == {}
    assert workspace.settings.origins["models.local"] == "project"


def test_a_models_file_that_is_there_is_replaced_only_when_asked(tmp_path: Path) -> None:
    create_manifest(tmp_path)
    mine = '[models.mine]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    path = write_models_file(tmp_path, mine)

    # Left as it is ...
    assert create_models_file(tmp_path) is False
    assert path.read_text(encoding="utf-8") == mine

    # ... unless the starter is to take its place: then nothing of it is kept.
    assert create_models_file(tmp_path, replace=True) is True
    assert sorted(Workspace.load(tmp_path).config.models) == ["claude", "local", "openai"]


def test_a_models_file_holds_models_only(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    path = write_models_file(tmp_path, '[agents]\nmodel = "claude"\n')

    with pytest.raises(ManifestError) as refused:
        Workspace.load(tmp_path)

    assert str(refused.value) == (
        f"{path} is not valid: a models file holds [models.NAME] tables only (found: agents). "
        f"Everything else is set in {manifest_path(tmp_path)}"
    )


def test_openai_itself_takes_no_address(tmp_path: Path) -> None:
    # How a server of one's own was declared until 11 December 2026.
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )

    with pytest.raises(
        ManifestError,
        match='provider = "openai" is OpenAI itself and takes no base_url; for a server '
        'at an address of its own, write provider = "openai-compatible"',
    ):
        Workspace.load(tmp_path).model("local")


def test_a_server_of_ones_own_must_say_where_it_is(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    write_models_file(tmp_path, '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n')

    with pytest.raises(
        ManifestError,
        match="base_url is missing: write the address of the server, "
        'such as "http://localhost:8000/v1"',
    ):
        Workspace.load(tmp_path).model("local")


# ----- writing settings back into the manifest ---------------------------------------


def test_settings_are_saved_and_the_rest_of_the_manifest_is_kept(tmp_path: Path) -> None:
    create_manifest(tmp_path)  # the starter manifest, with its comments
    workspace = Workspace.load(tmp_path)
    before = manifest_path(tmp_path).read_text(encoding="utf-8")
    name, model = workspace.model()

    save_settings(
        workspace,
        model_name=name,
        model=model.model_copy(update={"effort": "high"}),
        max_steps=40,
        auto_memory=True,
    )

    after = manifest_path(tmp_path).read_text(encoding="utf-8")
    assert after.startswith(before.rstrip())  # everything that was there is still there
    saved = Workspace.load(tmp_path)
    assert saved.config.agents.model == "claude"
    assert saved.config.agents.max_steps == 40
    assert saved.config.agents.auto_memory is True
    assert saved.model()[1].effort == "high"


def test_settings_that_would_break_the_manifest_are_not_written(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    models_file = write_models_file(
        tmp_path, '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
    )
    workspace = Workspace.load(tmp_path)
    before = manifest_path(tmp_path).read_text(encoding="utf-8")
    models_before = models_file.read_text(encoding="utf-8")
    _name, model = workspace.model()

    with pytest.raises(ManifestError, match=r"would make .* invalid"):
        save_settings(
            workspace,
            model_name="local",
            model=model.model_copy(update={"effort": "high"}),
            max_steps=100000,
            auto_memory=False,
        )

    # Neither file was written: not the manifest, and not the models file.
    assert manifest_path(tmp_path).read_text(encoding="utf-8") == before
    assert models_file.read_text(encoding="utf-8") == models_before


def test_settings_are_not_saved_into_a_manifest_in_another_encoding(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    workspace = Workspace.load(tmp_path)
    name, model = workspace.model()
    # While the workspace is in use, an editor saves the manifest as Latin-1.
    in_latin_1 = '[you]\nname = "Zoë"\n'.encode("latin-1")
    manifest_path(tmp_path).write_bytes(in_latin_1)

    with pytest.raises(ManifestError, match=r"config\.toml: it is not text in UTF-8"):
        save_settings(workspace, model_name=name, model=model, max_steps=40, auto_memory=False)

    assert manifest_path(tmp_path).read_bytes() == in_latin_1
