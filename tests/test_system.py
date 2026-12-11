"""Tests for the system workspace's settings, and how a workspace's manifest goes on top.

Every test runs with an empty system workspace of its own (the ``system_home``
fixture in ``conftest.py``), so nothing here reads or writes ``~/.semantic-agent/``.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.cli import app
from semantic_agent.settings import BUILT_IN, PROJECT, SYSTEM
from semantic_agent.system import (
    HOME_VARIABLE,
    SYSTEM_CONFIG_NAME,
    SystemConfig,
    SystemConfigError,
    load_system_config,
    save_chatgpt_model,
    system_config_path,
    system_dir,
)
from semantic_agent.workspace import (
    ManifestError,
    Workspace,
    create_manifest,
    manifest_path,
    write_manifest,
)

runner = CliRunner()

# A model on a local server, as the system's models file would declare it.
LOCAL_MODEL = '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\nbase_url = "http://localhost:8000/v1"\n'


def write_system_config(system_home: Path, text: str, models: str = "") -> None:
    """Write ``text`` as the system settings file, and ``models`` as its models file."""

    (system_home / SYSTEM_CONFIG_NAME).write_text(text, encoding="utf-8")
    if models:
        (system_home / "models.toml").write_text(models, encoding="utf-8")


def workspace_with(root: Path, manifest_text: str, models: str = "") -> Workspace:
    """Make ``root`` a workspace with this manifest and this models file, and load it."""

    write_manifest(root, manifest_text)
    if models:
        write_models_file(root, models)
    return Workspace.load(root)


# ----- where the system workspace is ---------------------------------------------------


def test_the_system_workspace_is_in_the_home_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(HOME_VARIABLE)
    monkeypatch.setenv("HOME", str(tmp_path))  # where Python looks for the home folder

    assert system_dir() == tmp_path / ".semantic-agent"
    assert system_config_path() == tmp_path / ".semantic-agent" / "config.toml"


def test_the_variable_puts_the_system_workspace_elsewhere(system_home: Path) -> None:
    assert system_dir() == system_home


# ----- reading the system settings file ------------------------------------------------


def test_without_a_system_file_nothing_is_set() -> None:
    assert load_system_config() == SystemConfig()


def test_the_system_file_is_read(system_home: Path) -> None:
    write_system_config(
        system_home, '[you]\nname = "Ann"\n[agents]\nmax_steps = 40\n', models=LOCAL_MODEL
    )

    config = load_system_config()

    assert config.you.name == "Ann"
    assert config.models["local"].model == "qwen"
    assert config.agents.max_steps == 40


def test_a_mistake_in_the_system_file_names_the_file(system_home: Path) -> None:
    write_system_config(system_home, "[agents]\nmax_stps = 40\n")  # a typing mistake
    with pytest.raises(SystemConfigError, match=r"config\.toml is not valid:\n  agents\.max_stps"):
        load_system_config()

    write_system_config(system_home, "[agents\n")
    with pytest.raises(SystemConfigError, match=r"config\.toml is not valid TOML"):
        load_system_config()


def test_a_mistake_in_the_system_file_is_told_in_plain_words(system_home: Path) -> None:
    # A model's name with a capital letter in it. Its table is left out, as
    # a wrong table is, and what is said names the models file.
    write_system_config(
        system_home, "", models='[models.Local]\nprovider = "openai"\nmodel = "qwen"\n'
    )
    (wrong,) = load_system_config().left_out

    assert wrong.said == (
        f"[models.Local] in {system_home / 'models.toml'}: a name starts with a lowercase "
        'letter or a digit, and holds only lowercase letters, digits, "-" and "_"'
    )

    # A rule of our own: its sentence stands as it was written.
    (system_home / "models.toml").unlink()
    write_system_config(system_home, '[agents]\nmodel = "local"\n')
    with pytest.raises(SystemConfigError) as raised:
        load_system_config()

    message = str(raised.value)
    assert "  (whole file): agents.model is 'local', but no [models.local] is declared" in message
    assert "Value error" not in message


def test_a_system_file_saved_in_another_encoding_names_the_file(system_home: Path) -> None:
    # An editor saved the file as Latin-1: the "ë" is one byte that is not UTF-8.
    in_latin_1 = '[you]\nname = "Zoë"\n'.encode("latin-1")
    (system_home / SYSTEM_CONFIG_NAME).write_bytes(in_latin_1)

    with pytest.raises(SystemConfigError, match=r"config\.toml: it is not text in UTF-8"):
        load_system_config()

    # A models file in another encoding is refused the same way, when it is
    # read and when a model is to be written into it, and is left as it was.
    (system_home / SYSTEM_CONFIG_NAME).unlink()
    (system_home / "models.toml").write_bytes(in_latin_1)
    with pytest.raises(SystemConfigError, match=r"models\.toml: it is not text in UTF-8"):
        load_system_config()
    with pytest.raises(SystemConfigError, match=r"models\.toml: it is not text in UTF-8"):
        save_chatgpt_model("gpt-5")
    assert (system_home / "models.toml").read_bytes() == in_latin_1


def test_the_system_file_names_only_its_own_models(system_home: Path) -> None:
    # Every workspace reads this file, so it cannot count on a workspace's models.
    write_system_config(system_home, '[agents]\nmodel = "local"\n')

    with pytest.raises(SystemConfigError, match=r"no \[models.local\] is declared"):
        load_system_config()


# ----- the manifest on top of the system's settings ------------------------------------


def test_a_system_model_can_be_used_in_any_workspace(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, "", models=LOCAL_MODEL)
    workspace = workspace_with(tmp_path, "")  # the project declares no model

    name, config = workspace.model()

    assert name == "local"
    assert config.base_url == "http://localhost:8000/v1"
    assert workspace.settings.origins["models.local"] == SYSTEM


def test_both_files_can_declare_models(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, '[agents]\nmodel = "local"\n', models=LOCAL_MODEL)
    workspace = workspace_with(
        tmp_path, "", models='[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    )

    # (Beside the two models that are built in for the claude and the codex program.)
    assert sorted(workspace.settings.chosen_from()) == ["claude", "local"]
    assert workspace.model()[0] == "local"  # the system's [agents] says so
    assert workspace.model("claude")[0] == "claude"
    assert workspace.settings.origins["models.claude"] == PROJECT


def test_a_workspace_model_replaces_a_system_model_of_the_same_name(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, "", models=LOCAL_MODEL)
    workspace = workspace_with(
        tmp_path,
        "",
        models='[models.local]\nprovider = "openai-compatible"\nmodel = "llama"\n'
        'base_url = "http://gpu:8000/v1"\n',
    )

    _name, config = workspace.model()

    assert (config.model, config.base_url) == ("llama", "http://gpu:8000/v1")
    assert workspace.settings.origins["models.local"] == PROJECT


def test_agent_settings_are_taken_one_by_one(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, "[agents]\nmax_steps = 40\nmax_seconds = 900\n")
    workspace = workspace_with(tmp_path, "[agents]\nmax_steps = 10\n")

    settings = workspace.settings

    assert settings.agents.max_steps == 10  # the manifest's
    assert settings.agents.max_seconds == 900  # the system's
    assert settings.agents.outline_classes == 150  # nobody set it
    assert settings.agents.auto_memory is False  # nobody set it: off
    assert settings.origins["agents.auto_memory"] == BUILT_IN
    assert settings.origins["agents.max_steps"] == PROJECT
    assert settings.origins["agents.max_seconds"] == SYSTEM
    assert settings.origins["agents.outline_classes"] == BUILT_IN


def test_a_manifest_value_wins_even_if_it_equals_the_built_in_one(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, "[agents]\nmax_steps = 40\n")
    workspace = workspace_with(tmp_path, "[agents]\nmax_steps = 24\n")  # 24 is the default

    assert workspace.settings.agents.max_steps == 24


def test_without_any_settings_everything_is_built_in(tmp_path: Path) -> None:
    workspace = workspace_with(tmp_path, "")

    settings = workspace.settings

    # Claude through Anthropic, which is used when no model is named; and
    # one model for each of the two programs, for whoever names it.
    assert list(settings.models) == ["claude", "claude-code", "codex"]
    assert settings.chosen_from() == ["claude"]
    assert settings.agents.max_steps == 24
    assert set(settings.origins.values()) == {BUILT_IN}


def test_a_manifest_may_name_a_system_model(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, "", models=LOCAL_MODEL)

    workspace = workspace_with(tmp_path, '[agents]\nmodel = "local"\n')

    assert workspace.model()[0] == "local"


def test_a_manifest_naming_an_unknown_model_says_where_models_are_declared(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, "", models=LOCAL_MODEL)

    with pytest.raises(ManifestError) as caught:
        workspace_with(tmp_path, '[agents]\nmodel = "gpt"\n')

    message = str(caught.value)
    assert "agents.model is 'gpt'" in message
    # Both models files are named: the project's and the system's.
    assert f"in {tmp_path / '.semantic-space' / 'models.toml'} or in " in message
    assert str(system_home / "models.toml") in message
    assert "(declared: local)" in message


# ----- your name ----------------------------------------------------------------------


def test_your_name_can_be_written_in_the_manifest(tmp_path: Path) -> None:
    workspace = workspace_with(tmp_path, '[you]\nname = "Ann"\n')

    assert workspace.settings.your_name == "Ann"
    assert workspace.settings.origins["you.name"] == PROJECT


def test_the_manifests_name_wins_over_the_systems(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, '[you]\nname = "Ann"\n')

    assert workspace_with(tmp_path, "").settings.your_name == "Ann"  # the system's
    assert workspace_with(tmp_path, '[you]\nname = "Ada"\n').settings.your_name == "Ada"


# ----- a project that does not use the system workspace -----------------------------------

# What a manifest says to turn the system workspace off for its project.
SYSTEM_OFF = "[system]\nsystem_workspace = false\n"

# A system settings file with something in every table; its model is LOCAL_MODEL.
FULL_SYSTEM = '[you]\nname = "Ann"\n[agents]\nmodel = "local"\nmax_steps = 40\n'


def test_a_project_uses_the_system_workspace_unless_it_says_otherwise(tmp_path: Path) -> None:
    assert workspace_with(tmp_path, "").uses_system
    assert workspace_with(tmp_path, "[system]\nsystem_workspace = true\n").uses_system
    assert not workspace_with(tmp_path, SYSTEM_OFF).uses_system


def test_with_the_system_workspace_off_nothing_of_it_is_read(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, FULL_SYSTEM, models=LOCAL_MODEL)

    settings = workspace_with(tmp_path, SYSTEM_OFF).settings

    # Everything is as if there were no system settings file at all.
    assert settings.your_name is None
    # The built-in models, not the system's "local".
    assert list(settings.models) == ["claude", "claude-code", "codex"]
    assert settings.agents.max_steps == 24
    assert set(settings.origins.values()) == {BUILT_IN}


def test_such_a_project_keeps_everything_in_its_own_manifest(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, FULL_SYSTEM, models=LOCAL_MODEL)

    workspace = workspace_with(
        tmp_path,
        SYSTEM_OFF + '[you]\nname = "Ada"\n[agents]\nmax_steps = 10\n',
        models='[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n',
    )

    settings = workspace.settings
    assert settings.your_name == "Ada"
    assert workspace.model()[0] == "claude"
    assert settings.agents.max_steps == 10
    assert SYSTEM not in settings.origins.values()


def test_a_mistake_in_the_system_file_does_not_stop_such_a_project(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, "[agents\n")  # not valid TOML

    # The file is not even opened.
    assert workspace_with(tmp_path, SYSTEM_OFF).settings.agents.max_steps == 24


def test_such_a_project_cannot_name_a_model_of_the_system(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, "", models=LOCAL_MODEL)

    with pytest.raises(ManifestError) as caught:
        workspace_with(tmp_path, SYSTEM_OFF + '[agents]\nmodel = "local"\n')

    assert "this project does not use the system workspace" in str(caught.value)
    with pytest.raises(ManifestError, match="no model named 'local'"):
        workspace_with(tmp_path, SYSTEM_OFF).model("local")


def test_the_switch_takes_only_its_own_key(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match=r"system\.workspace"):
        workspace_with(tmp_path, "[system]\nworkspace = false\n")  # not the key's name


def test_the_starter_manifest_explains_the_switch(tmp_path: Path) -> None:
    create_manifest(tmp_path)

    text = manifest_path(tmp_path).read_text(encoding="utf-8")

    assert "# [system]\n# system_workspace = false\n" in text
    assert Workspace.load(tmp_path).uses_system  # as written, it sets nothing


def test_decisions_carry_the_manifests_name_in_such_a_project(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, '[you]\nname = "Ann"\n')
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        SYSTEM_OFF + '[you]\nname = "Ada"\n[ontologies.library]\nsource = "library.ttl"\n',
    )
    project = ["--project", str(tmp_path)]
    proposed = runner.invoke(
        app, ["propose", "add", "library", "-", *project], input=":Essay a owl:Class .\n"
    )
    proposal_id = proposed.output.split()[1]  # the output starts with "Proposal p-..."

    runner.invoke(app, ["proposal", "accept", proposal_id, *project])

    shown = runner.invoke(app, ["proposal", "show", proposal_id, *project]).output
    assert "Accepted by Ada" in shown


# ----- on the command line ------------------------------------------------------------


def test_a_command_reports_a_mistake_in_the_system_file(tmp_path: Path, system_home: Path) -> None:
    write_manifest(tmp_path, "")
    write_system_config(system_home, "[agents]\nmax_steps = 0\n")

    result = runner.invoke(app, ["status", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "config.toml is not valid" in result.output
    assert "agents.max_steps" in result.output


def test_a_command_reports_a_system_file_in_another_encoding(
    tmp_path: Path, system_home: Path
) -> None:
    write_manifest(tmp_path, "")
    (system_home / SYSTEM_CONFIG_NAME).write_bytes('[you]\nname = "Zoë"\n'.encode("latin-1"))

    result = runner.invoke(app, ["config", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "config.toml: it is not text in UTF-8" in result.output
