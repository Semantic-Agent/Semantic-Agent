"""Tests for the system workspace's settings, and how a workspace's manifest goes on top.

Every test runs with an empty system workspace of its own (the ``system_home``
fixture in ``conftest.py``), so nothing here reads or writes ``~/.semantic-agent/``.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.settings import BUILT_IN, PROJECT, SYSTEM
from semantic_agent.system import (
    HOME_VARIABLE,
    SYSTEM_CONFIG_NAME,
    SystemConfig,
    SystemConfigError,
    load_system_config,
    system_config_path,
    system_dir,
)
from semantic_agent.workspace import MANIFEST_NAME, ManifestError, Workspace

runner = CliRunner()

# A model on a local server, as the system settings file would declare it.
LOCAL_MODEL = (
    '[models.local]\nprovider = "openai"\nmodel = "qwen"\nbase_url = "http://localhost:8000/v1"\n'
)


def write_system_config(system_home: Path, text: str) -> None:
    """Write ``text`` as the system settings file."""

    (system_home / SYSTEM_CONFIG_NAME).write_text(text, encoding="utf-8")


def workspace_with(root: Path, manifest_text: str) -> Workspace:
    """Make ``root`` a workspace with this manifest, and load it."""

    (root / MANIFEST_NAME).write_text(manifest_text, encoding="utf-8")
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
        system_home, '[you]\nname = "Ann"\n' + LOCAL_MODEL + "[agents]\nmax_steps = 40\n"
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


def test_the_system_file_names_only_its_own_models(system_home: Path) -> None:
    # Every workspace reads this file, so it cannot count on a workspace's models.
    write_system_config(system_home, '[agents]\nmodel = "local"\n')

    with pytest.raises(SystemConfigError, match=r"no \[models.local\] is declared"):
        load_system_config()


# ----- the manifest on top of the system's settings ------------------------------------


def test_a_system_model_can_be_used_in_any_workspace(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, LOCAL_MODEL)
    workspace = workspace_with(tmp_path, "")  # the manifest declares no model

    name, config = workspace.model()

    assert name == "local"
    assert config.base_url == "http://localhost:8000/v1"
    assert workspace.settings.origins["models.local"] == SYSTEM


def test_both_files_can_declare_models(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, LOCAL_MODEL + '[agents]\nmodel = "local"\n')
    workspace = workspace_with(
        tmp_path, '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    )

    assert sorted(workspace.settings.models) == ["claude", "local"]
    assert workspace.model()[0] == "local"  # the system's [agents] says so
    assert workspace.model("claude")[0] == "claude"
    assert workspace.settings.origins["models.claude"] == PROJECT


def test_a_workspace_model_replaces_a_system_model_of_the_same_name(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, LOCAL_MODEL)
    workspace = workspace_with(
        tmp_path,
        '[models.local]\nprovider = "openai"\nmodel = "llama"\nbase_url = "http://gpu:8000/v1"\n',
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

    assert list(settings.models) == ["claude"]
    assert settings.agents.max_steps == 24
    assert set(settings.origins.values()) == {BUILT_IN}


def test_a_manifest_may_name_a_system_model(tmp_path: Path, system_home: Path) -> None:
    write_system_config(system_home, LOCAL_MODEL)

    workspace = workspace_with(tmp_path, '[agents]\nmodel = "local"\n')

    assert workspace.model()[0] == "local"


def test_a_manifest_naming_an_unknown_model_says_where_models_are_declared(
    tmp_path: Path, system_home: Path
) -> None:
    write_system_config(system_home, LOCAL_MODEL)

    with pytest.raises(ManifestError) as caught:
        workspace_with(tmp_path, '[agents]\nmodel = "gpt"\n')

    message = str(caught.value)
    assert "agents.model is 'gpt'" in message
    assert str(system_config_path()) in message
    assert "(declared: local)" in message


# ----- on the command line ------------------------------------------------------------


def test_a_command_reports_a_mistake_in_the_system_file(tmp_path: Path, system_home: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_text("", encoding="utf-8")
    write_system_config(system_home, "[agents]\nmax_steps = 0\n")

    result = runner.invoke(app, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "config.toml is not valid" in result.output
    assert "agents.max_steps" in result.output
