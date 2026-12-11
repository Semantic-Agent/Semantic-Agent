"""Tests for ``semantic-agent config``: the settings in use, and where each comes from.

Every test runs with an empty system workspace of its own (the ``system_home``
fixture in ``conftest.py``).
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.system import load_system_config, system_config_path
from semantic_agent.workspace import manifest_path, write_manifest

runner = CliRunner()


def config_of(folder: Path, *options: str) -> str:
    """Run ``semantic-agent config`` in a folder and return what it printed."""

    result = runner.invoke(app, ["config", *options, "--project", str(folder)])
    assert result.exit_code == 0, result.output
    return result.output


def line_about(output: str, name: str) -> list[str]:
    """Return the words of the line that starts with the setting ``name``."""

    for line in output.splitlines():
        words = line.split()
        if words and words[0] == name:
            return words
    raise AssertionError(f"no line about {name} in:\n{output}")


def test_without_any_file_everything_is_built_in(tmp_path: Path) -> None:
    output = config_of(tmp_path)  # an empty folder: not a workspace

    assert (
        f"  system   {system_config_path()}  (not there yet; 'config --create' makes it)" in output
    )
    assert f"  project  none: {tmp_path.resolve()} is not in a project" in output
    assert line_about(output, "claude")[-2:] == ["built", "in"]
    assert "not set (claude is used)" in output
    assert line_about(output, "max_steps")[1:] == ["24", "built", "in"]


def test_each_setting_says_which_file_it_comes_from(tmp_path: Path, system_home: Path) -> None:
    (system_home / "config.toml").write_text(
        '[you]\nname = "Ann"\n'
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
        '[agents]\nmodel = "local"\nmax_steps = 40\n',
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        "[agents]\nmax_steps = 10\n",
    )

    output = config_of(tmp_path)

    assert f"  system   {system_config_path()}\n" in output
    assert f"  project  {manifest_path(tmp_path).resolve()}\n" in output
    assert line_about(output, "name") == ["name", "Ann", "system"]
    assert line_about(output, "local")[-1] == "system"
    assert line_about(output, "claude")[-1] == "project"
    assert line_about(output, "model") == ["model", "local", "system"]
    assert line_about(output, "max_steps") == ["max_steps", "10", "project"]
    assert line_about(output, "max_seconds") == ["max_seconds", "600", "built", "in"]


def test_config_says_under_each_model_whether_what_it_needs_is_there(
    tmp_path: Path, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One model of each kind. Of the keys, one is in the shell and the others are not.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKE-0123456789")
    monkeypatch.setattr(
        "semantic_agent.agents.program_provider.find_program",
        lambda name: "/usr/bin/codex" if name == "codex" else None,
    )
    write_manifest(
        tmp_path,
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n\n'
        '[models.openai]\nprovider = "openai"\nmodel = "gpt-thinker"\n\n'
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n\n'
        '[models.gateway]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://gateway.example.org/v1"\napi_key_env = "MY_GATEWAY_KEY"\n\n'
        '[models.chatgpt]\nprovider = "chatgpt"\nmodel = "gpt-plan"\n\n'
        '[agents]\nmodel = "claude"\n',
    )

    lines = config_of(tmp_path).splitlines()

    def under(model: str) -> str:
        """Return the line that stands under the row of ``model``, without its indent."""

        row = next(i for i, line in enumerate(lines) if line.split()[:1] == [model])
        return lines[row + 1].strip()

    assert under("claude") == "key: ANTHROPIC_API_KEY is not set in this shell"
    assert under("openai") == "key: OPENAI_API_KEY is set"
    assert under("local") == "key: none is sent"
    assert under("gateway") == "key: MY_GATEWAY_KEY is not set in this shell"
    assert under("chatgpt") == "sign-in: not signed in"
    assert under("codex") == "program: found"
    assert under("claude-code") == "program: not found on this machine"
    # The name of a variable is said, and never what it holds.
    assert "sk-FAKE-0123456789" not in "\n".join(lines)


def test_what_a_model_needs_is_listed_in_the_detailed_log_without_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKE-0123456789")
    write_manifest(tmp_path, '[models.openai]\nprovider = "openai"\nmodel = "gpt-thinker"\n')

    result = runner.invoke(app, ["--debug-all", "config", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    (log_file,) = (tmp_path / ".semantic-space" / "cache" / "logs").glob("*.log")
    text = log_file.read_text(encoding="utf-8")
    assert "what the model 'openai' needs: key: OPENAI_API_KEY is set" in text
    assert "sk-FAKE-0123456789" not in text


def test_config_finds_the_project_you_are_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(tmp_path, "[agents]\nmax_steps = 10\n")
    inside = tmp_path / "records"
    inside.mkdir()
    monkeypatch.chdir(inside)  # run the command from a folder inside the project

    result = runner.invoke(app, ["config"])

    assert f"  project  {manifest_path(tmp_path).resolve()}\n" in result.output
    assert line_about(result.output, "max_steps") == ["max_steps", "10", "project"]


def test_config_says_when_the_system_workspace_is_turned_off(
    tmp_path: Path, system_home: Path
) -> None:
    (system_home / "config.toml").write_text(
        '[you]\nname = "Ann"\n[agents]\nmax_steps = 40\n', encoding="utf-8"
    )
    write_manifest(tmp_path, '[system]\nsystem_workspace = false\n[you]\nname = "Ada"\n')

    output = config_of(tmp_path)

    assert "  system   turned off for this project (system_workspace = false)" in output
    assert line_about(output, "name") == ["name", "Ada", "project"]
    assert line_about(output, "max_steps") == [
        "max_steps",
        "24",
        "built",
        "in",
    ]  # not the system's 40


def test_with_several_models_and_none_chosen_it_says_what_to_do(tmp_path: Path) -> None:
    write_manifest(
        tmp_path,
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n',
    )

    assert "not set (choose with --model)" in config_of(tmp_path)


def test_create_writes_a_starter_file_once(tmp_path: Path) -> None:
    output = config_of(tmp_path, "--create")

    assert f"Created {system_config_path()}" in output
    text = system_config_path().read_text(encoding="utf-8")
    assert "# [models.local]" in text  # it explains what can be set
    assert load_system_config().models == {}  # and sets nothing
    # A model at OpenAI and a server of one's own are two providers.
    assert '# provider = "openai"                     # OpenAI itself' in text
    assert '# provider = "openai-compatible"          # a server of your own' in text

    # A second time, the file is left alone.
    system_config_path().write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    again = runner.invoke(app, ["config", "--create", "--project", str(tmp_path)])
    assert again.exit_code == 1
    assert "already exists" in again.output
    assert load_system_config().you.name == "Ann"


def test_a_mistake_in_a_settings_file_is_reported(tmp_path: Path, system_home: Path) -> None:
    (system_home / "config.toml").write_text("[agents]\nmax_steps = 0\n", encoding="utf-8")

    result = runner.invoke(app, ["config", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "config.toml is not valid" in result.output


def test_a_password_in_a_base_url_is_hidden(tmp_path: Path, system_home: Path) -> None:
    (system_home / "config.toml").write_text(
        '[models.gateway]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "https://ann:PASSWORD123@gateway.example.org/v1"\n',
        encoding="utf-8",
    )
    write_manifest(tmp_path, "")

    shown = runner.invoke(app, ["--debug-all", "config", "--project", str(tmp_path)])

    # Where requests go is still said, with the password left out...
    assert shown.exit_code == 0, shown.output
    assert "qwen, at https://ann:***@gateway.example.org/v1" in shown.output
    assert "PASSWORD123" not in shown.output
    # ...and the debug log, which lists every setting in use, has no password either.
    [log_file] = (tmp_path / ".semantic-space" / "cache" / "logs").glob("*.log")
    log_text = log_file.read_text(encoding="utf-8")
    assert "models.gateway = qwen, at https://ann:***@gateway.example.org/v1" in log_text
    assert "PASSWORD123" not in log_text


def test_an_address_that_cannot_be_taken_apart_does_not_stop_the_command(
    tmp_path: Path, system_home: Path
) -> None:
    # The bracket of the address is never closed: no host can be read from it.
    (system_home / "config.toml").write_text(
        '[models.gateway]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://ann:PASSWORD123@[::1/v1"\n',
        encoding="utf-8",
    )
    write_manifest(tmp_path, "")

    shown = runner.invoke(app, ["config", "--project", str(tmp_path)])

    # The command still lists the model. What it cannot take apart it does not
    # show at all, because the password cannot be told from the rest.
    assert shown.exit_code == 0, shown.output
    assert "qwen, at (an address that cannot be read)" in shown.output
    assert "PASSWORD123" not in shown.output


def test_a_key_pasted_as_the_name_of_its_variable_is_refused_and_not_repeated(
    tmp_path: Path, system_home: Path
) -> None:
    (system_home / "config.toml").write_text(
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\napi_key_env = "sk-FAKE-0123456789"\n',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["config", "--project", str(tmp_path)])

    # The table is left out, and the listing says what is wrong with it. The
    # other settings are shown as ever.
    assert result.exit_code == 0, result.output
    assert f"Left out: [models.local] in {system_home / 'config.toml'}: api_key_env: " in (
        result.output
    )
    assert "the name of an environment variable" in result.output
    assert "sk-FAKE-0123456789" not in result.output
