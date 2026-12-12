"""Tests of ``semantic-agent models`` and ``semantic-agent models init``.

``models`` lists the models and says whether each can be reached.
``models init`` writes a starter models file for one project, for the
person to change by hand; with ``--force`` it replaces the file that is
there. The system's models file is written by ``config --create`` and by
``init`` (see ``test_cli_config.py`` and the last tests here).
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.cli import app
from semantic_agent.models_file import DEFAULT_MODELS_FILE, models_file_beside
from semantic_agent.system import load_system_config, system_config_path, system_models_path
from semantic_agent.workspace import Workspace, create_manifest, manifest_path, write_manifest

runner = CliRunner()

# What "models init" says after its first line.
WHAT_TO_DO = (
    "Open it in an editor to change a model.\n"
    "A key is never written there: set ANTHROPIC_API_KEY or OPENAI_API_KEY in your shell.\n"
    "'semantic-agent models' shows whether each model can be reached.\n"
)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def test_models_lists_the_models_and_whether_each_can_be_reached(
    tmp_path: Path, system_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKE-0123456789")
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    path = system_home / "models.toml"
    path.write_text(
        '[models.openai]\nprovider = "openai"\nmodel = "gpt-thinker"\n\n'
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )

    # In a folder that is no project: the system's settings alone.
    result = runner.invoke(app, ["models", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert f"  system models   {path}" in lines
    # Each model, and under it whether what it needs is there.
    row = next(i for i, line in enumerate(lines) if line.split()[:1] == ["openai"])
    assert lines[row].split()[-1] == "system"
    assert lines[row + 1].strip() == "key: OPENAI_API_KEY is set"
    row = next(i for i, line in enumerate(lines) if line.split()[:1] == ["local"])
    assert lines[row + 1].strip() == "key: none is sent"
    # Only the models are listed, and the listing ends with how one is changed.
    assert "Models" in lines
    assert "You" not in lines and "Agents" not in lines
    assert lines[-1] == (
        "To add or change a model, edit a models file above by hand. "
        "'semantic-agent models init' writes one for a project."
    )
    assert "sk-FAKE-0123456789" not in result.output


def test_models_in_a_project_counts_both_files_and_says_what_is_left_out(
    tmp_path: Path, system_home: Path
) -> None:
    (system_home / "models.toml").write_text(
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n', encoding="utf-8"
    )
    # A table of the form that is refused: a server declared as OpenAI itself.
    write_manifest(tmp_path, "")
    project_models = write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )

    result = runner.invoke(app, ["models", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())  # the terminal may break a long line
    assert f"project models {project_models.resolve()}" in said
    assert "claude claude-opus-5-5, at Anthropic system" in said
    assert f"Left out: [models.local] in {project_models}: " in said


# ---------------------------------------------------------------------------
# models init
# ---------------------------------------------------------------------------


def test_models_init_writes_the_projects_models_file(tmp_path: Path, system_home: Path) -> None:
    create_manifest(tmp_path)
    path = models_file_beside(manifest_path(tmp_path))

    result = runner.invoke(app, ["models", "init", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert result.output == f"Created {path}\n" + WHAT_TO_DO
    assert path.read_text(encoding="utf-8") == DEFAULT_MODELS_FILE
    # Three models, each in force, and each the project's own.
    workspace = Workspace.load(tmp_path)
    assert sorted(workspace.config.models) == ["claude", "local", "openai"]
    assert workspace.settings.left_out == {}
    # Nothing was written for all your work: this was about the project.
    assert not system_config_path().exists()
    assert not system_models_path().exists()


def test_models_init_finds_the_project_you_are_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_manifest(tmp_path)
    inside = tmp_path / "records"
    inside.mkdir()
    monkeypatch.chdir(inside)  # run the command from a folder inside the project

    result = runner.invoke(app, ["models", "init"])

    assert result.exit_code == 0, result.output
    assert models_file_beside(manifest_path(tmp_path)).exists()


def test_models_init_leaves_a_file_that_is_there_and_says_how_to_replace_it(
    tmp_path: Path,
) -> None:
    create_manifest(tmp_path)
    mine = '# my models\n[models.mine]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    path = write_models_file(tmp_path, mine)

    result = runner.invoke(app, ["models", "init", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert (
        f"{path} already exists; open it in an editor to change it, or pass --force to replace it"
    ) in " ".join(result.output.split())
    assert path.read_text(encoding="utf-8") == mine


def test_models_init_with_force_replaces_the_file_whole(tmp_path: Path) -> None:
    create_manifest(tmp_path)
    manifest_before = manifest_path(tmp_path).read_text(encoding="utf-8")
    path = write_models_file(
        tmp_path, '# my models\n[models.mine]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    )

    result = runner.invoke(app, ["models", "init", "--force", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert result.output == f"Replaced {path}\n" + WHAT_TO_DO
    # Nothing of the old file is kept, and nothing else of the project is touched.
    assert path.read_text(encoding="utf-8") == DEFAULT_MODELS_FILE
    assert manifest_path(tmp_path).read_text(encoding="utf-8") == manifest_before


def two_projects(folder: Path) -> tuple[Path, Path, Path, Path]:
    """Make two projects, A and B, each with a models file of its own.

    Returns the two project folders and the two models files.
    """

    a, b = folder / "a", folder / "b"
    create_manifest(a)
    create_manifest(b)
    table = '\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    models_a = write_models_file(a, "# of A\n[models.mine-a]" + table)
    models_b = write_models_file(b, "# of B\n[models.mine-b]" + table)
    return a, b, models_a, models_b


@pytest.mark.parametrize("before_init", [True, False])
def test_models_init_writes_into_the_project_that_is_named_wherever_it_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before_init: bool
) -> None:
    a, b, models_a, models_b = two_projects(tmp_path)
    of_a = models_a.read_bytes()
    monkeypatch.chdir(a)  # the command is run from inside A, and names B

    if before_init:
        typed = ["models", "--project", str(b), "init", "--force"]
    else:
        typed = ["models", "init", "--force", "--project", str(b)]
    result = runner.invoke(app, typed)

    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"Replaced {models_b}\n")
    assert models_b.read_text(encoding="utf-8") == DEFAULT_MODELS_FILE
    # The project one is in was not named, and is as it was, to the byte.
    assert models_a.read_bytes() == of_a


def test_models_init_refuses_two_different_projects_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, models_a, models_b = two_projects(tmp_path)
    of_a, of_b = models_a.read_bytes(), models_b.read_bytes()
    monkeypatch.chdir(a)

    result = runner.invoke(
        app, ["models", "--project", str(a), "init", "--force", "--project", str(b)]
    )

    assert result.exit_code == 1
    assert (f"--project is given twice, with two folders: {a} and {b}. Give it once") in " ".join(
        result.output.split()
    )
    assert (models_a.read_bytes(), models_b.read_bytes()) == (of_a, of_b)

    # The same folder named twice is no contradiction.
    again = runner.invoke(
        app, ["models", "--project", str(b), "init", "--force", "--project", str(b)]
    )
    assert again.exit_code == 0, again.output
    assert models_a.read_bytes() == of_a


def test_models_init_with_force_replaces_a_file_that_cannot_be_read_as_toml(
    tmp_path: Path,
) -> None:
    create_manifest(tmp_path)
    path = write_models_file(tmp_path, "[models.local\n")  # the bracket is never closed

    # The project cannot be used as it is ...
    broken = runner.invoke(app, ["models", "--project", str(tmp_path)])
    assert broken.exit_code == 1
    assert "models.toml is not valid TOML" in broken.output

    # ... and the command that puts it right still runs.
    result = runner.invoke(app, ["models", "init", "--force", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert path.read_text(encoding="utf-8") == DEFAULT_MODELS_FILE


def test_models_init_refuses_a_folder_that_is_no_project(tmp_path: Path) -> None:
    result = runner.invoke(app, ["models", "init", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "is not a project: it has no manifest. Run 'semantic-agent init' in it first" in (
        " ".join(result.output.split())
    )
    assert not models_file_beside(manifest_path(tmp_path)).exists()


def test_the_debug_log_says_what_models_init_did_and_holds_nothing_of_the_file(
    tmp_path: Path, system_home: Path
) -> None:
    create_manifest(tmp_path)
    path = models_file_beside(manifest_path(tmp_path))
    project = ["--project", str(tmp_path)]

    runner.invoke(app, ["--debug", "models", "init", *project])  # written
    runner.invoke(app, ["--debug", "models", "init", *project])  # left alone
    runner.invoke(app, ["--debug", "models", "init", "--force", *project])  # replaced

    logs = sorted((system_home / "logs").glob("*.log"), key=lambda file: file.stat().st_mtime_ns)
    first, second, third = (file.read_text(encoding="utf-8") for file in logs)
    assert f"wrote a starter models file: {path}" in first
    assert f"the models file {path} is there already: nothing is written" in second
    assert f"replaced the models file {path} with the starter file" in third
    # One line for the file, between the line of the command and its end.
    # (The log of the run that was refused also says where it stopped.)
    assert len(first.splitlines()) == 3
    assert len(third.splitlines()) == 3
    for text in (first, second, third):
        # Nothing of what the file holds.
        assert "[models.claude]" not in text and "localhost" not in text


# ---------------------------------------------------------------------------
# The files that 'init' writes
# ---------------------------------------------------------------------------


def test_init_writes_the_projects_models_file_and_the_systems_two_files(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", "--project", str(tmp_path)])

    manifest = manifest_path(tmp_path)
    assert result.exit_code == 0, result.output
    assert result.output == (
        f"Created {manifest}\n"
        f"Created {models_file_beside(manifest)}\n"
        f"Created {system_models_path()}\n"
        f"Created {system_config_path()}\n"
        "Take an ontology file of yours into the project with: semantic-agent add FILE\n"
    )
    # A chat can start at once: three models, and Claude named as the usual one.
    workspace = Workspace.load(tmp_path)
    assert workspace.usual_model_name() == "claude"
    assert workspace.settings.origins["agents.model"] == "system"
    assert workspace.settings.origins["models.claude"] == "project"
    assert sorted(load_system_config().models) == ["claude", "local", "openai"]


def test_init_never_replaces_the_systems_files_or_a_models_file(
    tmp_path: Path, system_home: Path
) -> None:
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    mine = '[models.mine]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    (system_home / "models.toml").write_text(mine, encoding="utf-8")
    runner.invoke(app, ["init", "--project", str(tmp_path)])
    project_models = write_models_file(tmp_path, mine)

    # --force is about the manifest alone.
    result = runner.invoke(app, ["init", "--force", "--project", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert result.output.count("Created ") == 1  # the manifest
    assert project_models.read_text(encoding="utf-8") == mine
    assert (system_home / "models.toml").read_text(encoding="utf-8") == mine
    assert load_system_config().you.name == "Ann"


def test_the_debug_log_of_init_names_each_file_it_wrote(tmp_path: Path, system_home: Path) -> None:
    runner.invoke(app, ["--debug", "init", "--project", str(tmp_path)])

    (log_file,) = (system_home / "logs").glob("*.log")
    text = log_file.read_text(encoding="utf-8")
    manifest = manifest_path(tmp_path)
    assert f"wrote the manifest {manifest}" in text
    assert f"wrote a starter models file: {models_file_beside(manifest)}" in text
    assert f"wrote a starter models file: {system_models_path()}" in text
    assert f"wrote a starter system settings file: {system_config_path()}" in text
    assert "gpt-6-luna" not in text  # nothing of what a file holds


# ---------------------------------------------------------------------------
# In a chat
# ---------------------------------------------------------------------------


def test_in_a_chat_models_is_typed_after_a_slash_and_is_not_the_chats_own_model(
    tmp_path: Path, system_home: Path
) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(tmp_path)], input="/models\n/quit\n"
    )

    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    # The terminal command ran: its listing ends with how a model is changed.
    assert "'semantic-agent models init' writes one for a project." in said
    # The chat's own /model lists the models another way, and was not what ran.
    assert "Models (the one in use is marked with *):" not in said


@pytest.mark.parametrize("typed", ["/models init", "/models init --force"])
def test_models_init_cannot_be_run_inside_a_chat(tmp_path: Path, typed: str) -> None:
    write_manifest(tmp_path, "")
    mine = '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
    path = write_models_file(tmp_path, mine)

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(tmp_path)], input=f"{typed}\n/quit\n"
    )

    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())  # the terminal may break a long line
    assert (
        "Error: /models init cannot be run inside a chat: it could replace the models file "
        "of the project this chat is working on"
    ) in said
    # The models file the chat works with is as it was.
    assert path.read_text(encoding="utf-8") == mine
