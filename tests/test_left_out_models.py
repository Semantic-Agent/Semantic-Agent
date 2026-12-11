"""Tests of a settings file in which the table of one model is wrong.

One mistake in one model's table must not stop the tool. The table is left
out when its file is read, the rest of the file counts, and only using that
model is refused, with what is wrong and where. A mistake anywhere else in
a settings file stops a command as ever.

The table that is wrong in most of these tests is the one that declared a
server of one's own until 11 December 2026: ``provider = "openai"`` with a
``base_url``. Whoever has such a table should still be able to start a chat.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, says
from semantic_agent.cli import app
from semantic_agent.settings import ModelConfig
from semantic_agent.system import SystemConfigError, load_system_config
from semantic_agent.tools import default_registry
from semantic_agent.workspace import ManifestError, Workspace, manifest_path, write_manifest

runner = CliRunner()

# A server of one's own, declared in the form that is refused.
OLD_FORM = (
    '[models.local]\nprovider = "openai"\nmodel = "qwen"\nbase_url = "http://localhost:8000/v1"\n'
)
# Why it is refused: the sentence of the check, as it is said everywhere.
WHY = (
    'provider = "openai" is OpenAI itself and takes no base_url; for a server at an address '
    'of its own, write provider = "openai-compatible"'
)
# A table that is right.
CLAUDE = '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'

LIBRARY_TTL = (
    "@prefix : <http://example.org/lib#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    ":Book a owl:Class .\n"
)


def system_file(system_home: Path, text: str) -> Path:
    """Write the system settings file, and return its path."""

    path = system_home / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def project_in(folder: Path, models: str = "") -> Path:
    """Make a project with one small ontology, and these model tables in its manifest."""

    (folder / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(folder, '[ontologies.library]\nsource = "library.ttl"\n\n' + models)
    return folder


class Person:
    """Stands in for the terminal: keeps what is shown."""

    def __init__(self) -> None:
        self.shown: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, _question: str) -> str:
        return ""


def chat_in(project: Path, person: Person, model: ScriptedProvider) -> ChatSession:
    return ChatSession(
        Workspace.load(project),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
    )


# ---------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------


def test_a_wrong_table_is_left_out_and_the_rest_of_the_file_counts(
    tmp_path: Path, system_home: Path
) -> None:
    path = system_file(system_home, OLD_FORM + "\n" + CLAUDE + '\n[you]\nname = "Ann"\n')
    project = project_in(tmp_path)

    settings = Workspace.load(project).settings

    # The good table and the rest of the file are there...
    assert settings.models["claude"].provider == "anthropic"
    assert settings.your_name == "Ann"
    # ...the wrong one is not among the models, and is remembered with what is wrong.
    assert "local" not in settings.models
    assert settings.left_out["local"].said == f"[models.local] in {path}: {WHY}"


def test_using_a_model_that_is_left_out_is_refused_with_what_is_wrong(
    tmp_path: Path, system_home: Path
) -> None:
    path = system_file(system_home, OLD_FORM + "\n" + CLAUDE)
    workspace = Workspace.load(project_in(tmp_path))

    with pytest.raises(ManifestError) as refused:
        workspace.model("local")

    assert str(refused.value) == (
        f"the model 'local' cannot be used: [models.local] in {path}: {WHY}"
    )
    # A model that is right is used as ever.
    assert workspace.model("claude")[0] == "claude"


def test_the_model_agents_are_to_use_may_be_one_that_is_left_out(
    tmp_path: Path, system_home: Path
) -> None:
    # The file names the model for agents. It still loads: what is wrong is
    # said about the table, and only when the model is asked for.
    system_file(system_home, OLD_FORM + '\n[agents]\nmodel = "local"\n')
    workspace = Workspace.load(project_in(tmp_path))

    assert workspace.usual_model_name() == "local"
    with pytest.raises(ManifestError, match="the model 'local' cannot be used"):
        workspace.model()


def test_no_other_model_is_taken_in_the_place_of_the_only_one_declared(
    tmp_path: Path, system_home: Path
) -> None:
    system_file(system_home, OLD_FORM)
    workspace = Workspace.load(project_in(tmp_path))

    # Claude is put in when no file declares a model. Here a file does.
    assert sorted(workspace.settings.models) == ["claude-code", "codex"]  # the two built in
    assert workspace.usual_model_name() is None
    with pytest.raises(ManifestError, match=r"Left out: \[models\.local\] in "):
        workspace.model()


def test_a_wrong_table_of_the_project_hides_a_good_one_of_the_system(
    tmp_path: Path, system_home: Path
) -> None:
    system_file(
        system_home,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )
    project = project_in(tmp_path, OLD_FORM)

    settings = Workspace.load(project).settings

    # The project's table wins, as always, and it is wrong.
    assert "local" not in settings.models
    assert settings.left_out["local"].file == str(manifest_path(project))


def test_a_good_table_of_the_project_is_used_though_the_systems_is_wrong(
    tmp_path: Path, system_home: Path
) -> None:
    system_file(system_home, OLD_FORM)
    project = project_in(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )

    settings = Workspace.load(project).settings

    assert settings.models["local"].provider == "openai-compatible"
    assert settings.left_out == {}


def test_a_mistake_outside_a_models_table_stops_the_tool_as_ever(
    tmp_path: Path, system_home: Path
) -> None:
    system_file(system_home, OLD_FORM + "\n[agents]\nmax_steps = 0\n")

    with pytest.raises(SystemConfigError, match=r"agents\.max_steps"):
        load_system_config()


def test_the_strict_check_of_a_table_takes_no_wrong_one() -> None:
    # The classes themselves are as strict as ever; only reading a file is not.
    with pytest.raises(ValueError, match="takes no base_url"):
        ModelConfig(provider="openai", model="qwen", base_url="http://localhost:8000/v1")


# ---------------------------------------------------------------------------
# A chat
# ---------------------------------------------------------------------------


def test_a_chat_starts_without_a_model_when_the_usual_one_is_left_out(
    tmp_path: Path, system_home: Path
) -> None:
    path = system_file(system_home, OLD_FORM + '\n[agents]\nmodel = "local"\n')
    person = Person()
    model = ScriptedProvider([says("Hello.")])

    chat = chat_in(project_in(tmp_path), person, model)

    assert chat.model_name is None  # no other model was taken in its place
    assert chat.left_out_lines() == [f"Left out: [models.local] in {path}: {WHY}"]

    # Naming the model says what is wrong, and the chat goes on.
    chat.handle("/model local")
    assert person.shown[-1] == (
        f"Error: the model 'local' cannot be used: [models.local] in {path}: {WHY}"
    )
    # The list of models says it as well.
    chat.handle("/model")
    assert f"Left out: [models.local] in {path}: {WHY}" in person.shown
    # Nothing was sent to any model.
    assert model.sent == []


def test_the_terminals_chat_says_which_table_is_left_out(tmp_path: Path, system_home: Path) -> None:
    path = system_file(system_home, OLD_FORM + '\n[agents]\nmodel = "local"\n')
    project = project_in(tmp_path)

    result = runner.invoke(app, ["chat", "--plain", "--project", str(project)], input="/quit\n")

    assert result.exit_code == 0, result.output
    assert "Semantic Agent chat · No model is chosen yet. Choose one with /model NAME: " in (
        result.output
    )
    # (The terminal may break a long line; the words are looked for without the breaks.)
    said = " ".join(result.output.split())
    assert f"Left out: [models.local] in {path}: {WHY}" in said


def test_a_chat_for_which_a_left_out_model_is_named_does_not_start(
    tmp_path: Path, system_home: Path
) -> None:
    system_file(system_home, OLD_FORM + "\n" + CLAUDE)
    project = project_in(tmp_path)

    result = runner.invoke(
        app, ["chat", "--plain", "--model", "local", "--project", str(project)], input="/quit\n"
    )

    assert result.exit_code == 1
    assert "the model 'local' cannot be used: [models.local] in " in " ".join(result.output.split())


# ---------------------------------------------------------------------------
# The -p mode, and the commands that change a settings file
# ---------------------------------------------------------------------------


def test_the_p_mode_stops_when_its_model_is_left_out(tmp_path: Path, system_home: Path) -> None:
    system_file(system_home, OLD_FORM + '\n[agents]\nmodel = "local"\n')
    project = project_in(tmp_path)

    result = runner.invoke(app, ["-p", "Look.", "--project", str(project)])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "the model 'local' cannot be used: [models.local] in " in " ".join(result.stderr.split())


def test_the_p_mode_says_why_there_is_no_model_when_the_only_one_is_left_out(
    tmp_path: Path, system_home: Path
) -> None:
    path = system_file(system_home, OLD_FORM)
    project = project_in(tmp_path)

    result = runner.invoke(app, ["-p", "Look.", "--project", str(project)])

    assert result.exit_code == 1
    said = " ".join(result.stderr.split())
    assert "no model that can be used is declared. Name one with --model NAME: " in said
    assert f"Left out: [models.local] in {path}: {WHY}" in said


@pytest.mark.parametrize("agents", ['\n[agents]\nmodel = "local"\n', ""])
def test_the_debug_log_says_that_the_usual_model_is_left_out(
    tmp_path: Path, system_home: Path, agents: str
) -> None:
    # The model for agents is named in the file, or it is the only one declared.
    path = system_file(system_home, OLD_FORM + agents)
    project = project_in(tmp_path)

    for level in ("--debug", "--debug-all"):
        result = runner.invoke(app, [level, "config", "--project", str(project)])
        assert result.exit_code == 0, result.output

    logs = sorted((project / ".semantic-space" / "cache" / "logs").glob("*.log"))
    short, detailed = (log_file.read_text(encoding="utf-8") for log_file in logs)
    # The less detailed log: the table that was left out, and what follows for the model.
    assert f"left out, and not to be used: [models.local] in {path}: {WHY}" in short
    if agents:
        assert "usual model: local, which cannot be used: its table was left out" in short
    else:
        assert "no usual model: the only one declared was left out (local)" in short
    # The detailed log lists every setting; the model stands there as left out.
    assert f"models.local = left out  ({path})" in detailed


def test_an_ontology_is_added_to_a_project_whose_manifest_holds_a_wrong_table(
    tmp_path: Path,
) -> None:
    project = project_in(tmp_path, OLD_FORM)
    (project / "more.ttl").write_text(LIBRARY_TTL, encoding="utf-8")

    result = runner.invoke(app, ["add", str(project / "more.ttl"), "--project", str(project)])

    assert result.exit_code == 0, result.output
    text = manifest_path(project).read_text(encoding="utf-8")
    assert "[ontologies.more]" in text
    # The wrong table is still in the file, as the person wrote it.
    assert OLD_FORM in text


def test_save_writes_the_system_file_and_leaves_a_wrong_table_in_it(
    tmp_path: Path, system_home: Path
) -> None:
    path = system_file(system_home, OLD_FORM)
    person = Person()
    # The project declares the model the chat uses.
    chat = chat_in(project_in(tmp_path, CLAUDE), person, ScriptedProvider([]))

    chat.handle("/save")

    assert any(line.startswith(f"Saved to {path}") for line in person.shown), person.shown
    text = path.read_text(encoding="utf-8")
    assert OLD_FORM in text  # as it was written
    assert 'model = "claude"' in text  # what /save set
