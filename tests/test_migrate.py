"""Tests for ``semantic-agent migrate``: a workspace of the earlier layout is moved into place.

In the earlier layout the manifest and everything the tool recorded sat among
the user's files. ``old_workspace`` below builds such a folder by hand.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.blocks import BlockStore
from semantic_agent.cli import app
from semantic_agent.endpoints import driver_for
from semantic_agent.endpoints.oxigraph import OxigraphDriver
from semantic_agent.migrate import MigrationError, carry_out, plan_migration
from semantic_agent.ontology import load_graph
from semantic_agent.workspace import (
    ManagedEndpointConfig,
    ManifestError,
    Workspace,
    write_manifest,
)

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
:Book a owl:Class .
"""

# One accepted change, as the earlier layout kept it: beside the ontology's file.
OVERLAY_TTL = "<http://example.org/lib#Novel> a <http://www.w3.org/2002/07/owl#Class> .\n"


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` (and its folder) containing ``text``; return the path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def old_workspace(tmp_path: Path) -> Path:
    """A folder in the earlier layout: one ontology, one accepted change, some records."""

    write(tmp_path / "semantic-agent.toml", '[ontologies.library]\nsource = "library.ttl"\n')
    write(tmp_path / "library.ttl", LIBRARY_TTL)
    write(tmp_path / "library.accepted.ttl", OVERLAY_TTL)
    write(tmp_path / "blocks" / "b-0000000001.json", "{}")
    write(tmp_path / "proposals" / "p-0000000001.json", "{}")
    write(tmp_path / "history" / "changes.jsonl", "")
    write(tmp_path / "runs" / "r-0000000001.json", "{}")
    write(tmp_path / ".semantic-agent" / "chat-history", "hello\n")
    write(tmp_path / "NOTES.md", "Answer in Chinese.\n")
    write(tmp_path / "my-notes.txt", "mine\n")  # a file of the user's own
    return tmp_path


def names_in(folder: Path) -> list[str]:
    """Return the names of everything directly in ``folder``, in order."""

    return sorted(entry.name for entry in folder.iterdir())


# ----- the plan ---------------------------------------------------------------------------


def test_the_plan_lists_every_piece_and_changes_nothing(old_workspace: Path) -> None:
    before = names_in(old_workspace)

    migration = plan_migration(old_workspace)

    space = old_workspace / ".semantic-space"
    planned = {
        (move.source.relative_to(old_workspace), move.target.relative_to(old_workspace))
        for move in migration.moves
    }
    assert planned == {
        (Path("semantic-agent.toml"), Path(".semantic-space/config.toml")),
        (Path("blocks"), Path(".semantic-space/blocks")),
        (Path("proposals"), Path(".semantic-space/proposals")),
        (Path("history"), Path(".semantic-space/history")),
        (Path("runs"), Path(".semantic-space/runs")),
        (Path("library.accepted.ttl"), Path(".semantic-space/ontologies/library/accepted.ttl")),
        (Path("library.ttl"), Path(".semantic-space/ontologies/library/base.ttl")),  # a copy
        (Path(".semantic-agent"), Path(".semantic-space/cache")),
        (Path("NOTES.md"), Path("AGENTS.md")),
    }
    assert migration.running == ()
    assert names_in(old_workspace) == before
    assert not space.exists()


def test_only_the_earlier_layout_can_be_migrated(tmp_path: Path) -> None:
    with pytest.raises(MigrationError, match=r"has no semantic-agent\.toml"):
        plan_migration(tmp_path)

    write_manifest(tmp_path, "")
    with pytest.raises(MigrationError, match="is a project already"):
        plan_migration(tmp_path)


def test_a_mistake_in_the_earlier_manifest_is_reported(tmp_path: Path) -> None:
    write(tmp_path / "semantic-agent.toml", "[ontologies.library]\nsorce = 1\n")

    with pytest.raises(ManifestError, match=r"semantic-agent\.toml is not valid"):
        plan_migration(tmp_path)


def test_nothing_is_written_over(old_workspace: Path) -> None:
    # Something of the user's sits where a piece should go.
    in_the_way = write(old_workspace / ".semantic-space" / "blocks" / "mine.txt", "mine\n")

    with pytest.raises(MigrationError, match="exists already"):
        plan_migration(old_workspace)

    assert in_the_way.read_text(encoding="utf-8") == "mine\n"
    assert (old_workspace / "blocks" / "b-0000000001.json").is_file()  # nothing was moved


def test_an_agents_file_of_yours_is_kept(old_workspace: Path) -> None:
    write(old_workspace / "AGENTS.md", "Mine.\n")

    carry_out(plan_migration(old_workspace))

    assert (old_workspace / "AGENTS.md").read_text(encoding="utf-8") == "Mine.\n"
    assert (old_workspace / "NOTES.md").is_file()  # left alone


# ----- carrying it out ------------------------------------------------------------------


def test_migrating_moves_the_tools_files_and_leaves_yours(old_workspace: Path) -> None:
    # What the ontology is before: the original plus its accepted change.
    _graph, fingerprint_before = load_graph(
        old_workspace / "library.ttl", old_workspace / "library.accepted.ttl"
    )

    carry_out(plan_migration(old_workspace))

    # Your folder holds your files, the notes under their new name, and the hidden workspace.
    assert names_in(old_workspace) == [
        ".semantic-space",
        "AGENTS.md",
        "library.ttl",
        "my-notes.txt",
    ]
    assert names_in(old_workspace / ".semantic-space") == [
        ".gitignore",
        "blocks",
        "cache",
        "config.toml",
        "history",
        "ontologies",
        "proposals",
        "runs",
    ]
    # It loads as a project, and the ontology is exactly what it was.
    workspace = Workspace.load(old_workspace)
    graph, fingerprint = workspace.load_graph("library")
    assert fingerprint == fingerprint_before
    assert len(graph) == 2  # Book, and Novel from the accepted change
    # The tool now works from its own copy of your file.
    assert workspace.ontology_source("library") == workspace.ontology_base("library")
    assert workspace.ontology_base("library").read_text(encoding="utf-8") == LIBRARY_TTL
    assert (workspace.cache_dir / "chat-history").read_text(encoding="utf-8") == "hello\n"
    assert (workspace.blocks_dir / "b-0000000001.json").is_file()


def test_an_ontology_file_declared_twice_gives_each_name_its_changes(tmp_path: Path) -> None:
    # Two names for one file: in the earlier layout they shared one overlay.
    write(
        tmp_path / "semantic-agent.toml",
        '[ontologies.library]\nsource = "library.ttl"\n'
        '[ontologies.archive]\nsource = "library.ttl"\n',
    )
    write(tmp_path / "library.ttl", LIBRARY_TTL)
    write(tmp_path / "library.accepted.ttl", OVERLAY_TTL)

    carry_out(plan_migration(tmp_path))

    workspace = Workspace.load(tmp_path)
    assert workspace.ontology_overlay("library").read_text(encoding="utf-8") == OVERLAY_TTL
    assert workspace.ontology_overlay("archive").read_text(encoding="utf-8") == OVERLAY_TTL
    assert not (tmp_path / "library.accepted.ttl").exists()


def test_real_records_survive_the_move(tmp_path: Path) -> None:
    # Make a project, take a block, then put its files where the earlier layout had them.
    write(tmp_path / "library.ttl", LIBRARY_TTL)
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    taken = runner.invoke(
        app, ["block", "get", "library", "--about", "Book", "--project", str(tmp_path)]
    )
    assert taken.exit_code == 0
    space = tmp_path / ".semantic-space"
    (space / "config.toml").rename(tmp_path / "semantic-agent.toml")
    (space / "blocks").rename(tmp_path / "blocks")
    space.rmdir()

    carry_out(plan_migration(tmp_path))

    blocks = BlockStore(Workspace.load(tmp_path).blocks_dir).all()
    assert [block.title for block in blocks] == ["About Book"]
    refreshed = runner.invoke(app, ["block", "refresh", blocks[0].id, "--project", str(tmp_path)])
    assert "(unchanged)" in refreshed.output


# ----- the command -----------------------------------------------------------------------


def test_the_command_shows_the_plan_and_asks(old_workspace: Path) -> None:
    declined = runner.invoke(app, ["migrate", "--project", str(old_workspace)], input="n\n")

    assert declined.exit_code == 0
    assert "semantic-agent.toml  ->  .semantic-space/config.toml" in declined.output
    assert "library.accepted.ttl  ->  .semantic-space/ontologies/library/accepted.ttl" in (
        declined.output
    )
    assert (
        "library.ttl  copy ->  .semantic-space/ontologies/library/base.ttl  "
        "(the tool's own copy; yours stays)"
    ) in declined.output
    assert "Your own files, the ontologies among them, stay where they are." in declined.output
    assert "Nothing was changed." in declined.output
    assert (old_workspace / "semantic-agent.toml").is_file()

    agreed = runner.invoke(app, ["migrate", "--project", str(old_workspace)], input="y\n")

    assert agreed.exit_code == 0
    assert f"Done. The project's workspace is {(old_workspace / '.semantic-space').resolve()}" in (
        agreed.output
    )
    assert runner.invoke(app, ["status", "--project", str(old_workspace)]).exit_code == 0


def test_the_command_works_in_the_current_folder_and_can_skip_the_question(
    old_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(old_workspace)

    result = runner.invoke(app, ["migrate", "--yes"])

    assert result.exit_code == 0
    assert "Go on?" not in result.output
    assert runner.invoke(app, ["status"]).exit_code == 0


def test_other_commands_point_to_migrate(
    old_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(old_workspace)

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 1
    assert "has the layout of an earlier version" in result.output
    assert "semantic-agent migrate" in result.output


def test_migrate_says_when_there_is_nothing_to_do(tmp_path: Path) -> None:
    result = runner.invoke(app, ["migrate", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "nothing to migrate" in result.output


# ----- a running endpoint ----------------------------------------------------------------


def test_a_running_endpoint_is_stopped_and_its_store_comes_along(
    tmp_path: Path, free_port: int, oxigraph_installed: None
) -> None:
    # A workspace of the earlier layout whose endpoint is running: the server
    # was started from the folder the earlier layout used.
    manifest = f'[endpoints.main]\nkind = "managed"\nport = {free_port}\n'
    write(tmp_path / "semantic-agent.toml", manifest)
    old_driver = OxigraphDriver(
        name="main",
        config=ManagedEndpointConfig(kind="managed", port=free_port),
        state_dir=tmp_path / ".semantic-agent" / "endpoints" / "main",
    )
    old_driver.start()
    try:
        migration = plan_migration(tmp_path)
        assert [running.name for running in migration.running] == ["main"]

        result = runner.invoke(app, ["migrate", "--yes", "--project", str(tmp_path)])

        assert "The endpoint 'main' is running and would be stopped first" in result.output
        migrated = driver_for(Workspace.load(tmp_path), "main")
        assert not migrated.status().running
        # The store came along, so the next "endpoint up" finds its data.
        assert (tmp_path / ".semantic-space" / "cache" / "endpoints" / "main" / "store").is_dir()
    finally:
        # If the test failed before the migration, the server is still
        # running where it was started: leave none behind.
        old_driver.stop()
