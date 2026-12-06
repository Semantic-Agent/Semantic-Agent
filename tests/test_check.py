"""Tests for ``semantic-agent check``: do the files say what the records say?

The check carries every accepted proposal out again in memory and compares
the result with the removed list, the overlay and ``state.json``. It only
looks; nothing is changed.
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.blocks import BlockStore, Selector, fetch_block
from semantic_agent.check import check_ontology, replay
from semantic_agent.cli import app
from semantic_agent.ontology import read_removals
from semantic_agent.proposals import (
    accept_proposal,
    propose_add,
    propose_remove,
    read_change_log,
)
from semantic_agent.state import add_ontology
from semantic_agent.workspace import Workspace, create_manifest

runner = CliRunner()

NS = "http://example.org/lib#"
SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
:Pamphlet a owl:Class .
"""


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project with the library ontology added, and two accepted changes.

    The first change puts the class Essay in; the second takes Pamphlet out.
    """

    create_manifest(tmp_path)
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    workspace, _name = add_ontology(Workspace.load(tmp_path), tmp_path / "library.ttl")

    added = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept_proposal(workspace, added.id)

    graph, fingerprint = workspace.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(workspace.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="entity", iri=NS + "Pamphlet"),
        workspace.root,
    )
    removed = propose_remove(workspace, block.id)
    accept_proposal(workspace, removed.id)
    return workspace


def problems_of(workspace: Workspace) -> list[str]:
    """Return the problems the check finds in the library ontology, in words."""

    return [finding.text for finding in check_ontology(workspace, "library") if not finding.ok]


def test_a_project_nobody_touched_is_as_recorded(project: Workspace) -> None:
    findings = check_ontology(project, "library")

    assert [finding.ok for finding in findings] == [True, True, True]
    texts = [finding.text for finding in findings]
    assert texts[0] == (
        "read from the tool's own copy, .semantic-space/ontologies/library/base.ttl"
    )
    assert texts[1].startswith("2 accepted change(s); carried out again, they give exactly")
    assert texts[2] == "as recorded in state.json"


def test_the_changes_can_be_worked_out_again_from_the_record(project: Workspace) -> None:
    removed_list, added, troubles = replay(project, "library")

    assert troubles == []
    # The same as what is on disk.
    assert removed_list == read_removals(project.ontology_removed("library"))
    assert len(added) == 1  # the class Essay


def test_the_check_changes_nothing(project: Workspace) -> None:
    space = project.root / ".semantic-space"
    # Every file of the workspace, with its contents. (The lock file is in the cache.)
    before = {
        path: path.read_bytes()
        for path in space.rglob("*")
        if path.is_file() and "cache" not in path.parts
    }

    check_ontology(project, "library")

    after = {
        path: path.read_bytes()
        for path in space.rglob("*")
        if path.is_file() and "cache" not in path.parts
    }
    assert after == before


def test_a_statement_added_to_the_overlay_by_hand_is_found(project: Workspace) -> None:
    overlay = project.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8")
        + f"<{NS}Poem> a <http://www.w3.org/2002/07/owl#Class> .\n",
        encoding="utf-8",
    )

    assert problems_of(project) == [
        "the overlay holds 2 statement(s); the accepted proposals give 1, "
        "and they are not the same statements",
        "its removed list or overlay is not as recorded in state.json",
    ]


def test_a_removed_list_emptied_by_hand_is_found(project: Workspace) -> None:
    project.ontology_removed("library").write_text('{"removals": []}\n', encoding="utf-8")

    assert problems_of(project) == [
        "the removed list lacks 1 entry that accepted proposals call for",
        "its removed list or overlay is not as recorded in state.json",
    ]


def test_a_removed_list_put_in_another_order_by_hand_is_found(project: Workspace) -> None:
    # A third accepted change takes a second statement out, so that the
    # removed list has two entries.
    graph, fingerprint = project.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(project.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="statement", statement=(NS + "Novel", SUBCLASS_OF, NS + "Book")),
        project.root,
    )
    accept_proposal(project, propose_remove(project, block.id).id)

    # Someone swaps the two entries with an editor. Entries are applied in
    # order, so the order is part of what the list says.
    removed_file = project.ontology_removed("library")
    removed_list = json.loads(removed_file.read_text(encoding="utf-8"))
    removed_list["removals"].reverse()
    removed_file.write_text(json.dumps(removed_list), encoding="utf-8")

    assert problems_of(project) == [
        "the removed list holds its entries in another order than the accepted proposals give them",
        "its removed list or overlay is not as recorded in state.json",
    ]


def test_an_accepted_proposal_that_says_rejected_is_found(project: Workspace) -> None:
    # The change log says that the first proposal was accepted. Someone
    # changes the proposal's own record with an editor.
    first = read_change_log(project.change_log)[0].proposal
    proposal_file = project.proposals_dir / f"{first}.json"
    proposal_file.write_text(
        proposal_file.read_text(encoding="utf-8").replace(
            '"status": "accepted"', '"status": "rejected"'
        ),
        encoding="utf-8",
    )

    assert problems_of(project) == [
        f"the change log says that proposal {first} was accepted on 'library'; "
        "the proposal itself says: rejected, on 'library'"
    ]


def test_an_accepted_proposal_with_a_damaged_removal_is_found(project: Workspace) -> None:
    # The second accepted proposal took Pamphlet out. Its record is damaged:
    # what it removed is now a formula whose text cannot be read.
    second = read_change_log(project.change_log)[1].proposal
    proposal_file = project.proposals_dir / f"{second}.json"
    stored = json.loads(proposal_file.read_text(encoding="utf-8"))
    stored["removals"] = [{"kind": "formula", "content": "damaged: this is not N-Triples"}]
    proposal_file.write_text(json.dumps(stored), encoding="utf-8")

    problems = problems_of(project)

    # The check goes on, and says which record it could not read and why.
    assert problems[0].startswith(f"accepted proposal {second} cannot be read: ")
    assert f"{second}.json is not a valid proposal file: removal 1: " in problems[0]
    assert "not N-Triples" in problems[0]


def test_a_missing_entry_in_state_json_is_found(project: Workspace) -> None:
    (project.root / ".semantic-space" / "state.json").unlink()

    assert problems_of(project) == [
        "nothing is recorded about it in state.json, though 2 change(s) were accepted on it"
    ]


def test_a_missing_record_is_found(project: Workspace) -> None:
    # The record of one accepted proposal is lost.
    first = sorted(project.proposals_dir.glob("p-*.json"))[0]
    first.unlink()

    problems = problems_of(project)

    assert any("cannot be read" in problem for problem in problems)


def test_a_changed_copy_is_found(project: Workspace) -> None:
    base = project.ontology_base("library")
    base.write_text(LIBRARY_TTL + ":Leaflet a owl:Class .\n", encoding="utf-8")

    assert "the file it is read from is not the one recorded in state.json" in problems_of(project)


def test_a_changed_copy_is_still_found_after_another_change_is_accepted(
    project: Workspace,
) -> None:
    base = project.ontology_base("library")
    base.write_text(LIBRARY_TTL + ":Leaflet a owl:Class .\n", encoding="utf-8")

    # A change that has nothing to do with the class Leaflet is accepted.
    accept_proposal(project, propose_add(project, "library", ":Poem a owl:Class .").id)

    assert problems_of(project) == [
        "the file it is read from is not the one recorded in state.json"
    ]


def test_an_ontology_that_was_only_declared_has_nothing_recorded(tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    create_manifest(tmp_path)
    manifest = tmp_path / ".semantic-space" / "config.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write('\n[ontologies.library]\nsource = "library.ttl"\n')

    findings = check_ontology(Workspace.load(tmp_path), "library")

    assert [finding.ok for finding in findings] == [True, True, True]
    assert findings[0].text.startswith("read from your file library.ttl directly")
    assert findings[2].text == "nothing is recorded about it in state.json yet"


# ----- the command ----------------------------------------------------------------------


def test_the_check_command_reports_and_succeeds(project: Workspace) -> None:
    result = runner.invoke(app, ["check", "--project", str(project.root)])

    assert result.exit_code == 0
    assert "library\n  ok       read from the tool's own copy" in result.output
    assert "  ok       as recorded in state.json" in result.output
    assert "Everything is as recorded." in result.output


def test_the_check_command_fails_when_something_differs(project: Workspace) -> None:
    project.ontology_removed("library").write_text('{"removals": []}\n', encoding="utf-8")

    result = runner.invoke(app, ["check", "--project", str(project.root)])

    assert result.exit_code == 1
    assert "  PROBLEM  the removed list lacks 1 entry that accepted proposals call for" in (
        result.output
    )
    assert "2 problem(s) found; nothing was changed" in result.output


def test_the_check_command_runs_and_reports_a_damaged_state_json(project: Workspace) -> None:
    (project.root / ".semantic-space" / "state.json").write_text("not json", encoding="utf-8")

    result = runner.invoke(app, ["check", "--project", str(project.root)])

    # The check did its work: the ontology is listed with what was found,
    # and the file that cannot be read is one of the findings.
    assert result.exit_code == 1
    assert "library\n  ok       read from the tool's own copy" in result.output
    assert "  ok       2 accepted change(s); carried out again" in result.output
    assert "state.json is not valid:" in result.output.split("  PROBLEM  ")[1]
    assert "1 problem(s) found; nothing was changed" in result.output

    # Every other command still stops at the file, before it does anything.
    status = runner.invoke(app, ["status", "--project", str(project.root)])
    assert status.exit_code == 1
    assert "state.json is not valid:" in status.output
    assert "Ontologies" not in status.output


def test_the_message_about_a_damaged_state_json_says_what_works(project: Workspace) -> None:
    state_file = project.root / ".semantic-space" / "state.json"
    state_file.write_text("not json", encoding="utf-8")

    status = runner.invoke(app, ["status", "--project", str(project.root)])

    # The message names no command that does not exist. It says what works.
    assert status.exit_code == 1
    assert "Correct the file by hand, or delete it" in status.output
    assert "--repair" not in status.output

    # And it does work: with the file deleted, the command runs again.
    state_file.unlink()
    again = runner.invoke(app, ["status", "--project", str(project.root)])
    assert again.exit_code == 0
    assert "library" in again.output


# ----- copies of files that a sync program leaves behind --------------------------------

# When the same file was changed on two machines, Syncthing keeps both: the
# file, and a copy with this in its name.
CONFLICT = ".sync-conflict-20261129-101500-ABCDEFG"


def copy_left_by_a_sync(original: Path) -> Path:
    """Put a copy of ``original`` beside it, named the way Syncthing names one."""

    copy = original.with_name(original.stem + CONFLICT + original.suffix)
    copy.write_bytes(original.read_bytes())
    return copy


def test_the_check_command_lists_the_copies_a_sync_program_left(project: Workspace) -> None:
    proposal_file = sorted(project.proposals_dir.glob("p-*.json"))[0]
    copy_left_by_a_sync(proposal_file)
    copy_left_by_a_sync(project.space / "state.json")

    result = runner.invoke(app, ["check", "--project", str(project.root)])

    # Each copy has one line, which names the file to compare it with.
    assert result.exit_code == 1
    assert "copies left by a sync program\n" in result.output
    assert (
        f"  PROBLEM  .semantic-space/proposals/{proposal_file.stem}{CONFLICT}.json: compare it "
        f"with {proposal_file.name}, then remove it"
    ) in result.output
    assert (
        f"  PROBLEM  .semantic-space/state{CONFLICT}.json: compare it with state.json, "
        "then remove it"
    ) in result.output
    assert "2 problem(s) found; nothing was changed" in result.output
    # The ontology itself is as recorded: the copies are not read as records.
    assert "  ok       as recorded in state.json" in result.output


def test_a_copy_of_a_file_that_is_gone_is_listed_too(project: Workspace) -> None:
    block_file = sorted(project.blocks_dir.glob("b-*.json"))[0]
    copy_left_by_a_sync(block_file)
    block_file.unlink()

    result = runner.invoke(app, ["check", "--project", str(project.root)])

    assert (
        f"  PROBLEM  .semantic-space/blocks/{block_file.stem}{CONFLICT}.json: {block_file.name}, "
        "which it is a copy of, is not there. Look at the copy, then rename it or remove it"
    ) in result.output


def test_a_copy_in_the_cache_is_not_listed(project: Workspace) -> None:
    # The cache is one machine's own state, and is made anew when needed.
    cache = project.space / "cache"
    cache.mkdir(exist_ok=True)
    (cache / f"endpoint{CONFLICT}.pid").write_text("123", encoding="utf-8")

    result = runner.invoke(app, ["check", "--project", str(project.root)])

    assert result.exit_code == 0
    assert "copies left by a sync program" not in result.output
    assert "Everything is as recorded." in result.output


def test_the_check_command_reports_a_damaged_state_json_in_an_empty_project(
    tmp_path: Path,
) -> None:
    create_manifest(tmp_path)
    (tmp_path / ".semantic-space" / "state.json").write_text("not json", encoding="utf-8")

    result = runner.invoke(app, ["check", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "The project has no ontologies yet." in result.output
    assert "state.json is not valid:" in result.output


def test_the_check_command_in_an_empty_project(tmp_path: Path) -> None:
    create_manifest(tmp_path)

    result = runner.invoke(app, ["check", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "The project has no ontologies yet." in result.output
