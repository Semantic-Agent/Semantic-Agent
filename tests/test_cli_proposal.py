"""Tests for the ``semantic-agent propose ...`` and ``... proposal ...`` commands.

Each test runs commands on a temporary workspace that holds one small
ontology, ``library``. The behaviour of proposals themselves is tested in
``test_proposals.py``; these tests are about what the commands print and
which exit code they return.
"""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from semantic_agent.cli import app
from semantic_agent.workspace import write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class ; rdfs:label "Person"@en .
:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
:Poem a owl:Class .
:writes a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Book .
[] a owl:AllDisjointClasses ; owl:members ( :Person :Book :Poem ) .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace folder that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return tmp_path


def run(workspace: Path, *arguments: str, typed: str | None = None) -> Result:
    """Run ``semantic-agent <arguments>`` in the workspace.

    ``typed`` is the text the command reads from standard input, if any.
    """

    return runner.invoke(app, [*arguments, "--project", str(workspace)], input=typed)


def proposal_id_of(result: Result) -> str:
    """Read the proposal id out of what a command printed ("Proposal p-...")."""

    match = re.search(r"Proposal (p-[0-9a-f]{10})", result.output)
    assert match is not None, result.output
    return match.group(1)


def block_id_about(workspace: Path, name: str) -> str:
    """Take the block about one thing and return its id."""

    result = run(workspace, "block", "get", "library", "--about", name)
    match = re.search(r"Block (b-[0-9a-f]{10})@", result.output)
    assert match is not None, result.output
    return match.group(1)


def files_of(workspace: Path) -> dict[Path, bytes]:
    """Return every file the workspace keeps, with its contents.

    The cache is left out: it holds the lock file, which is not a record.
    """

    return {
        path: path.read_bytes()
        for path in (workspace / ".semantic-space").rglob("*")
        if path.is_file() and "cache" not in path.parts
    }


# ----- propose add, then accept ---------------------------------------------------


def test_add_from_a_file_then_accept(workspace: Path) -> None:
    new_file = workspace / "essay.ttl"
    new_file.write_text(":Essay a owl:Class ; rdfs:subClassOf :Book .\n", encoding="utf-8")

    made = run(workspace, "propose", "add", "library", str(new_file), "--note", "a new class")

    assert made.exit_code == 0
    assert "(proposed)" in made.output
    assert "change:   add new statements" in made.output
    assert "note:     a new class" in made.output
    assert "Puts in 2 statements:" in made.output
    assert ":Essay a owl:Class" in made.output
    assert "Nothing has been changed yet." in made.output
    proposal_id = proposal_id_of(made)
    assert (workspace / ".semantic-space" / "proposals" / f"{proposal_id}.json").is_file()

    # The ontology has not changed yet.
    assert "Essay" not in run(workspace, "inspect", "library").output

    shown = run(workspace, "proposal", "show", proposal_id)
    assert f"To accept it: semantic-agent proposal accept {proposal_id}" in shown.output

    accepted = run(workspace, "proposal", "accept", proposal_id)
    assert accepted.exit_code == 0
    assert f"Accepted {proposal_id}. Ontology 'library' has changed:" in accepted.output
    assert ".semantic-space/ontologies/library/accepted.ttl" in accepted.output

    assert "Essay" in run(workspace, "inspect", "library").output
    assert (workspace / "library.ttl").read_text(encoding="utf-8") == LIBRARY_TTL

    # The proposal now shows what became of it, and the change log has a line.
    # No name is set anywhere, so the decision is recorded as the user's.
    assert "Accepted by User" in run(workspace, "proposal", "show", proposal_id).output
    history = run(workspace, "proposal", "history")
    assert f"{proposal_id}  accepted  library" in history.output


def test_add_reads_standard_input(workspace: Path) -> None:
    made = run(workspace, "propose", "add", "library", "-", typed=":Essay a owl:Class .\n")

    assert made.exit_code == 0
    assert "Puts in 1 statements:" in made.output


def test_add_reports_bad_turtle(workspace: Path) -> None:
    made = run(workspace, "propose", "add", "library", "-", typed=":Essay a a a .\n")

    assert made.exit_code == 1
    assert "Error: the Turtle text cannot be read" in made.output


def test_add_reports_a_missing_file(workspace: Path) -> None:
    made = run(workspace, "propose", "add", "library", str(workspace / "nothing.ttl"))

    assert made.exit_code == 1
    assert "Error: cannot read" in made.output


def test_add_reports_a_file_in_another_encoding(workspace: Path) -> None:
    # An editor saved the file as Latin-1: the "é" is one byte that is not UTF-8.
    more = workspace / "more.ttl"
    more.write_bytes(':Essay a owl:Class ; rdfs:label "Essai littéraire"@fr .\n'.encode("latin-1"))

    made = run(workspace, "propose", "add", "library", str(more))

    # A message, and not a UnicodeDecodeError.
    assert made.exit_code == 1
    assert "more.ttl: it is not text in UTF-8" in made.output
    assert run(workspace, "proposal", "list").output.strip() == "No proposals."


# ----- propose remove -------------------------------------------------------------


def test_remove_is_refused_without_cascade(workspace: Path) -> None:
    block_id = block_id_about(workspace, "Book")

    made = run(workspace, "propose", "remove", block_id)

    assert made.exit_code == 1
    assert "statements elsewhere still refer to" in made.output
    assert "--cascade" in made.output
    assert not (workspace / ".semantic-space" / "proposals").exists()


def test_remove_with_cascade_shows_everything_that_goes(workspace: Path) -> None:
    block_id = block_id_about(workspace, "Book")

    made = run(workspace, "propose", "remove", block_id, "--cascade")

    assert made.exit_code == 0
    assert "change:   remove the statements of a block" in made.output
    assert "Takes out" in made.output
    assert ":Novel rdfs:subClassOf :Book" in made.output  # a statement elsewhere
    assert f"Takes <{NS}Book> out of every group it is a member of" in made.output
    assert "Puts in" not in made.output

    accepted = run(workspace, "proposal", "accept", proposal_id_of(made))
    assert accepted.exit_code == 0
    assert ".semantic-space/ontologies/library/removed.json" in accepted.output
    assert "Book" not in run(workspace, "inspect", "library").output


def test_remove_reports_an_unknown_block(workspace: Path) -> None:
    made = run(workspace, "propose", "remove", "b-0000000000")

    assert made.exit_code == 1
    assert "Error: no block 'b-0000000000'" in made.output


# ----- propose replace ------------------------------------------------------------


def test_replace_shows_the_difference_and_goes_stale(workspace: Path) -> None:
    block_id = block_id_about(workspace, "Author")
    shown = run(workspace, "block", "show", block_id).output
    # Everything after the first empty line is the block's content.
    content = shown.split("\n\n", 1)[1]
    rewrite = workspace / "author.ttl"
    rewrite.write_text(content.replace("owl:someValuesFrom", "owl:allValuesFrom"), encoding="utf-8")

    first = run(workspace, "propose", "replace", block_id, str(rewrite))
    second = run(workspace, "propose", "replace", block_id, str(rewrite), "--note", "again")

    assert first.exit_code == 0
    assert "change:   replace a block by a rewritten version" in first.output
    assert "Takes out 4 statements:" in first.output
    assert "owl:someValuesFrom :Book" in first.output
    assert "Puts in 4 statements:" in first.output
    assert "owl:allValuesFrom :Book" in first.output

    assert run(workspace, "proposal", "accept", proposal_id_of(first)).exit_code == 0

    # The second proposal was made from what Author said before the change.
    stale = run(workspace, "proposal", "show", proposal_id_of(second))
    assert stale.exit_code == 0
    assert "Cannot be accepted as it is:" in stale.output
    refused = run(workspace, "proposal", "accept", proposal_id_of(second))
    assert refused.exit_code == 1
    assert "not at version" in refused.output


def test_showing_a_stale_proposal_writes_nothing(workspace: Path) -> None:
    # Two rewrites of Author are proposed from the same version of its block,
    # and the first is accepted: the second is now out of date.
    block_id = block_id_about(workspace, "Author")
    content = run(workspace, "block", "show", block_id).output.split("\n\n", 1)[1]
    rewrite = workspace / "author.ttl"
    rewrite.write_text(content.replace("owl:someValuesFrom", "owl:allValuesFrom"), encoding="utf-8")
    first = run(workspace, "propose", "replace", block_id, str(rewrite))
    second = run(workspace, "propose", "replace", block_id, str(rewrite), "--note", "again")
    assert run(workspace, "proposal", "accept", proposal_id_of(first)).exit_code == 0
    block_file = workspace / ".semantic-space" / "blocks" / f"{block_id}.json"
    block_before = block_file.read_bytes()
    files_before = files_of(workspace)

    stale = run(workspace, "proposal", "show", proposal_id_of(second))

    assert stale.exit_code == 0
    assert "Cannot be accepted as it is:" in stale.output
    assert "not at version" in stale.output
    # Looking wrote nothing. The block was compared with the ontology, but
    # what the ontology says now was not added to it as a new version.
    assert block_file.read_bytes() == block_before
    assert files_of(workspace) == files_before
    # The message names the command that takes the block again.
    assert f"'block refresh {block_id}'" in " ".join(stale.output.split())
    assert "(new version)" in run(workspace, "block", "refresh", block_id).output


# ----- list, reject, history ------------------------------------------------------


def test_list_and_history_when_there_is_nothing(workspace: Path) -> None:
    assert "No proposals." in run(workspace, "proposal", "list").output
    assert "No changes yet." in run(workspace, "proposal", "history").output


def test_reject_and_list(workspace: Path) -> None:
    first = proposal_id_of(
        run(workspace, "propose", "add", "library", "-", typed=":Essay a owl:Class .")
    )
    second = proposal_id_of(
        run(workspace, "propose", "add", "library", "-", typed=":Letter a owl:Class .")
    )

    rejected = run(workspace, "proposal", "reject", first, "--reason", "not needed")

    assert rejected.exit_code == 0
    assert f"Rejected {first}. Ontology 'library' is unchanged." in rejected.output

    listed = run(workspace, "proposal", "list").output
    assert f"{first}  rejected" in listed
    assert f"{second}  proposed" in listed
    only_open = run(workspace, "proposal", "list", "--status", "proposed").output
    assert first not in only_open
    assert second in only_open

    shown = run(workspace, "proposal", "show", first).output
    assert "Rejected by User" in shown
    assert "reason: not needed" in shown
    assert "(not needed)" in run(workspace, "proposal", "history").output

    # A decided proposal cannot be decided again.
    again = run(workspace, "proposal", "accept", first)
    assert again.exit_code == 1
    assert "already rejected" in again.output


def test_a_decision_carries_your_name(workspace: Path, system_home: Path) -> None:
    # Your name is written once, in the system settings file.
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    first = proposal_id_of(
        run(workspace, "propose", "add", "library", "-", typed=":Essay a owl:Class .")
    )
    second = proposal_id_of(
        run(workspace, "propose", "add", "library", "-", typed=":Letter a owl:Class .")
    )

    run(workspace, "proposal", "accept", first)
    run(workspace, "proposal", "reject", second, "--by", "Ada")  # --by says otherwise

    assert "Accepted by Ann" in run(workspace, "proposal", "show", first).output
    assert "Rejected by Ada" in run(workspace, "proposal", "show", second).output


def test_show_reports_an_unknown_proposal(workspace: Path) -> None:
    shown = run(workspace, "proposal", "show", "p-0000000000")

    assert shown.exit_code == 1
    assert "Error: no proposal 'p-0000000000'" in shown.output
