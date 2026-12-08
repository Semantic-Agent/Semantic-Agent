"""Tests for the ``semantic-agent block ...`` commands.

Each test runs commands on a temporary workspace that holds one small
ontology, ``library``. The line numbers in ``LIBRARY_TTL`` matter for the
``--lines`` tests, so the text below must not be re-flowed.
"""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from semantic_agent.cli import app
from semantic_agent.workspace import manifest_path, write_manifest

runner = CliRunner()


def test_the_help_of_block_refresh_says_when_a_new_version_is_kept() -> None:
    result = runner.invoke(app, ["block", "refresh", "--help"])

    # The help is wrapped to the width of the terminal: compare its words.
    words = " ".join(result.output.split())
    assert "If the content has changed, the new content is kept as a new version" in words
    assert "also kept when the content reads the same but the block can no longer be rewritten" in (
        words
    )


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
:writes a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Book .
"""
# Line 5 is the Person class. Lines 6 to 8 are the Author class.


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace folder that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return tmp_path


def run(workspace: Path, *arguments: str) -> Result:
    """Run ``semantic-agent block <arguments>`` in the workspace."""

    return runner.invoke(app, ["block", *arguments, "--project", str(workspace)])


def id_of(result: Result) -> str:
    """Read the block id out of what a command printed ("Block b-...@...")."""

    match = re.search(r"Block (b-[0-9a-f]{10})@", result.output)
    assert match is not None, result.output
    return match.group(1)


# ----- block get ------------------------------------------------------------------


def test_get_about_prints_the_block_and_keeps_its_record(workspace: Path) -> None:
    # The thing is found by its short name, whatever the letter case.
    result = run(workspace, "get", "library", "--about", "author", "--note", "a first look")

    assert result.exit_code == 0
    assert "(new)" in result.output
    assert "title:    About Author" in result.output
    assert f"recipe:   everything about <{NS}Author>" in result.output
    assert "form:     6 statements, can be rewritten" in result.output
    assert "note:     a first look" in result.output
    assert ":Author a owl:Class" in result.output  # the content, as Turtle

    # The block is kept as one file in the workspace's blocks folder.
    assert (workspace / ".semantic-space" / "blocks" / f"{id_of(result)}.json").is_file()


def test_getting_the_same_block_again_says_unchanged(workspace: Path) -> None:
    first = run(workspace, "get", "library", "--about", "Author")
    second = run(workspace, "get", "library", "--about", "Author")

    assert "(unchanged)" in second.output
    assert id_of(second) == id_of(first)
    assert len(list((workspace / ".semantic-space" / "blocks").iterdir())) == 1


def test_get_mentions_shows_what_refers_to_a_thing(workspace: Path) -> None:
    result = run(workspace, "get", "library", "--mentions", "Book")

    assert result.exit_code == 0
    assert "title:    Mentions of Book" in result.output
    assert ":Novel rdfs:subClassOf :Book" in result.output


def test_get_lines_reads_a_span_of_the_ontology_file(workspace: Path) -> None:
    whole = run(workspace, "get", "library", "--lines", "6-8")
    assert whole.exit_code == 0
    assert "recipe:   lines 6 to 8 of library.ttl" in whole.output
    assert "form:     6 statements, can be rewritten" in whole.output

    # Lines 6 to 7 stop in the middle of a statement.
    cut = run(workspace, "get", "library", "--lines", "6-7")
    assert cut.exit_code == 0
    assert "form:     plain text, read-only" in cut.output
    assert ":Author a owl:Class ;" in cut.output


def test_get_query_prints_a_table(workspace: Path) -> None:
    result = run(
        workspace,
        "get",
        "library",
        "--query",
        "SELECT ?c WHERE { ?c a <http://www.w3.org/2002/07/owl#Class> } ORDER BY ?c",
    )

    assert result.exit_code == 0
    assert "form:     a table, read-only" in result.output
    assert "c\n:Author\n:Book\n:Novel\n:Person" in result.output


# `parametrize` runs the test once for each entry: the arguments to give, and
# a piece of the error message we expect.
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(["get", "library"], "give exactly one of", id="no-way-chosen"),
        pytest.param(
            ["get", "library", "--about", "Author", "--mentions", "Book"],
            "give exactly one of",
            id="two-ways-chosen",
        ),
        pytest.param(
            ["get", "library", "--about", "Unicorn"],
            "nothing is called 'Unicorn'",
            id="unknown-thing",
        ),
        pytest.param(
            ["get", "papers", "--about", "Author"], "no ontology named 'papers'", id="no-ontology"
        ),
        pytest.param(["get", "library", "--lines", "6"], "must look like 480-512", id="bad-span"),
        pytest.param(["get", "library", "--lines", "6-99"], "which has 11 lines", id="past-end"),
        pytest.param(["get", "library", "--query", "SELECT nonsense"], "could not be run", id="q"),
        pytest.param(["show", "b-0000000000"], "no block 'b-0000000000'", id="unknown-block"),
    ],
)
def test_problems_are_reported_in_one_line(
    workspace: Path, arguments: list[str], message: str
) -> None:
    result = run(workspace, *arguments)

    assert result.exit_code == 1
    assert message in result.output
    assert "Traceback" not in result.output


# ----- block show, list, combine ------------------------------------------------------


def test_show_prints_a_kept_block_without_reading_the_ontology(workspace: Path) -> None:
    taken = run(workspace, "get", "library", "--about", "Author")
    (workspace / "library.ttl").unlink()  # "show" must not need the ontology

    shown = run(workspace, "show", id_of(taken))

    assert shown.exit_code == 0
    assert "title:    About Author" in shown.output
    assert ":Author a owl:Class" in shown.output


def test_list_shows_one_line_per_block_and_can_be_narrowed(workspace: Path) -> None:
    assert run(workspace, "list").output.strip() == "No blocks."

    author = id_of(run(workspace, "get", "library", "--about", "Author"))
    novel = id_of(run(workspace, "get", "library", "--about", "Novel"))

    everything = run(workspace, "list")
    assert everything.exit_code == 0
    assert len(everything.output.strip().splitlines()) == 2
    assert f"{author}@" in everything.output
    assert "About Novel" in everything.output

    only_novel = run(workspace, "list", "--about", NS + "Novel")
    assert only_novel.output.strip().splitlines() == [
        line for line in everything.output.strip().splitlines() if line.startswith(novel)
    ]

    assert run(workspace, "list", "--ontology", "papers").output.strip() == "No blocks."


def test_list_marks_a_block_as_verified_only_for_the_version_it_shows(workspace: Path) -> None:
    taken = run(workspace, "get", "library", "--about", "Author")
    block = id_of(taken)
    first_version = re.search(r"@([0-9a-f]{8})", taken.output)
    assert first_version is not None

    # A person verifies the block as it is.
    assert run(workspace, "verify", block).exit_code == 0
    assert run(workspace, "list").output.strip().endswith("About Author  [verified]")

    # The ontology gains an accepted change, and the block a second version,
    # which nobody has verified.
    overlay = workspace / ".semantic-space" / "ontologies" / "library" / "accepted.ttl"
    overlay.parent.mkdir(parents=True)
    overlay.write_text(
        f'<{NS}Author> <http://www.w3.org/2000/01/rdf-schema#label> "Author" .\n',
        encoding="utf-8",
    )
    assert "(new version)" in run(workspace, "refresh", block).output

    # The list shows the second version, so it shows no mark.
    listed = run(workspace, "list").output.strip()
    assert listed.startswith(f"{block}@")
    assert not listed.startswith(f"{block}@{first_version.group(1)}")
    assert "[verified]" not in listed


def test_combine_joins_blocks_into_a_new_one(workspace: Path) -> None:
    author = id_of(run(workspace, "get", "library", "--about", "Author"))
    novel = id_of(run(workspace, "get", "library", "--about", "Novel"))

    combined = run(workspace, "combine", author, novel)

    assert combined.exit_code == 0
    assert "title:    About Author + About Novel" in combined.output
    assert "form:     8 statements, can be rewritten" in combined.output  # 6 + 2
    assert id_of(combined) not in (author, novel)


def test_combine_refuses_blocks_of_different_ontologies(workspace: Path) -> None:
    # Declare the same file a second time under another name.
    with manifest_path(workspace).open("a", encoding="utf-8") as manifest:
        manifest.write('[ontologies.archive]\nsource = "library.ttl"\n')
    from_library = id_of(run(workspace, "get", "library", "--about", "Author"))
    from_archive = id_of(run(workspace, "get", "archive", "--about", "Author"))

    result = run(workspace, "combine", from_library, from_archive)

    assert result.exit_code == 1
    assert "different ontologies" in result.output


# ----- block refresh --------------------------------------------------------------------


def test_refresh_adds_a_version_when_the_ontology_has_changed(workspace: Path) -> None:
    taken = run(workspace, "get", "library", "--about", "Author")
    block = id_of(taken)

    # Nothing has changed yet.
    assert "(unchanged)" in run(workspace, "refresh", block).output

    # The ontology gains an accepted change: a label for Author.
    overlay = workspace / ".semantic-space" / "ontologies" / "library" / "accepted.ttl"
    overlay.parent.mkdir(parents=True)
    overlay.write_text(
        f'<{NS}Author> <http://www.w3.org/2000/01/rdf-schema#label> "Author" .\n',
        encoding="utf-8",
    )
    refreshed = run(workspace, "refresh", block)
    assert refreshed.exit_code == 0
    assert "(new version)" in refreshed.output
    assert "form:     7 statements, can be rewritten" in refreshed.output

    # "show" lists both versions, and the earlier one can still be printed.
    shown = run(workspace, "show", block)
    assert "All versions, oldest first:" in shown.output
    old_version = re.search(r"@([0-9a-f]{8})", taken.output)
    assert old_version is not None
    earlier = run(workspace, "show", block, "--version", old_version.group(1))
    assert "form:     6 statements, can be rewritten" in earlier.output
