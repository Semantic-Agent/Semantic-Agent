"""Tests for writing an alignment as a file for others (``alignments/export.py``).

An alignment that the project holds is written in one of two forms, chosen
by the ending of the file::

    semantic-agent alignment export a-3f9a1c0b72 --to cmt-conference.sssom.tsv
    semantic-agent alignment export a-3f9a1c0b72 --to cmt-conference.rdf

an SSSOM table, or the RDF Alignment format of the OAEI. These tests go
through: the two files, whole; the direction of narrower and broader in
both; which pairs are written; the licence and the identifier of a table;
the short names; what is refused; the tool as a person and as a model call
it; and the debug log.
"""

from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

import anyio
import pytest
from mcp import Client
from typer.testing import CliRunner

from semantic_agent import __version__
from semantic_agent.alignments import (
    BY_AN_AGENT,
    Alignment,
    AlignmentError,
    AlignmentStore,
    NewPair,
    keep_alignment,
)
from semantic_agent.alignments.export import form_of, prepare_export
from semantic_agent.cli import app
from semantic_agent.mcp_server import build_server
from semantic_agent.system import system_config_path
from semantic_agent.tools import Question, ToolContext, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import ManifestError, Workspace, write_manifest

runner = CliRunner()

CMT = "http://cmt#"
CONFERENCE = "http://conference#"

# Two small ontologies in the manner of the OAEI's Conference track: each
# names itself, and declares the namespace of its things without a prefix.
CMT_TTL = """\
@prefix : <http://cmt#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://cmt> a owl:Ontology .
:Author a owl:Class ; rdfs:label "Author" .
:Paper a owl:Class .
:Document a owl:Class .
:writePaper a owl:ObjectProperty .
"""

CONFERENCE_TTL = """\
@prefix : <http://conference#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://conference> a owl:Ontology .
:Author a owl:Class ; rdfs:label "Regular author"@en .
:Contribution a owl:Class .
:Paper a owl:Class .
:contributes a owl:ObjectProperty .
"""

MANIFEST = (
    '[ontologies.cmt]\nsource = "cmt.ttl"\n\n[ontologies.conference]\nsource = "conference.ttl"\n'
)
CC_BY = "https://creativecommons.org/licenses/by/4.0/"
WITH_A_LICENCE = f'\n[alignments]\nlicense = "{CC_BY}"\n'

# The pairs the tests export most often: one the same, one narrower, one broader.
THREE_PAIRS = [
    NewPair(source=CMT + "Author", target=CONFERENCE + "Author"),
    NewPair(source=CMT + "Paper", target=CONFERENCE + "Contribution", relation="narrower"),
    NewPair(source=CMT + "Document", target=CONFERENCE + "Paper", relation="broader"),
]


def a_project(
    folder: Path,
    manifest_end: str = WITH_A_LICENCE,
    cmt: str = CMT_TTL,
    conference: str = CONFERENCE_TTL,
) -> Workspace:
    """Make a project with the two ontologies, and ``manifest_end`` at the end of its manifest."""

    (folder / "cmt.ttl").write_text(cmt, encoding="utf-8")
    (folder / "conference.ttl").write_text(conference, encoding="utf-8")
    write_manifest(folder, MANIFEST + manifest_end)
    return Workspace.load(folder)


def an_alignment(
    workspace: Workspace, pairs: list[NewPair] | None = None, note: str = ""
) -> Alignment:
    """Keep an alignment between the two ontologies, made by hand by Ann."""

    return keep_alignment(
        workspace,
        "cmt",
        "conference",
        pairs if pairs is not None else THREE_PAIRS,
        method="by hand",
        created_by="ann",
        note=note,
    )


def decided(workspace: Workspace, alignment: Alignment, *statuses: str) -> Alignment:
    """Give the pairs of an alignment these statuses, in order, as decided by Ann."""

    when = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    pairs = tuple(
        pair
        if status == "proposed"
        else pair.model_copy(update={"status": status, "decided_by": "ann", "decided_at": when})
        for pair, status in zip(alignment.pairs, statuses, strict=True)
    )
    changed = alignment.model_copy(update={"pairs": pairs})
    AlignmentStore(workspace.alignments_dir).save(changed)
    return changed


def run(workspace: Workspace, *arguments: str) -> tuple[int, str]:
    """Run ``semantic-agent <arguments>`` in the project; return exit code and output."""

    result = runner.invoke(app, [*arguments, "--project", str(workspace.root)])
    return result.exit_code, result.output


def export(workspace: Workspace, alignment: Alignment, file: str, *options: str) -> tuple[int, str]:
    """Run ``alignment export`` to a file in the project folder."""

    target = workspace.root / file
    return run(workspace, "alignment", "export", alignment.id, "--to", str(target), *options)


def table_of(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read an SSSOM table back with a small reader of our own.

    Returns the lines of the head, without their ``#``, and the rows, each
    as a dictionary from the column's name to the cell as it is written.
    """

    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[-1] == ""  # the file ends with a line break
    lines = lines[:-1]
    head = [line[1:] for line in lines if line.startswith("#")]
    body = [line for line in lines if not line.startswith("#")]
    # The head comes first, whole, and the table follows it at once.
    assert lines == ["#" + line for line in head] + body
    columns = body[0].split("\t")
    rows = [dict(zip(columns, line.split("\t"), strict=True)) for line in body[1:]]
    return head, rows


# ----- the form of a file -------------------------------------------------------------


@pytest.mark.parametrize(
    ("file", "form"),
    [
        ("a.sssom.tsv", "sssom"),
        ("a.tsv", "sssom"),
        ("A.SSSOM.TSV", "sssom"),
        ("a.rdf", "oaei"),
        ("a.xml", "oaei"),
    ],
)
def test_the_ending_of_the_file_names_the_form(file: str, form: str) -> None:
    assert form_of(file) == form


def test_an_ending_that_names_no_form_is_refused_with_the_endings_there_are(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)

    code, output = export(workspace, alignment, "pairs.csv")

    assert code == 1
    assert output == (
        f"Error: the ending of {tmp_path / 'pairs.csv'} names no form of an alignment; "
        "write .sssom.tsv (or .tsv) for an SSSOM table, or .rdf (or .xml) for the OAEI's "
        "RDF Alignment format\n"
    )
    assert not (tmp_path / "pairs.csv").exists()


# ----- the SSSOM table ----------------------------------------------------------------


def test_the_sssom_table_of_a_small_alignment_letter_by_letter(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    day = alignment.created_at.date().isoformat()

    code, output = export(workspace, alignment, "out.sssom.tsv")

    assert code == 0
    assert output == (
        f"Exported {alignment.id}: 3 pairs to {tmp_path / 'out.sssom.tsv'}, as an SSSOM table\n"
    )
    # Every thing is a class, so that is said once, in the head. No pair
    # has a reason or was decided, so those columns are not there. The
    # rows are sorted; the prefixes are the ontologies' names.
    assert (tmp_path / "out.sssom.tsv").read_text(encoding="utf-8") == (
        "#curie_map:\n"
        "#  cmt: http://cmt#\n"
        "#  conference: http://conference#\n"
        f"#mapping_set_id: https://w3id.org/sssom/mappings/{alignment.id}\n"
        "#mapping_set_description: cmt (http://cmt) and conference (http://conference), "
        f"kept on {day} as alignment {alignment.id}\n"
        f"#license: {CC_BY}\n"
        "#subject_type: owl class\n"
        "#object_type: owl class\n"
        "#mapping_tool: semantic-agent\n"
        f"#mapping_tool_version: {__version__}\n"
        f"#mapping_date: {day}\n"
        "subject_id\tsubject_label\tpredicate_id\tobject_id\tobject_label\t"
        "mapping_justification\tconfidence\n"
        "cmt:Author\tAuthor\tskos:exactMatch\tconference:Author\tRegular author\t"
        "semapv:ManualMappingCuration\t1\n"
        "cmt:Document\t\tskos:narrowMatch\tconference:Paper\t\t"
        "semapv:ManualMappingCuration\t1\n"
        "cmt:Paper\t\tskos:broadMatch\tconference:Contribution\t\t"
        "semapv:ManualMappingCuration\t1\n"
    )


# (Every warning is a failure in these tests. The package and the libraries
# it is built on warn about their own code, such as a setting of pandas that
# is going away, so for this one test warnings are let through.)
@pytest.mark.filterwarnings("ignore")
def test_the_sssom_package_reads_the_table_and_finds_nothing_wrong_with_it(tmp_path: Path) -> None:
    # The format's own tool, used here and nowhere in the program: it reads
    # the file, hands the lines of the head on to every row, and checks the
    # whole against the format's schema.
    from sssom.parsers import parse_sssom_table
    from sssom.validators import validate

    workspace = a_project(tmp_path)
    by_an_agent = NewPair(
        source=CMT + "writePaper", target=CONFERENCE + "contributes", found_by=BY_AN_AGENT
    )
    alignment = an_alignment(workspace, [*THREE_PAIRS, by_an_agent])
    export(workspace, alignment, "out.sssom.tsv")

    read = parse_sssom_table(tmp_path / "out.sssom.tsv")
    validate(read)  # raises if the table breaks a rule of the format

    rows = read.df.to_dict("records")
    assert [(row["subject_id"], row["predicate_id"], row["object_id"]) for row in rows] == [
        ("cmt:Author", "skos:exactMatch", "conference:Author"),
        ("cmt:Document", "skos:narrowMatch", "conference:Paper"),
        ("cmt:Paper", "skos:broadMatch", "conference:Contribution"),
        ("cmt:writePaper", "skos:exactMatch", "conference:contributes"),
    ]
    # The newer term for a pair an agent stated is one the package knows.
    assert rows[3]["mapping_justification"] == "semapv:AgentBasedMatching"
    assert rows[3]["confidence"] == 0.5
    assert rows[3]["subject_type"] == "owl object property"
    # What stands once in the head is read as said of every row.
    assert {row["mapping_tool"] for row in rows} == {"semantic-agent"}
    assert read.metadata["license"] == CC_BY
    assert read.metadata["mapping_set_id"] == f"https://w3id.org/sssom/mappings/{alignment.id}"
    # Each prefix stands for what the head says.
    assert read.converter.expand("cmt:Author") == CMT + "Author"


def test_two_exports_of_one_alignment_are_the_same_file(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)

    export(workspace, alignment, "one.sssom.tsv")
    export(workspace, alignment, "two.tsv")

    assert (tmp_path / "one.sssom.tsv").read_bytes() == (tmp_path / "two.tsv").read_bytes()


def test_a_narrower_source_has_a_broad_match_and_a_broader_one_a_narrow_match(
    tmp_path: Path,
) -> None:
    # "A skos:broadMatch B" says that B is the broader one. Paper is
    # narrower than Contribution, so Paper has a broad match in it. (The
    # specification's own example: braeburn skos:broadMatch apple.)
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)

    export(workspace, alignment, "out.tsv")

    _head, rows = table_of(tmp_path / "out.tsv")
    predicate = {row["subject_id"]: row["predicate_id"] for row in rows}
    assert predicate == {
        "cmt:Author": "skos:exactMatch",
        "cmt:Paper": "skos:broadMatch",
        "cmt:Document": "skos:narrowMatch",
    }


def test_the_sort_of_the_things_is_a_column_when_the_rows_differ(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    pairs = [
        NewPair(source=CMT + "Author", target=CONFERENCE + "Author"),
        NewPair(source=CMT + "writePaper", target=CONFERENCE + "contributes"),
    ]
    alignment = an_alignment(workspace, pairs)

    export(workspace, alignment, "out.tsv")

    head, rows = table_of(tmp_path / "out.tsv")
    assert not [line for line in head if line.startswith(("subject_type", "object_type"))]
    assert [(row["subject_type"], row["object_type"]) for row in rows] == [
        ("owl class", "owl class"),
        ("owl object property", "owl object property"),
    ]


def test_a_pair_an_agent_stated_has_its_own_justification_and_confidence(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    pair = NewPair(
        source=CMT + "Author",
        target=CONFERENCE + "Author",
        found_by=BY_AN_AGENT,
        reason="Both are the people who write papers.",
        model_confidence=0.93,
    )
    alignment = an_alignment(workspace, [pair])

    export(workspace, alignment, "out.tsv")

    _head, [row] = table_of(tmp_path / "out.tsv")
    assert row["mapping_justification"] == "semapv:AgentBasedMatching"
    # The confidence the program set; the model's own number is not written.
    assert row["confidence"] == "0.5"
    assert row["comment"] == "Both are the people who write papers."
    assert "0.93" not in (tmp_path / "out.tsv").read_text(encoding="utf-8")


def test_a_cell_with_a_quote_or_a_tab_in_it_is_quoted(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    pair = NewPair(
        source=CMT + "Author",
        target=CONFERENCE + "Author",
        reason='Called "author"\tin both.',
    )
    alignment = an_alignment(workspace, [pair])

    export(workspace, alignment, "out.tsv")

    last_line = (tmp_path / "out.tsv").read_text(encoding="utf-8").splitlines()[-1]
    assert last_line.endswith('\t"Called ""author""\tin both."')


def test_a_note_goes_into_the_description_and_is_quoted_where_yaml_asks(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace, note='first go: only "the easy ones"')

    export(workspace, alignment, "out.tsv")

    head, _rows = table_of(tmp_path / "out.tsv")
    [description] = [line for line in head if line.startswith("mapping_set_description: ")]
    # ": " would begin a new key in YAML, so the value stands in double quotes.
    assert description.endswith('. Note: first go: only \\"the easy ones\\""')
    assert description.startswith('mapping_set_description: "cmt (http://cmt) and ')


def test_a_confidence_has_at_most_three_digits_after_the_point() -> None:
    from semantic_agent.alignments.export import _number

    assert [_number(value) for value in (1.0, 0.5, 0.95, 2 / 3, 0.0005, 0.0)] == [
        "1",
        "0.5",
        "0.95",
        "0.667",
        "0.001",  # a half is rounded up
        "0",
    ]


# ----- which pairs are written --------------------------------------------------------


def test_rejected_pairs_are_left_out_and_the_command_says_how_many(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = decided(workspace, an_alignment(workspace), "accepted", "rejected", "proposed")

    code, output = export(workspace, alignment, "out.tsv")

    assert code == 0
    assert output.endswith("as an SSSOM table; 1 left out (rejected)\n")
    _head, rows = table_of(tmp_path / "out.tsv")
    assert sorted(row["subject_id"] for row in rows) == ["cmt:Author", "cmt:Document"]
    # Who decided a pair is named; a pair nobody decided has an empty cell.
    assert {row["subject_id"]: row["reviewer_label"] for row in rows} == {
        "cmt:Author": "ann",
        "cmt:Document": "",
    }


def test_with_rejected_keeps_them_marked_not(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = decided(workspace, an_alignment(workspace), "accepted", "rejected", "proposed")

    code, output = export(workspace, alignment, "out.tsv", "--with-rejected")

    assert code == 0
    assert "left out" not in output
    _head, rows = table_of(tmp_path / "out.tsv")
    assert {row["subject_id"]: row["predicate_modifier"] for row in rows} == {
        "cmt:Author": "",
        "cmt:Paper": "Not",
        "cmt:Document": "",
    }


def test_accepted_only_writes_the_accepted_pairs_alone(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = decided(workspace, an_alignment(workspace), "accepted", "rejected", "proposed")

    code, output = export(workspace, alignment, "out.tsv", "--accepted-only")

    assert code == 0
    assert output.endswith(
        "1 pair to " + str(tmp_path / "out.tsv") + ", as an SSSOM table; "
        "2 left out (not accepted)\n"
    )
    _head, rows = table_of(tmp_path / "out.tsv")
    assert [row["subject_id"] for row in rows] == ["cmt:Author"]


def test_same_only_writes_the_pairs_that_mean_the_same_alone(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)  # one the same, one narrower, one broader

    code, output = export(workspace, alignment, "out.tsv", "--same-only")
    _code, in_the_oaei_form = export(workspace, alignment, "out.rdf", "--same-only")

    assert code == 0
    assert output.endswith(
        "1 pair to " + str(tmp_path / "out.tsv") + ", as an SSSOM table; "
        "2 left out (narrower or broader)\n"
    )
    _head, rows = table_of(tmp_path / "out.tsv")
    assert [(row["subject_id"], row["predicate_id"]) for row in rows] == [
        ("cmt:Author", "skos:exactMatch")
    ]
    # The OAEI's form: one cell, with "=".
    assert "2 left out (narrower or broader)" in in_the_oaei_form
    written = (tmp_path / "out.rdf").read_text(encoding="utf-8")
    assert written.count("<Cell>") == 1
    assert "<relation>=</relation>" in written


def test_same_only_says_apart_what_was_rejected_and_what_was_not_the_same(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    pairs = [*THREE_PAIRS, NewPair(source=CMT + "writePaper", target=CONFERENCE + "contributes")]
    # The four pairs: the same, narrower, broader, the same. The last is rejected.
    alignment = decided(
        workspace, an_alignment(workspace, pairs), "proposed", "proposed", "proposed", "rejected"
    )

    _code, output = export(workspace, alignment, "out.tsv", "--same-only")

    assert output.endswith("; 3 left out (1 rejected, 2 narrower or broader)\n")


def test_same_only_goes_together_with_accepted_only(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    # The same, narrower, broader: the first two are accepted.
    alignment = decided(workspace, an_alignment(workspace), "accepted", "accepted", "proposed")

    code, output = export(workspace, alignment, "out.tsv", "--accepted-only", "--same-only")

    # Of the two accepted pairs, the one that means the same is written.
    assert code == 0
    assert output.endswith("; 2 left out (1 not accepted, 1 narrower or broader)\n")
    _head, rows = table_of(tmp_path / "out.tsv")
    assert [row["subject_id"] for row in rows] == ["cmt:Author"]


def test_same_only_is_refused_where_no_pair_means_the_same(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace, THREE_PAIRS[1:])  # narrower and broader only

    code, output = export(workspace, alignment, "out.tsv", "--same-only")

    assert code == 1
    assert output == (
        f"Error: nothing to write: none of the 2 pair(s) of {alignment.id} that would be "
        "written means the same; leave --same-only out to write them\n"
    )
    assert not (tmp_path / "out.tsv").exists()


def test_the_options_about_pairs_are_refused_where_they_cannot_be(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)

    both = export(workspace, alignment, "a.tsv", "--accepted-only", "--with-rejected")
    in_the_oaei_form = export(workspace, alignment, "a.rdf", "--with-rejected")
    none_accepted = export(workspace, alignment, "a.tsv", "--accepted-only")

    assert both == (
        1,
        "Error: --accepted-only and --with-rejected do not go together: give one of them\n",
    )
    assert in_the_oaei_form[0] == 1
    assert in_the_oaei_form[1].startswith(
        "Error: the OAEI's RDF Alignment format has no mark for a rejected pair"
    )
    assert none_accepted == (
        1,
        f"Error: nothing to write: none of the 3 pair(s) of {alignment.id} is accepted\n",
    )
    assert not list(tmp_path.glob("a.*"))


# ----- the licence, and the identifier ------------------------------------------------


def test_without_a_licence_an_sssom_table_is_not_written_and_the_message_says_how(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path, manifest_end="")
    alignment = an_alignment(workspace)

    code, output = export(workspace, alignment, "out.sssom.tsv")

    assert code == 1
    assert output == (
        "Error: an SSSOM table must name the licence of your mappings, and none is set. "
        f'Write its address into the settings: [alignments] license = "{CC_BY}" (or the '
        "address of another licence), or give it for this export with --license ADDRESS\n"
    )
    assert not (tmp_path / "out.sssom.tsv").exists()


def test_the_option_gives_the_licence_for_one_export(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, manifest_end="")
    alignment = an_alignment(workspace)
    cc0 = "https://creativecommons.org/publicdomain/zero/1.0/"

    code, _output = export(workspace, alignment, "out.tsv", "--license", cc0)

    assert code == 0
    head, _rows = table_of(tmp_path / "out.tsv")
    assert f"license: {cc0}" in head
    # Nothing was written into the settings.
    assert "license" not in workspace.manifest.read_text(encoding="utf-8")


def test_the_option_stands_in_the_place_of_the_settings_line(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    cc0 = "https://creativecommons.org/publicdomain/zero/1.0/"

    export(workspace, alignment, "out.tsv", "--license", cc0)

    head, _rows = table_of(tmp_path / "out.tsv")
    assert f"license: {cc0}" in head


def test_a_licence_that_is_no_full_address_is_refused(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, manifest_end="")
    alignment = an_alignment(workspace)

    code, output = export(workspace, alignment, "out.tsv", "--license", "CC-BY-4.0")

    assert code == 1
    assert output == (
        "Error: --license is not right:\n"
        f"  license: write a full address, such as {CC_BY}; 'CC-BY-4.0' is not one\n"
    )
    # In the settings it is refused in the same words, when the project is read.
    with pytest.raises(ManifestError, match=r"'CC-BY-4\.0' is not one"):
        a_project(tmp_path, manifest_end='\n[alignments]\nlicense = "CC-BY-4.0"\n')


def test_the_licence_can_be_set_for_all_projects_and_a_project_can_set_its_own(
    tmp_path: Path,
) -> None:
    cc0 = "https://creativecommons.org/publicdomain/zero/1.0/"
    system_config_path().parent.mkdir(parents=True, exist_ok=True)
    system_config_path().write_text(f'[alignments]\nlicense = "{cc0}"\n', encoding="utf-8")

    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()

    one = a_project(tmp_path / "one", manifest_end="")
    two = a_project(tmp_path / "two")

    assert one.settings.alignments.license == cc0
    assert one.settings.origins["alignments.license"] == "system"
    assert two.settings.alignments.license == CC_BY
    assert two.settings.origins["alignments.license"] == "project"


def test_the_identifier_of_the_set_begins_with_the_base_of_the_settings(tmp_path: Path) -> None:
    workspace = a_project(
        tmp_path, manifest_end=WITH_A_LICENCE + 'base = "https://example.org/mappings/"\n'
    )
    alignment = an_alignment(workspace)

    export(workspace, alignment, "out.tsv")

    head, _rows = table_of(tmp_path / "out.tsv")
    assert f"mapping_set_id: https://example.org/mappings/{alignment.id}" in head


def test_a_base_that_an_id_cannot_be_added_to_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match=r"end it with '/' or '#'"):
        a_project(tmp_path, manifest_end='\n[alignments]\nbase = "https://example.org/mappings"\n')


def test_config_lists_the_lines_about_alignments_that_are_set(tmp_path: Path) -> None:
    with_a_licence = a_project(tmp_path)
    (tmp_path / "plain").mkdir()
    without = a_project(tmp_path / "plain", manifest_end="")

    _code, listed = run(with_a_licence, "config")
    _code, not_listed = run(without, "config")

    lines = listed.splitlines()
    place = lines.index("Alignments")
    assert lines[place + 1].split() == ["license", CC_BY, "project"]
    assert "Alignments" not in not_listed.splitlines()


def test_the_starter_settings_file_shows_the_table_as_an_example_that_can_be_switched_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    created = runner.invoke(app, ["config", "--create"])

    assert created.exit_code == 0
    text = system_config_path().read_text(encoding="utf-8")
    assert (
        f'# [alignments]\n# license = "{CC_BY}"\n# base = "https://example.org/mappings/"\n' in text
    )
    # As it is written, the file sets nothing: every line is a comment.
    assert runner.invoke(app, ["config"]).output.count("Alignments") == 0
    # With the three "# " taken away, it is a table that the program reads.
    switched_on = text.replace("# [alignments]", "[alignments]")
    switched_on = switched_on.replace("# license = ", "license = ").replace("# base = ", "base = ")
    system_config_path().write_text(switched_on, encoding="utf-8")
    listed = runner.invoke(app, ["config"]).output.splitlines()
    place = listed.index("Alignments")
    assert listed[place + 1].split() == ["license", CC_BY, "system"]
    assert listed[place + 2].split() == ["base", "https://example.org/mappings/", "system"]


# ----- short names --------------------------------------------------------------------

# An ontology with one thing in a namespace its file declares a prefix for,
# and one in a namespace that has none.
CMT_WITH_OTHERS = (
    CMT_TTL
    + """
@prefix ext: <http://ext.example.org/terms/> .
ext:Reviewer a owl:Class .
<http://nowhere.example.org/v#Chair> a owl:Class .
"""
)


def test_a_thing_in_another_namespace_takes_the_prefix_its_file_declares(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, cmt=CMT_WITH_OTHERS)
    pairs = [NewPair(source="http://ext.example.org/terms/Reviewer", target=CONFERENCE + "Author")]
    alignment = an_alignment(workspace, pairs)

    code, _output = export(workspace, alignment, "out.tsv")

    assert code == 0
    head, [row] = table_of(tmp_path / "out.tsv")
    assert row["subject_id"] == "ext:Reviewer"
    # Declared: the prefixes in use, sorted, and no other. (cmt has no
    # thing in this table, so it is not declared.)
    assert head[:3] == [
        "curie_map:",
        "  conference: http://conference#",
        "  ext: http://ext.example.org/terms/",
    ]


def test_a_thing_of_a_well_known_vocabulary_takes_its_usual_prefix(tmp_path: Path) -> None:
    # The file does not declare "foaf"; the prefix is the one everybody
    # uses for that namespace, and the head says what it stands for.
    cmt = CMT_TTL + "<http://xmlns.com/foaf/0.1/Person> a owl:Class .\n"
    workspace = a_project(tmp_path, cmt=cmt)
    pairs = [NewPair(source="http://xmlns.com/foaf/0.1/Person", target=CONFERENCE + "Author")]
    alignment = an_alignment(workspace, pairs)

    code, _output = export(workspace, alignment, "out.tsv")

    assert code == 0
    head, [row] = table_of(tmp_path / "out.tsv")
    assert row["subject_id"] == "foaf:Person"
    assert "  foaf: http://xmlns.com/foaf/0.1/" in head


def test_a_property_whose_kind_is_not_stated_is_an_rdf_property(tmp_path: Path) -> None:
    cmt = (
        CMT_TTL
        + "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n:about a rdf:Property .\n"
    )
    conference = CONFERENCE_TTL + (
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n:topic a rdf:Property .\n"
    )
    workspace = a_project(tmp_path, cmt=cmt, conference=conference)
    alignment = an_alignment(
        workspace, [NewPair(source=CMT + "about", target=CONFERENCE + "topic")]
    )

    export(workspace, alignment, "out.tsv")

    head, _rows = table_of(tmp_path / "out.tsv")
    assert "subject_type: rdf property" in head
    assert "object_type: rdf property" in head


def test_a_thing_no_prefix_stands_for_stops_the_export_and_is_named(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, cmt=CMT_WITH_OTHERS)
    pairs = [NewPair(source="http://nowhere.example.org/v#Chair", target=CONFERENCE + "Author")]
    alignment = an_alignment(workspace, pairs)

    code, output = export(workspace, alignment, "out.tsv")

    assert code == 1
    assert output == (
        "Error: http://nowhere.example.org/v#Chair cannot be written short: no prefix stands "
        "for 'http://nowhere.example.org/v#', and an SSSOM table takes short names only. "
        "Declare a prefix for it in the file of 'cmt', or export in the OAEI's form (.rdf), "
        "which writes full IRIs\n"
    )
    assert not (tmp_path / "out.tsv").exists()
    # The OAEI's form writes full IRIs, and takes the same alignment.
    assert export(workspace, alignment, "out.rdf")[0] == 0


def test_the_source_of_a_side_is_written_when_the_ontologys_iri_has_a_short_form(
    tmp_path: Path,
) -> None:
    # Here the ontology's own IRI lies in the namespace of its things.
    cmt = CMT_TTL.replace("<http://cmt> a owl:Ontology .", "<http://cmt#ontology> a owl:Ontology .")
    workspace = a_project(tmp_path, cmt=cmt)
    alignment = an_alignment(workspace)

    export(workspace, alignment, "out.tsv")

    head, _rows = table_of(tmp_path / "out.tsv")
    assert "subject_source: cmt:ontology" in head
    # The other ontology's IRI, http://conference, has none: it is named
    # in the description only.
    assert not [line for line in head if line.startswith("object_source")]


# ----- the OAEI's form ----------------------------------------------------------------

ALIGN = "{http://knowledgeweb.semanticweb.org/heterogeneity/alignment}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"


def test_the_oaei_file_read_back_holds_the_alignment(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, manifest_end="")  # this form needs no licence
    alignment = an_alignment(workspace)

    code, output = export(workspace, alignment, "cmt-conference.rdf")

    assert code == 0
    assert output == (
        f"Exported {alignment.id}: 3 pairs to {tmp_path / 'cmt-conference.rdf'}, "
        "as the OAEI's RDF Alignment format\n"
    )
    root = ElementTree.parse(tmp_path / "cmt-conference.rdf").getroot()
    [found] = root.findall(f"{ALIGN}Alignment")
    assert [found.findtext(f"{ALIGN}{name}") for name in ("xml", "level", "type")] == [
        "yes",
        "0",
        "??",
    ]
    # Each ontology by its IRI, which is also its location: never a path.
    for tag, iri in (("onto1", "http://cmt"), ("onto2", "http://conference")):
        [ontology] = found.findall(f"{ALIGN}{tag}/{ALIGN}Ontology")
        assert ontology.get(f"{RDF}about") == iri
        assert ontology.findtext(f"{ALIGN}location") == iri
    # One cell for each pair, in the alignment's order.
    cells = found.findall(f"{ALIGN}map/{ALIGN}Cell")
    assert [
        (
            cell.find(f"{ALIGN}entity1").get(f"{RDF}resource"),  # type: ignore[union-attr]
            cell.findtext(f"{ALIGN}relation"),
            cell.find(f"{ALIGN}entity2").get(f"{RDF}resource"),  # type: ignore[union-attr]
            cell.findtext(f"{ALIGN}measure"),
        )
        for cell in cells
    ] == [
        (CMT + "Author", "=", CONFERENCE + "Author", "1.0"),
        # "<": the first thing is the narrower one.
        (CMT + "Paper", "<", CONFERENCE + "Contribution", "1.0"),
        (CMT + "Document", ">", CONFERENCE + "Paper", "1.0"),
    ]
    assert str(tmp_path) not in (tmp_path / "cmt-conference.rdf").read_text(encoding="utf-8")


def test_the_oaei_file_leaves_rejected_pairs_out(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = decided(workspace, an_alignment(workspace), "accepted", "rejected", "proposed")

    code, output = export(workspace, alignment, "out.rdf")

    assert code == 0
    assert output.endswith("; 1 left out (rejected)\n")
    root = ElementTree.parse(tmp_path / "out.rdf").getroot()
    assert len(root.findall(f"{ALIGN}Alignment/{ALIGN}map/{ALIGN}Cell")) == 2


def test_an_ontology_without_an_iri_of_its_own_is_named_by_what_its_things_share(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path, cmt=CMT_TTL.replace("<http://cmt> a owl:Ontology .", ""))
    alignment = an_alignment(workspace)

    code, output = export(workspace, alignment, "out.rdf")

    # The form names each ontology by an address. The file states none, so
    # the beginning that most of the addresses of its things share is
    # taken, and the command says so.
    assert code == 0
    assert output == (
        f"Exported {alignment.id}: 3 pairs to {tmp_path / 'out.rdf'}, as the OAEI's RDF "
        "Alignment format\n"
        "'cmt' states no IRI of its own: in the file it is named by the beginning that most "
        "of the addresses of its things share, http://cmt#. The line 'iri' under "
        "[ontologies.cmt] in the manifest names it otherwise\n"
    )
    root = ElementTree.parse(tmp_path / "out.rdf").getroot()
    named = [
        ontology.get(f"{RDF}about")
        for ontology in root.findall(f"{ALIGN}Alignment/*/{ALIGN}Ontology")
    ]
    assert named == ["http://cmt#", "http://conference"]
    # An SSSOM table needs no such address: the ontology is named by its name.
    assert export(workspace, alignment, "out.tsv")[0] == 0
    head, _rows = table_of(tmp_path / "out.tsv")
    assert [line for line in head if line.startswith("mapping_set_description: cmt and ")]


def test_the_line_iri_of_the_manifest_names_an_ontology_before_anything_else(
    tmp_path: Path,
) -> None:
    # The file states http://cmt; the manifest says otherwise.
    a_project(tmp_path)
    manifest = tmp_path / ".semantic-space" / "config.toml"
    text = manifest.read_text(encoding="utf-8")
    assert text.count('source = "cmt.ttl"\n') == 1
    manifest.write_text(
        text.replace(
            'source = "cmt.ttl"\n', 'source = "cmt.ttl"\niri = "http://example.org/cmt/"\n'
        ),
        encoding="utf-8",
    )
    workspace = Workspace.load(tmp_path)
    alignment = an_alignment(workspace)

    code, output = export(workspace, alignment, "out.rdf")

    assert code == 0
    # No way round was taken, so nothing is said of one.
    assert output.count("\n") == 1
    root = ElementTree.parse(tmp_path / "out.rdf").getroot()
    named = [
        ontology.get(f"{RDF}about")
        for ontology in root.findall(f"{ALIGN}Alignment/*/{ALIGN}Ontology")
    ]
    assert named == ["http://example.org/cmt/", "http://conference"]
    # An SSSOM table describes the ontology by the same address.
    assert export(workspace, alignment, "out.tsv")[0] == 0
    head, _rows = table_of(tmp_path / "out.tsv")
    assert [line for line in head if "cmt (http://example.org/cmt/) and " in line]


def test_an_ontology_that_cannot_be_named_at_all_stops_an_export_in_the_oaei_form(
    tmp_path: Path,
) -> None:
    # A pair needs a thing on each side, so an alignment cannot be made with
    # an ontology that has none. One is made first, and the ontology is
    # emptied afterwards.
    workspace = a_project(tmp_path, manifest_end="")
    alignment = an_alignment(workspace)
    (tmp_path / "cmt.ttl").write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n", encoding="utf-8"
    )

    code, output = export(Workspace.load(tmp_path), alignment, "out.rdf")

    assert code == 1
    assert output == (
        "Error: 'cmt' states no IRI of its own and has no class, property or individual to "
        "take one from, and the OAEI's RDF Alignment format names each ontology by an "
        "address. Say it in the manifest, with the line 'iri' under [ontologies.cmt], or "
        "export as an SSSOM table (.sssom.tsv)\n"
    )


# ----- the file that is written -------------------------------------------------------


def test_a_file_that_is_there_is_kept_unless_forced(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    (tmp_path / "out.rdf").write_text("mine", encoding="utf-8")

    code, output = export(workspace, alignment, "out.rdf")

    assert code == 1
    assert output == f"Error: {tmp_path / 'out.rdf'} already exists; pass --force to replace it\n"
    assert (tmp_path / "out.rdf").read_text(encoding="utf-8") == "mine"

    code, _output = export(workspace, alignment, "out.rdf", "--force")

    assert code == 0
    assert (tmp_path / "out.rdf").read_text(encoding="utf-8").startswith("<?xml")


def test_an_export_is_never_written_into_the_tools_own_records(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    before = sorted(path.name for path in workspace.space.rglob("*"))

    code, output = export(workspace, alignment, ".semantic-space/pairs.sssom.tsv")

    assert code == 1
    assert "where the tool keeps its own records; export to another place" in output
    assert sorted(path.name for path in workspace.space.rglob("*")) == before


def test_an_export_is_never_written_over_a_file_of_an_ontology(tmp_path: Path) -> None:
    # The ontology's own file ends in .rdf here, so its ending names a form.
    (tmp_path / "cmt.rdf").write_text(
        '<?xml version="1.0"?>\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:owl="http://www.w3.org/2002/07/owl#">\n'
        '  <owl:Ontology rdf:about="http://cmt"/>\n'
        '  <owl:Class rdf:about="http://cmt#Author"/>\n'
        "</rdf:RDF>\n",
        encoding="utf-8",
    )
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.cmt]\nsource = "cmt.rdf"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n',
    )
    workspace = Workspace.load(tmp_path)
    alignment = an_alignment(
        workspace, [NewPair(source=CMT + "Author", target=CONFERENCE + "Author")]
    )
    before = (tmp_path / "cmt.rdf").read_bytes()

    code, output = export(workspace, alignment, "cmt.rdf", "--force")

    assert code == 1
    assert output == (
        f"Error: {tmp_path / 'cmt.rdf'} is your own file of 'cmt'; export to another file\n"
    )
    assert (tmp_path / "cmt.rdf").read_bytes() == before


def test_an_ontology_that_has_changed_since_is_said_and_one_that_is_gone_stops_the_export(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)

    # As it was when the alignment was made: nothing is said.
    code, output = export(workspace, alignment, "one.rdf")
    assert code == 0
    assert "has changed" not in output

    # The alignment was made when cmt had another fingerprint.
    earlier = alignment.model_copy(update={"source_fingerprint": "0" * 64})
    AlignmentStore(workspace.alignments_dir).save(earlier)
    code, output = export(workspace, alignment, "two.rdf")
    assert code == 0
    assert output.splitlines()[1] == "cmt has changed since this alignment was made"

    # Without the ontology the export cannot name its things.
    write_manifest(tmp_path, '[ontologies.conference]\nsource = "conference.ttl"\n')
    code, output = export(Workspace.load(tmp_path), alignment, "three.rdf")
    assert code == 1
    assert output.startswith("Error: 'cmt' is no longer an ontology of the project")


def test_no_alignment_of_that_id_is_said_so(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)

    code, output = run(
        workspace, "alignment", "export", "a-0000000000", "--to", str(tmp_path / "x.rdf")
    )

    assert code == 1
    assert output.startswith("Error: no alignment 'a-0000000000' in ")


# ----- the tool, for an assistant -----------------------------------------------------


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def in_a_chat(workspace: Workspace, user: User) -> ToolContext:
    return ToolContext(workspace=workspace, caller="assistant", mode="manual", ask=user.ask)


def test_the_tool_reaches_outside_the_project_so_it_asks_and_is_not_run_where_nobody_is() -> None:
    tool = default_registry().find("export_alignment")
    assert tool is not None

    assert tool.effect == "outside"
    assert tool.command == "alignment export"
    # It takes a path outside the project, so it asks in auto mode too.
    assert [level_of(tool, mode) for mode in MODES] == ["ask", "ask", "never"]
    # The licence is the user's alone to give: the tool has no argument for it.
    assert set(tool.schema()["properties"]) == {
        "alignment",
        "to",
        "accepted_only",
        "with_rejected",
        "same_only",
        "force",
    }


def test_in_a_chat_the_user_is_asked_with_the_full_path_and_a_yes_writes_the_file(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    user = User("yes")

    result = default_registry().run(
        in_a_chat(workspace, user),
        "export_alignment",
        {"alignment": alignment.id, "to": "out/pairs.rdf"},
    )

    # A path without a folder in front is counted from the project folder.
    target = tmp_path / "out" / "pairs.rdf"
    [question] = user.asked
    assert question.line == (
        f"The assistant asks to export the alignment {alignment.id} (3 pairs, as the OAEI's "
        f"RDF Alignment format) to {target.resolve()}."
    )
    assert result.ok
    assert result.text == (
        f"Exported {alignment.id}: 3 pairs to out/pairs.rdf, as the OAEI's RDF Alignment format"
    )
    assert target.exists()


def test_after_a_no_nothing_is_written(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    user = User("no")

    result = default_registry().run(
        in_a_chat(workspace, user),
        "export_alignment",
        {"alignment": alignment.id, "to": "pairs.rdf"},
    )

    assert not result.ok
    assert f"the alignment {alignment.id} was not exported." in result.text
    assert not (tmp_path / "pairs.rdf").exists()


def test_without_a_licence_the_model_is_told_that_only_the_user_can_set_one(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path, manifest_end="")
    alignment = an_alignment(workspace)
    user = User()

    result = default_registry().run(
        in_a_chat(workspace, user),
        "export_alignment",
        {"alignment": alignment.id, "to": "pairs.sssom.tsv"},
    )

    assert not result.ok
    # The user is not asked about an export that cannot be made.
    assert user.asked == []
    assert result.text == (
        "an SSSOM table must name the licence of the user's mappings, and none is set. Only "
        "the user can set it: the table [alignments] of the settings, line license. The "
        "OAEI's form (.rdf) needs none"
    )


def test_in_p_mode_and_through_mcp_the_tool_is_not_run(tmp_path: Path) -> None:
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    arguments = {"alignment": alignment.id, "to": "pairs.rdf"}

    in_p_mode = default_registry().run(
        ToolContext(workspace=workspace, caller="assistant", mode="-p"),
        "export_alignment",
        arguments,
    )

    async def names_offered() -> list[str]:
        async with Client(build_server(workspace)) as client:
            return [each.name for each in (await client.list_tools()).tools]

    assert not in_p_mode.ok
    assert in_p_mode.text.startswith("export_alignment is not run in -p mode")
    assert "export_alignment" not in anyio.run(names_offered)
    assert not (tmp_path / "pairs.rdf").exists()


def test_made_ready_twice_an_export_is_the_same_and_changes_nothing(tmp_path: Path) -> None:
    # The question and the writing each make the export ready.
    workspace = a_project(tmp_path)
    alignment = an_alignment(workspace)
    stored = AlignmentStore(workspace.alignments_dir).path_of(alignment.id).read_bytes()

    first = prepare_export(workspace, alignment.id, "x.sssom.tsv")
    second = prepare_export(workspace, alignment.id, "x.sssom.tsv")

    assert first == second
    assert AlignmentStore(workspace.alignments_dir).path_of(alignment.id).read_bytes() == stored
    with pytest.raises(AlignmentError, match="names no form"):
        prepare_export(workspace, alignment.id, "x.json")


# ----- the debug log ------------------------------------------------------------------


def the_log_of(workspace: Workspace) -> list[str]:
    """Return the lines of the newest debug log of the project."""

    logs = sorted(
        (workspace.cache_dir / "logs").glob("*.log"), key=lambda file: file.stat().st_mtime_ns
    )
    return logs[-1].read_text(encoding="utf-8").splitlines()


def lines_about(log: list[str], words: str) -> list[str]:
    return [line for line in log if words in line]


def test_the_debug_log_says_what_was_exported_and_what_each_prefix_stands_for(
    tmp_path: Path,
) -> None:
    workspace = a_project(tmp_path)
    alignment = decided(workspace, an_alignment(workspace), "accepted", "rejected", "proposed")

    one, two = str(tmp_path / "a.tsv"), str(tmp_path / "b.tsv")
    run(workspace, "--debug", "alignment", "export", alignment.id, "--to", one)
    less_detailed = the_log_of(workspace)
    run(workspace, "--debug-all", "alignment", "export", alignment.id, "--to", two)
    detailed = the_log_of(workspace)

    [exported] = lines_about(less_detailed, "exported the alignment")
    assert exported.endswith(
        f"exported the alignment {alignment.id} to {tmp_path / 'a.tsv'} as an SSSOM table: "
        "2 pair(s), 1 left out (rejected)"
    )
    # The prefixes are a detail: only the detailed log has them.
    assert lines_about(less_detailed, "prefixes: ") == []
    [prefixes] = lines_about(detailed, "prefixes: ")
    assert prefixes.endswith(
        "prefixes: cmt = http://cmt# (the ontology's name), "
        "conference = http://conference# (the ontology's name)"
    )


def test_the_debug_log_says_which_rule_refused_an_export(tmp_path: Path) -> None:
    workspace = a_project(tmp_path, manifest_end="")
    alignment = an_alignment(workspace)

    code, _output = run(
        workspace, "--debug", "alignment", "export", alignment.id, "--to", str(tmp_path / "a.tsv")
    )

    assert code == 1
    [refused] = lines_about(the_log_of(workspace), "not exported: ")
    assert "not exported: an SSSOM table must name the licence of your mappings" in refused


def test_the_debug_log_says_when_an_ontology_is_named_in_a_way_round(tmp_path: Path) -> None:
    workspace = a_project(
        tmp_path, manifest_end="", cmt=CMT_TTL.replace("<http://cmt> a owl:Ontology .", "")
    )
    alignment = an_alignment(workspace)

    run(workspace, "--debug", "alignment", "export", alignment.id, "--to", str(tmp_path / "a.rdf"))

    # Out of the ordinary, so the less detailed log has it.
    [named] = lines_about(the_log_of(workspace), "states no IRI of its own")
    assert named.endswith(
        "'cmt' states no IRI of its own; named in the export by the beginning that most of "
        "its things share, http://cmt#"
    )
