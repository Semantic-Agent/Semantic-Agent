"""Tests for the large matcher, and for the notes it keeps.

The ``large-matcher`` matches two large ontologies a part at a time into one
alignment. While it works, its run keeps two files in the project folder:
the agent's notes, and the program's table of what became of every thing.
These tests go through a whole run, the two files and their names, who can
write into them, the check at the end, going on with an earlier run, and
what is said before a run begins. Two scripted models stand in: one is the
agent, the other (``Knowing``) makes the judgments.
"""

import csv
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from knowing import Knowing, the_model_is
from semantic_agent.agents import AGENTS, FINISH, Limits, Run, run_agent
from semantic_agent.agents.context import instructions_for
from semantic_agent.agents.describe import limits_of_the_run, time_in_words
from semantic_agent.agents.judge import ANSWER
from semantic_agent.agents.notetaker import (
    MATCHING_FOLDER,
    RECORD_FILE,
    NotesError,
    NoteTaker,
    recorded_files,
)
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import Alignment, AlignmentStore
from semantic_agent.cli import app
from semantic_agent.debug import DETAIL
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.ontology.records import short_name
from semantic_agent.settings import AgentsConfig
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

# Hand is the same in both. Below it, Digit is a Finger, which no name says.
BODY = (
    HEAD
    + """\
@prefix : <http://example.org/body#> .

:Hand a owl:Class .
:Digit a owl:Class ; rdfs:subClassOf :Hand .
:Elbows a owl:Class .
:Zyx a owl:Class .
"""
)
ANATOMY = (
    HEAD
    + """\
@prefix : <http://example.org/anatomy#> .

:Hand a owl:Class .
:Finger a owl:Class ; rdfs:subClassOf :Hand .
:Elbow a owl:Class .
:Kneecap a owl:Class .
:Liver a owl:Class .
"""
)

# One reply of the agent: the tools it calls.
Reply = tuple[str, dict[str, Any]]


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    (tmp_path / "body.ttl").write_text(BODY, encoding="utf-8")
    (tmp_path / "anatomy.ttl").write_text(ANATOMY, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.body]\nsource = "body.ttl"\n\n[ontologies.anatomy]\nsource = "anatomy.ttl"\n',
    )
    return Workspace.load(tmp_path)


@pytest.fixture(autouse=True)
def judging(monkeypatch: pytest.MonkeyPatch) -> Knowing:
    """The model that makes the judgments: it knows that Elbows is Elbow."""

    knowing = Knowing(replies=[], known={"Elbows": ("Elbow", "same", True)})
    the_model_is(monkeypatch, knowing)
    return knowing


def alignments(project: Workspace) -> list[Alignment]:
    return AlignmentStore(project.alignments_dir).all()


def pairs(alignment: Alignment) -> list[str]:
    return [f"{short_name(p.source)}={short_name(p.target)}" for p in alignment.pairs]


BOTH = {"source": "body", "target": "anatomy"}


def run_it(
    project: Workspace,
    *replies: Callable[[], Reply] | Reply,
    goal: str = "Match body with anatomy.",
    notes: bool = True,
) -> tuple[Run, ScriptedProvider]:
    """Run the large matcher on a goal. Each reply calls one tool, or is worked out in its turn."""

    def reply(one: Callable[[], Reply] | Reply) -> Any:
        return (lambda: calls(one())) if callable(one) else calls(one)

    agent = ScriptedProvider([reply(one) for one in replies])
    record = run_agent(
        AGENTS["large-matcher"],
        goal,
        agent,
        default_registry(),
        project,
        limits=Limits(max_steps=40, max_seconds=60),
        notes=notes,
    )
    return record, agent


def finish(project: Workspace, **more: str) -> Callable[[], Reply]:
    """Hand in the latest alignment."""

    return lambda: (
        FINISH,
        {"summary": "Matched both.", "alignment": alignments(project)[-1].id, **more},
    )


def on_the_alignment(project: Workspace, tool: str, **more: Any) -> Callable[[], Reply]:
    """Call a tool on the latest alignment."""

    return lambda: (tool, {"alignment": alignments(project)[-1].id, **more})


def a_whole_run(project: Workspace) -> tuple[Run, ScriptedProvider]:
    """Note the plan, match, look at what is missing, add what was found, and finish."""

    return run_it(
        project,
        ("add_note", {"text": "Plan: everything in one go, it is small."}),
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        on_the_alignment(project, "find_missing"),
        on_the_alignment(
            project,
            "add_pairs",
            pairs=[{"source": "Digit", "target": "Finger", "reason": "Both end a hand."}],
        ),
        ("add_note", {"text": "Digit is their Finger: no name says it."}),
        finish(project),
    )


def file_of(project: Workspace, run: Run, name: str) -> Path:
    return project.root / MATCHING_FOLDER / run.id / name


def table_of(path: Path) -> dict[str, dict[str, str]]:
    """Read the table of what became of every thing, by the name of the thing and its ontology."""

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    return {f"{row['ontology']}:{row['name']}": row for row in rows}


# ----- a whole run ----------------------------------------------------------------------


def test_a_run_matches_into_one_alignment_and_finds_what_no_name_says(project: Workspace) -> None:
    record, _ = a_whole_run(project)

    assert record.outcome == "finished", record.problem
    (alignment,) = alignments(project)
    assert pairs(alignment) == ["Hand=Hand", "Elbows=Elbow", "Digit=Finger"]
    # The second look put Digit beside Finger, since the hands above them are a pair.
    looked = next(c for step in record.steps for c in step.calls if c.name == "find_missing")
    assert "  Digit: Finger  (below Hand = Hand)" in looked.answer


def test_the_run_says_at_its_end_how_often_it_asked_and_which_files_it_made(
    project: Workspace,
) -> None:
    record, _ = a_whole_run(project)

    (alignment,) = alignments(project)
    assert record.notes[0] == (
        "Asked the judging model 2 times; 0 answers were there already. 3 pairs in "
        f"{alignment.id}, 0 of them not sure."
    )
    assert record.files == [
        f"matching/{record.id}/notes.md",
        f"matching/{record.id}/considered.tsv",
    ]
    shown = runner.invoke(app, ["run", "show", record.id, "--project", str(project.root)])
    assert f"matching/{record.id}/notes.md" in shown.output


def test_what_is_counted_are_the_requests(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrong = calls((ANSWER, {"things": "nothing to read"}))
    none = calls((ANSWER, {"things": [{"thing": 1, "candidates": []}]}))
    the_model_is(monkeypatch, ScriptedProvider([wrong, none]))

    record, _ = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        ("give_up", {"reason": "Enough."}),
    )

    assert record.notes[0].startswith("Asked the judging model 2 times for 1 answer;")


# ----- the two files --------------------------------------------------------------------


def test_the_notes_hold_the_task_each_note_with_its_time_and_how_the_run_ended(
    project: Workspace,
) -> None:
    record, _ = a_whole_run(project)

    text = file_of(project, record, "notes.md").read_text(encoding="utf-8")
    assert text.startswith(f"# Notes of the large-matcher, run {record.id}\n")
    assert "> Match body with anatomy.\n" in text
    assert re.search(r"\n## \d\d:\d\d\n\nPlan: everything in one go, it is small\.\n", text)
    assert text.index("Plan: everything") < text.index("Digit is their Finger")
    (alignment,) = alignments(project)
    assert f"The run ended: finished. The pairs are in alignment {alignment.id}." in text


def test_the_table_says_what_became_of_every_thing_of_both_ontologies(project: Workspace) -> None:
    record, _ = a_whole_run(project)

    table = table_of(file_of(project, record, "considered.tsv"))
    assert {name: row["what became of it"] for name, row in table.items()} == {
        "body:Hand": "clear",
        "body:Elbows": "matched",
        "body:Digit": "matched",
        "body:Zyx": "nothing like it",
        "anatomy:Hand": "clear",
        "anatomy:Elbow": "matched",
        "anatomy:Finger": "matched",
        "anatomy:Kneecap": "no partner",
        "anatomy:Liver": "no partner",
    }
    assert table["body:Elbows"]["partner"] == "Elbow"
    assert table["body:Elbows"]["confidence"] == "0.80"
    assert table["body:Elbows"]["best candidates"].split(" ")[1].startswith("Elbow")


def test_the_table_is_there_while_the_run_goes_on(project: Workspace) -> None:
    seen: list[str] = []

    def look() -> Reply:
        (table,) = (project.root / MATCHING_FOLDER).glob("*/considered.tsv")
        seen.append(table_of(table)["body:Digit"]["what became of it"])
        return ("give_up", {"reason": "Only a look."})

    run_it(project, ("match_ontologies", {**BOTH, "method": "grouped"}), look)

    assert seen == ["nothing like it"]


def test_a_file_that_is_there_is_left_alone_and_the_new_one_gets_another_name(
    project: Workspace,
) -> None:
    theirs: list[Path] = []

    def put_a_file_there() -> Reply:
        # Somebody puts a file of that name into the folder of the run.
        (folder,) = (project.root / MATCHING_FOLDER).iterdir()
        for name in ("considered.tsv", "considered-" + _today() + ".tsv"):
            theirs.append(folder / name)
            theirs[-1].write_text("mine", encoding="utf-8")
        return ("match_ontologies", {**BOTH, "method": "grouped"})

    record, _ = run_it(project, put_a_file_there, ("give_up", {"reason": "Enough."}))

    assert [file.read_text(encoding="utf-8") for file in theirs] == ["mine", "mine"]
    assert record.files[1] == f"matching/{record.id}/considered-{_today()}-2.tsv"
    assert "body:Hand" in table_of(project.root / record.files[1])


def _today() -> str:
    from datetime import datetime

    return f"{datetime.now().astimezone():%Y-%m-%d}"


@pytest.mark.parametrize("inside", [False, True], ids=["elsewhere", "the hidden workspace"])
def test_a_folder_that_is_a_link_is_refused_and_nothing_is_made_behind_it(
    project: Workspace, tmp_path_factory: pytest.TempPathFactory, inside: bool
) -> None:
    behind = project.space if inside else tmp_path_factory.mktemp("elsewhere")
    (project.root / MATCHING_FOLDER).symlink_to(behind)

    record, agent = run_it(project, ("give_up", {"reason": "Never reached."}))

    assert record.outcome == "error"
    assert "the notes cannot be kept in matching/" in record.problem
    assert "run it without notes: --no-notes" in record.problem
    assert agent.sent == []
    # Not a file, and not an empty folder either.
    assert not [path for path in behind.iterdir() if path.name == record.id]


def test_when_the_folder_is_moved_away_and_a_link_left_no_note_follows_it(
    project: Workspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere") / "moved"

    def move_it() -> Reply:
        folder = project.root / MATCHING_FOLDER
        folder.rename(elsewhere)
        folder.symlink_to(elsewhere)
        return ("add_note", {"text": "Where does this go?"})

    record, agent = run_it(
        project,
        move_it,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        ("give_up", {"reason": "Enough."}),
    )

    (refused,) = agent.sent[1].answers
    assert "it is not inside the project folder" in refused.text
    # The run goes on and matches, and nothing more was written over there.
    assert record.outcome == "gave up"
    assert len(alignments(project)) == 1
    (notes,) = elsewhere.rglob("*.*")
    assert "Where does this go?" not in notes.read_text(encoding="utf-8")
    assert "The run ended" not in notes.read_text(encoding="utf-8")


@pytest.mark.parametrize("how", ["put in its place", "changed"])
def test_a_table_that_the_user_put_there_or_changed_is_not_written_over(
    project: Workspace, how: str
) -> None:
    def the_users() -> Reply:
        (table,) = (project.root / MATCHING_FOLDER).glob("*/considered.tsv")
        if how == "changed":
            with table.open("a", encoding="utf-8") as file:
                file.write("my remark\n")
        else:
            table.unlink()
            table.write_text("my remark\n", encoding="utf-8")
        return ("match_ontologies", {**BOTH, "method": "grouped"})

    match_hand = {**BOTH, "method": "grouped", "source_root": "Hand"}
    record, _ = run_it(
        project, ("match_ontologies", match_hand), the_users, ("give_up", {"reason": "Enough."})
    )

    theirs = file_of(project, record, "considered.tsv")
    assert theirs.read_text(encoding="utf-8").endswith("my remark\n")
    assert record.files[1] == f"matching/{record.id}/considered-{_today()}.tsv"
    assert "my remark" not in (project.root / record.files[1]).read_text(encoding="utf-8")


def test_the_user_may_write_into_the_notes_while_the_run_goes_on(project: Workspace) -> None:
    def write_something() -> Reply:
        (notes,) = (project.root / MATCHING_FOLDER).glob("*/notes.md")
        text = notes.read_text(encoding="utf-8")
        # An editor writes the file anew.
        notes.unlink()
        notes.write_text(text + "\nMine: look at the hands.\n", encoding="utf-8")
        return ("add_note", {"text": "Hands are done."})

    record, _ = run_it(project, write_something, ("give_up", {"reason": "Enough."}))

    text = file_of(project, record, "notes.md").read_text(encoding="utf-8")
    assert text.index("Mine: look at the hands.") < text.index("Hands are done.")
    assert record.files == [f"matching/{record.id}/notes.md"]


@pytest.mark.parametrize("by", ["another file", "a link"])
def test_another_file_in_the_place_of_the_notes_is_not_added_to(
    project: Workspace, tmp_path_factory: pytest.TempPathFactory, by: str
) -> None:
    theirs = tmp_path_factory.mktemp("theirs") / "diary.md"
    theirs.write_text("# My diary\n", encoding="utf-8")

    def put_it_there() -> Reply:
        (notes,) = (project.root / MATCHING_FOLDER).glob("*/notes.md")
        notes.unlink()
        if by == "a link":
            # Inside the project, so that the place itself is a good one.
            inside = project.root / "diary.md"
            inside.write_text(f"# Notes of the large-matcher, run {notes.parent.name}\n", "utf-8")
            notes.symlink_to(inside)
        else:
            notes.write_text("# My diary\n", encoding="utf-8")
        return ("add_note", {"text": "Hands are done."})

    record, _ = run_it(project, put_it_there, ("give_up", {"reason": "Enough."}))

    theirs_now = (project.root / MATCHING_FOLDER / record.id / "notes.md").read_text("utf-8")
    assert "Hands are done." not in theirs_now
    assert record.files == [f"matching/{record.id}/notes-{_today()}.md"]
    assert "Hands are done." in (project.root / record.files[0]).read_text(encoding="utf-8")


# ----- trouble with the files ------------------------------------------------------------


def test_a_file_where_the_folder_should_be_is_said_and_is_no_traceback(project: Workspace) -> None:
    (project.root / MATCHING_FOLDER).write_text("a list of mine", encoding="utf-8")

    record, _ = run_it(project, ("give_up", {"reason": "Never reached."}))

    assert record.outcome == "error"
    assert "run it without notes: --no-notes" in record.problem
    assert (project.root / MATCHING_FOLDER).read_text(encoding="utf-8") == "a list of mine"


def test_a_file_in_the_place_of_the_runs_own_folder_is_said(project: Workspace) -> None:
    (project.root / MATCHING_FOLDER).mkdir()
    (project.root / MATCHING_FOLDER / "r-1").write_text("mine", encoding="utf-8")

    with pytest.raises(NotesError, match="matching/r-1 is there already, and is no folder"):
        NoteTaker(
            project,
            agent="large-matcher",
            run="r-1",
            caller="me",
            goal="-",
            goes_on_with=frozenset(),
        )


def test_a_table_that_cannot_be_written_does_not_end_the_run(
    project: Workspace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(_path: Path, _content: bytes) -> None:
        raise OSError(28, "No space left on device")

    def the_disk_is_full() -> Reply:
        monkeypatch.setattr("semantic_agent.agents.notetaker.write_safely", full)
        return on_the_alignment(project, "match_ontologies", **BOTH, method="grouped")()

    match_hand = {**BOTH, "method": "grouped", "source_root": "Hand"}
    with caplog.at_level("DEBUG", logger="semantic_agent"):
        record, _ = run_it(
            project,
            ("match_ontologies", match_hand),
            the_disk_is_full,
            on_the_alignment(project, "find_missing"),
            finish(project),
        )

    assert record.outcome == "finished", record.problem
    assert pairs(alignments(project)[0]) == ["Hand=Hand", "Elbows=Elbow"]
    assert "the table of run" in caplog.text
    # The last note is written all the same.
    notes = file_of(project, record, "notes.md").read_text(encoding="utf-8")
    assert "The run ended: finished." in notes


def test_records_of_others_that_cannot_be_read_do_not_end_the_run(project: Workspace) -> None:
    for folder, name in ((project.alignments_dir, "a-"), (project.judgments_dir, "j-")):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}0123456789.json").write_text("spoiled", encoding="utf-8")

    record, _ = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        ("give_up", {"reason": "Enough."}),
    )

    assert record.outcome == "gave up"
    assert "body:Hand" in table_of(file_of(project, record, "considered.tsv"))
    assert "The pairs are in alignment a-" in file_of(project, record, "notes.md").read_text(
        "utf-8"
    )


def test_the_notes_of_a_run_that_was_killed_are_found_by_the_next(project: Workspace) -> None:
    class Killed(BaseException):
        """What ends the program at once, with no time to close anything."""

    def killed() -> Reply:
        raise Killed

    with pytest.raises(Killed):
        run_it(
            project,
            ("add_note", {"text": "Hands first."}),
            ("match_ontologies", {**BOTH, "method": "grouped"}),
            killed,
        )
    id_ = alignments(project)[0].id

    _, agent = run_it(
        project, ("give_up", {"reason": "Enough."}), goal=f"Go on with {id_}, please."
    )

    assert "Hands first." in agent.sent[0].text


def test_an_alignment_that_comes_after_the_table_is_written_down_at_once_too(
    project: Workspace,
) -> None:
    seen: list[set[str]] = []

    def look() -> Reply:
        seen.append({one.alignment for one in recorded_files(project)})
        return ("give_up", {"reason": "Only a look."})

    run_it(
        project,
        # Zyx has no partner: there is a table now, and no alignment yet.
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Zyx"}),
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        look,
    )

    assert seen == [{alignments(project)[0].id}]


def test_only_the_notes_about_the_alignment_that_is_gone_on_with_are_given(
    project: Workspace,
) -> None:
    for note in ("About the first.", "About the second."):
        run_it(
            project,
            ("add_note", {"text": note}),
            ("match_ontologies", {**BOTH, "method": "grouped"}),
            ("give_up", {"reason": "Enough."}),
        )
    first, _second = alignments(project)

    _, agent = run_it(project, ("give_up", {"reason": "Enough."}), goal=f"Go on with {first.id}.")

    assert "About the first." in agent.sent[0].text
    assert "About the second." not in agent.sent[0].text


def test_the_notes_name_the_alignment_that_was_handed_in(project: Workspace) -> None:
    for _ in range(2):
        run_it(
            project,
            ("match_ontologies", {**BOTH, "method": "grouped"}),
            ("give_up", {"reason": "Enough."}),
        )
    older, newer = alignments(project)

    record, _ = run_it(
        project,
        ("find_missing", {"alignment": older.id}),
        (FINISH, {"summary": "Both looked at.", "alignment": older.id}),
        goal=f"Go on with {older.id} or {newer.id}.",
    )

    assert record.outcome == "finished", record.problem
    notes = file_of(project, record, "notes.md").read_text(encoding="utf-8")
    assert f"The pairs are in alignment {older.id}." in notes
    # The record names both: the notes may be about either.
    about = {one.alignment for one in recorded_files(project) if one.run == record.id}
    assert about == {older.id, newer.id}


def test_the_table_counts_an_alignment_that_was_made_in_the_other_order_too(
    project: Workspace,
) -> None:
    the_other_way = {"source": "anatomy", "target": "body", "method": "grouped"}
    record, _ = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Hand"}),
        ("match_ontologies", {**the_other_way, "target_root": "Elbows"}),
        ("give_up", {"reason": "Enough."}),
    )

    table = table_of(file_of(project, record, "considered.tsv"))
    assert table["body:Hand"]["partner"] == "Hand"
    assert table["body:Elbows"]["partner"] == "Elbow"


def test_a_relation_from_the_other_order_is_turned_round_for_the_table(
    project: Workspace, judging: Knowing
) -> None:
    # Elbows is narrower than Elbow, so seen from anatomy Elbow is broader. The table is
    # written for body to anatomy, since that is the alignment that was worked on last.
    judging.known["Elbows"] = ("Elbow", "narrower", True)
    the_other_way = {"source": "anatomy", "target": "body", "method": "grouped"}

    record, _ = run_it(
        project,
        ("match_ontologies", {**the_other_way, "target_root": "Elbows"}),
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Hand"}),
        ("give_up", {"reason": "Enough."}),
    )

    table = table_of(file_of(project, record, "considered.tsv"))
    assert (table["body:Elbows"]["relation"], table["body:Elbows"]["partner"]) == ("<", "Elbow")


def test_the_table_names_a_partner_that_a_judgment_chose_and_nobody_kept(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask_about_digit() -> Reply:
        chosen = {"candidate": 1, "sure": True, "confidence": 0.9, "reason": "-"}
        the_model_is(monkeypatch, ScriptedProvider([calls((ANSWER, chosen))]))
        question = {"entity": "Digit", "candidates": ["Finger"], "doubt": "No name says it."}
        return ("judge_pairs", {**BOTH, "questions": [question]})

    record, _ = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Elbows"}),
        ask_about_digit,
        ("give_up", {"reason": "Enough."}),
    )

    row = table_of(file_of(project, record, "considered.tsv"))["body:Digit"]
    assert (row["what became of it"], row["partner"], row["confidence"]) == (
        "chosen, not kept",
        "Finger",
        "",
    )


def test_the_table_reads_every_relation_from_its_own_side(
    project: Workspace, judging: Knowing
) -> None:
    judging.known["Elbows"] = ("Elbow", "narrower", True)

    record, _ = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        ("give_up", {"reason": "Enough."}),
    )

    table = table_of(file_of(project, record, "considered.tsv"))
    assert (table["body:Elbows"]["relation"], table["body:Elbows"]["partner"]) == ("<", "Elbow")
    assert (table["anatomy:Elbow"]["relation"], table["anatomy:Elbow"]["partner"]) == (
        ">",
        "Elbows",
    )


# ----- who may write into the notes -----------------------------------------------------


def test_only_the_large_matcher_has_the_tool_and_no_chat_program_is_offered_it() -> None:
    assert [a.name for a in AGENTS.values() if "add_note" in a.tools] == ["large-matcher"]
    assert "add_note" in NOT_OFFERED


@pytest.mark.parametrize("caller", ["command line", "agent assistant, run r-0000000000"])
def test_everybody_else_is_refused(project: Workspace, caller: str) -> None:
    result = default_registry().run(
        ToolContext(workspace=project, caller=caller), "add_note", {"text": "Mine."}
    )

    assert not result.ok
    assert "only the large matcher adds notes" in result.text
    assert not (project.root / MATCHING_FOLDER).exists()


def test_a_person_who_tries_the_tool_by_hand_is_refused_too(project: Workspace) -> None:
    words = ["tool", "run", "add_note", "text=Mine."]
    result = runner.invoke(app, [*words, "--project", str(project.root)])

    assert result.exit_code == 1
    assert "only the large matcher adds notes" in result.output


def test_the_agent_names_no_file_and_cannot_write_an_endless_note(project: Workspace) -> None:
    record, _ = run_it(
        project,
        ("add_note", {"text": "Mine.", "file": "body.ttl"}),
        ("add_note", {"text": "x" * 5_001}),
        ("add_note", {"text": "  "}),
        ("give_up", {"reason": "Enough."}),
    )

    answers = [call.answer for step in record.steps[:3] for call in step.calls]
    assert "file: Extra inputs are not permitted" in answers[0]
    assert "one has at most 5000" in answers[1]
    assert "the note is empty" in answers[2]
    assert (project.root / "body.ttl").read_text(encoding="utf-8") == BODY


def test_when_the_run_has_ended_its_files_are_files_like_any_other(project: Workspace) -> None:
    record, _ = a_whole_run(project)
    notes = f"matching/{record.id}/notes.md"
    edit = {"file": notes, "edits": [{"old": "Plan: everything", "new": "Plan: all"}]}
    context = ToolContext(workspace=project, caller="agent assistant, run r-1", mode="manual")

    # An assistant reads them freely, and changes them only after the user's yes.
    read = default_registry().run(context, "read_file", {"file": notes})
    without = default_registry().run(context, "edit_file", edit)
    from dataclasses import replace

    with_yes = default_registry().run(replace(context, ask=lambda _q: "yes"), "edit_file", edit)

    assert "Plan: everything" in read.text
    assert not without.ok
    assert with_yes.ok, with_yes.text
    assert "Plan: all" in (project.root / notes).read_text(encoding="utf-8")


def test_the_files_are_recorded_as_the_large_matchers(project: Workspace) -> None:
    record, _ = a_whole_run(project)

    (alignment,) = alignments(project)
    kept = json.loads((project.space / RECORD_FILE).read_text(encoding="utf-8"))
    assert [(one["file"], one["agent"], one["run"], one["alignment"]) for one in kept["files"]] == [
        (file, "large-matcher", record.id, alignment.id) for file in record.files
    ]


# ----- the check at the end -------------------------------------------------------------


def test_a_result_is_not_taken_before_the_run_looked_at_what_is_missing(
    project: Workspace,
) -> None:
    record, agent = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        finish(project),
        on_the_alignment(project, "find_missing"),
        finish(project),
    )

    assert record.outcome == "finished"
    (refused,) = agent.sent[2].answers
    assert "call find_missing with alignment a-" in refused.text


def test_for_what_was_not_looked_at_there_must_be_a_reason_and_the_program_says_what_it_is(
    project: Workspace,
) -> None:
    record, agent = run_it(
        project,
        # Only the part below Hand.
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Hand"}),
        on_the_alignment(project, "find_missing"),
        finish(project),
        finish(project, why_not_looked_at="The task is about hands."),
    )

    left = "2 of the 4 classes and properties of 'body': of part 1, 2 of 4"
    (refused,) = agent.sent[3].answers
    assert f"these were not looked at: {left}. Match them, or say why not" in refused.text
    assert record.outcome == "finished"
    assert record.result is not None
    assert record.result["why_not_looked_at"] == "The task is about hands."
    # Not the agent's word: the program's.
    assert record.result["not_looked_at"] == left
    table = table_of(file_of(project, record, "considered.tsv"))
    assert table["body:Elbows"]["what became of it"] == "not looked at yet"


def test_the_agent_cannot_say_itself_what_was_not_looked_at(project: Workspace) -> None:
    _, agent = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        on_the_alignment(project, "find_missing"),
        finish(project, not_looked_at="nothing"),
        ("give_up", {"reason": "Enough."}),
    )

    (refused,) = agent.sent[3].answers
    assert "not_looked_at: Extra inputs are not permitted" in refused.text


def test_where_everything_was_looked_at_nothing_is_added_to_the_result(project: Workspace) -> None:
    record, _ = a_whole_run(project)

    assert record.result is not None
    assert "not_looked_at" not in record.result


def test_a_look_before_the_last_matching_is_not_the_one_at_the_end(project: Workspace) -> None:
    match_hand = {**BOTH, "method": "grouped", "source_root": "Hand"}
    record, agent = run_it(
        project,
        ("match_ontologies", match_hand),
        on_the_alignment(project, "find_missing"),
        on_the_alignment(project, "match_ontologies", **BOTH, method="grouped"),
        finish(project),
        # A dry run matches nothing, so the look after it would do too.
        on_the_alignment(project, "find_missing"),
        on_the_alignment(project, "match_ontologies", **BOTH, method="grouped", dry_run=True),
        finish(project),
    )

    (refused,) = agent.sent[4].answers
    assert "after your last matching" in refused.text
    assert record.outcome == "finished"


def test_an_empty_summary_is_not_taken_when_going_on_either(project: Workspace) -> None:
    run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        ("give_up", {"reason": "No time left."}),
    )
    id_ = alignments(project)[0].id

    _, agent = run_it(
        project,
        (FINISH, {"summary": " ", "alignment": id_}),
        ("give_up", {"reason": "Enough."}),
        goal=f"Go on with {id_}.",
    )

    (refused,) = agent.sent[1].answers
    assert "the summary is empty" in refused.text


def test_an_alignment_that_was_deleted_while_the_run_went_on_is_said(project: Workspace) -> None:
    run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        ("give_up", {"reason": "No time left."}),
    )
    id_ = alignments(project)[0].id

    def delete_it() -> Reply:
        AlignmentStore(project.alignments_dir).path_of(id_).unlink()
        return (FINISH, {"summary": "Done.", "alignment": id_})

    record, agent = run_it(
        project, delete_it, ("give_up", {"reason": "It is gone."}), goal=f"Go on with {id_}."
    )

    (refused,) = agent.sent[1].answers
    assert "was it deleted while you worked?" in refused.text
    assert record.outcome == "gave up"


# ----- without notes --------------------------------------------------------------------


def test_without_notes_there_are_no_files_no_tools_for_them_and_no_check(
    project: Workspace,
) -> None:
    record, agent = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped"}),
        finish(project),
        notes=False,
    )

    assert record.outcome == "finished"
    assert record.files == []
    assert not (project.root / MATCHING_FOLDER).exists()
    assert not (project.space / RECORD_FILE).exists()
    assert not {"add_note", "find_missing"} & {tool.name for tool in agent.tools}
    assert "add_note" not in agent.instructions
    assert "find_missing" not in agent.instructions


@pytest.mark.parametrize("off", ["add_note", "find_missing"])
def test_with_one_of_its_tools_switched_off_there_are_no_notes_at_all(
    project: Workspace, off: str
) -> None:
    (project.space / "switches.toml").write_text(f'[tools]\n{off} = "off"\n', encoding="utf-8")

    record, agent = run_it(
        project,
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Hand"}),
        finish(project),
    )

    # As with --no-notes: it is not told of what it does not have.
    assert record.outcome == "finished", record.problem
    assert record.files == []
    assert "add_note" not in agent.instructions
    assert "find_missing" not in agent.instructions


def test_a_note_after_the_end_of_the_run_is_refused(project: Workspace) -> None:
    taker = NoteTaker(
        project, agent="large-matcher", run="r-1", caller="me", goal="-", goes_on_with=frozenset()
    )
    taker.close("finished")

    with pytest.raises(NotesError, match="the run has ended, and its notes are closed"):
        taker.add("One more thing.")


def test_the_option_is_for_the_large_matcher_only(project: Workspace) -> None:
    words = ["agent", "run", "explorer", "Which classes are there?", "--no-notes"]

    result = runner.invoke(app, [*words, "--project", str(project.root)])

    assert result.exit_code == 1
    assert "--no-notes is for the large-matcher only: 'explorer' keeps no notes" in result.output


# ----- going on with an earlier run -----------------------------------------------------


def test_a_later_run_goes_on_with_an_alignment_that_its_task_names(project: Workspace) -> None:
    first, _ = run_it(
        project,
        ("add_note", {"text": "Hands first. Elbows are still to do."}),
        ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Hand"}),
        ("give_up", {"reason": "No time left."}),
    )
    (before,) = alignments(project)
    assert pairs(before) == ["Hand=Hand"]

    second, agent = run_it(
        project,
        on_the_alignment(project, "match_ontologies", **BOTH, method="grouped"),
        on_the_alignment(project, "find_missing"),
        finish(project),
        goal=f"Go on with {before.id}.",
    )

    assert second.outcome == "finished", second.problem
    (after,) = alignments(project)
    assert after.id == before.id
    assert pairs(after) == ["Hand=Hand", "Elbows=Elbow"]
    # It was given what the first run noted, and keeps notes of its own.
    assert "Hands first. Elbows are still to do." in agent.sent[0].text
    assert first.files[0] != second.files[0]
    assert "Elbows are still" not in (project.root / second.files[0]).read_text(encoding="utf-8")


def test_an_alignment_that_somebody_else_made_is_not_gone_on_with(project: Workspace) -> None:
    at = ["--project", str(project.root)]
    runner.invoke(app, ["alignment", "save", "body", "anatomy", "Hand=Hand", *at])
    (theirs,) = alignments(project)

    record, _ = run_it(
        project,
        on_the_alignment(project, "match_ontologies", **BOTH, method="grouped"),
        ("give_up", {"reason": "It is not mine."}),
        goal=f"Go on with {theirs.id}.",
    )

    assert f"alignment {theirs.id} was not made here" in record.steps[0].calls[0].answer
    assert alignments(project) == [theirs]


# ----- what it may take, and what is said before ----------------------------------------


def test_it_has_limits_of_its_own_which_a_run_can_change() -> None:
    large, small = AGENTS["large-matcher"], AGENTS["matcher"]
    settings = AgentsConfig(max_steps=24, max_seconds=600)

    assert limits_of_the_run(large, settings, None, None) == Limits(300, 21_600)
    assert limits_of_the_run(large, settings, 500, 43_200) == Limits(500, 43_200)
    assert limits_of_the_run(small, settings, None, None) == Limits(24, 600)


def test_a_time_is_written_as_a_person_says_it() -> None:
    assert [time_in_words(s) for s in (21_600, 3_600, 5_400, 45, 0.5)] == [
        "6 hours",
        "1 hour",
        "90 minutes",
        "45 seconds",
        "0.5 seconds",
    ]


def test_the_command_says_what_the_run_may_take_before_anything_is_asked(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = ScriptedProvider([calls(("give_up", {"reason": "Enough."}))])
    monkeypatch.setattr("semantic_agent.cli_agent.provider_for", lambda _c, *, report: agent)

    words = ["agent", "run", "large-matcher", "Match body with anatomy."]
    result = runner.invoke(app, [*words, "--project", str(project.root)])

    assert (
        "At most 300 steps and 6 hours. Beside its own steps it asks the model for judgments, at "
        "most 50 new requests in each call of a matching tool." in result.output
    )


def test_in_a_chat_the_question_says_it_too(project: Workspace) -> None:
    asked: list[str] = []

    def ask(question: Any) -> str:
        asked.append(question.line)
        return "no"

    context = ToolContext(workspace=project, caller="chat", mode="manual", ask=ask)
    goal = {"agent": "large-matcher", "goal": "Match body with anatomy."}
    default_registry().run(context, "run_agent", goal)

    assert "up to 300 steps and 21600 seconds. Beside its own steps it asks" in asked[0]


@pytest.mark.parametrize("tool", ["match_ontologies", "judge_candidates"])
def test_which_model_judges_and_how_much_is_not_the_agents_to_set(
    project: Workspace, judging: Knowing, tool: str
) -> None:
    method = {"method": "grouped"} if tool == "match_ontologies" else {}
    record, agent = run_it(
        project,
        (tool, {**BOTH, **method, "max_judgments": 5_000}),
        (tool, {**BOTH, **method, "model": "openai"}),
        ("give_up", {"reason": "Enough."}),
    )

    (shown,) = [one for one in agent.tools if one.name == tool]
    assert not {"model", "effort", "max_judgments", "anew"} & set(shown.schema["properties"])
    assert {"source_part", "target_part"} <= set(shown.schema["properties"])
    told = [step.calls[0].answer for step in record.steps[:2]]
    assert f"'max_judgments' of '{tool}' is not one of your arguments" in told[0]
    assert f"'model' of '{tool}' is not one of your arguments" in told[1]
    assert judging.sent == []


def test_a_run_finds_the_candidates_of_the_whole_once(
    project: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(DETAIL, logger="semantic_agent"):
        run_it(
            project,
            ("find_parts", BOTH),
            ("match_ontologies", {**BOTH, "method": "grouped", "source_root": "Hand"}),
            on_the_alignment(project, "find_missing"),
            finish(project, why_not_looked_at="The rest."),
        )

    # For the list of parts, the table and the check at the end together.
    whole = "candidates by letters for 'body' in 'anatomy': 4 things"
    assert sum(line.startswith(whole) for line in caplog.messages) == 1


# ----- the debug log --------------------------------------------------------------------


def test_the_debug_log_says_where_the_notes_are_and_never_what_is_in_them(
    project: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("DEBUG", logger="semantic_agent"):
        record, _ = a_whole_run(project)

    log = "\n".join(caplog.messages)
    assert f"run {record.id} keeps its notes in matching/{record.id}/notes.md" in log
    assert f"run {record.id} added a note of 40 characters" in log
    assert 'add_note {"text": "(40 characters)"}' in log
    assert "what became of 'body' and 'anatomy'" in log
    # Neither note, in any line of the less detailed log.
    assert "Plan: everything" not in log
    assert "Digit is their Finger" not in log


def test_the_record_of_files_survives_files_that_were_deleted(project: Workspace) -> None:
    first, _ = a_whole_run(project)
    (alignment,) = alignments(project)
    (project.root / first.files[0]).unlink()

    second, agent = run_it(
        project, ("give_up", {"reason": "Enough."}), goal=f"Go on with {alignment.id}."
    )

    assert "Notes of earlier runs" not in agent.sent[0].text
    assert [one.run for one in recorded_files(project)] == [
        first.id,
        first.id,
        # (It called no tool that says something about the things, so it has no table.)
        second.id,
    ]


# ----- what it is told ----------------------------------------------------------------------


def test_the_call_that_the_list_of_parts_names_matches_that_part(project: Workspace) -> None:
    # As the agent would do it: read the last lines of the list, and make that call. The task
    # names the larger ontology first, so the part that is asked about is of the second.
    record, _ = run_it(
        project,
        ("find_parts", {"source": "anatomy", "target": "body"}),
        (
            "match_ontologies",
            {"source": "anatomy", "target": "body", "method": "grouped", "target_part": 1},
        ),
        ("give_up", {"reason": "Enough."}),
        goal="Match anatomy with body.",
    )

    told = record.steps[0].calls[0].answer
    assert "source 'anatomy', target 'body', method 'grouped' and target_part set to" in told
    (alignment,) = alignments(project)
    assert (alignment.source, alignment.target) == ("anatomy", "body")
    assert pairs(alignment) == ["Hand=Hand", "Elbow=Elbows"]


def test_it_is_told_of_one_method_and_of_one_place_for_what_it_learns() -> None:
    told = instructions_for("large-matcher", notes=True)

    assert 'the method "grouped", and only this method' in told
    assert "stays in the alignment, marked as not sure" in told
    assert "say that you read a pair only if you read both things with describe_entity" in told
    assert "Only `finish` stands alone in its reply" in told
    assert "write_block" not in AGENTS["large-matcher"].tools
    assert "write_block" in AGENTS["matcher"].tools


def test_it_is_told_only_of_tools_that_it_has_with_notes_and_without() -> None:
    every_tool = {tool.name for tool in default_registry().all()}
    agent = AGENTS["large-matcher"]

    for notes in (True, False):
        told = instructions_for(agent.name, notes=notes)
        named = {name for name in every_tool if re.search(rf"\b{name}\b", told)}
        its_own = set(agent.tools) - (set() if notes else set(agent.tools_for_notes))
        assert named <= its_own


def test_no_tool_says_the_same_thing_twice() -> None:
    # Ten words in a row that come again in the same description are a slip of the pen.
    for tool in default_registry().all():
        words = tool.description.split()
        tens = [" ".join(words[i : i + 10]) for i in range(len(words) - 9)]
        again = {ten for ten in tens if tens.count(ten) > 1}
        assert not again, f"{tool.name}: {sorted(again)[0]}"
