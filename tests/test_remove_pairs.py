"""Tests for taking pairs out of an alignment, and for deleting a whole one.

A person removes pairs with ``alignment remove ID PAIR...``, an agent with
the tool ``remove_pairs``; a person alone deletes a whole alignment, with
``alignment delete ID``. These tests go through how a pair is named, what
is left afterwards, what is refused and that nothing is lost then, who may
remove from what, the question before deleting, and the debug log.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.alignments import Alignment, AlignmentStore, NewPair, keep_alignment
from semantic_agent.cli import app
from semantic_agent.cli_chat import run_command_in_chat
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import COMMANDS_WITHOUT_A_TOOL, MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
CMT_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/cmt#> .

:Author a owl:Class ; rdfs:label "Autorin"@de .
:Paper a owl:Class .
:Review a owl:Class .
"""
)
CONFERENCE_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/conference#> .

:Writer a owl:Class .
:Contribution a owl:Class .
:Report a owl:Class .
"""
)
CMT = "http://example.org/cmt#"
CONFERENCE = "http://example.org/conference#"


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project with two small ontologies about conferences, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.cmt]\nsource = "cmt.ttl"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n',
    )
    return Workspace.load(tmp_path)


def an_alignment(project: Workspace, made_by: str = "run 1") -> str:
    """Keep an alignment of three pairs, made by the agent of "run 1", and return its id."""

    pairs = [("Author", "Writer"), ("Paper", "Contribution"), ("Review", "Report")]
    return keep_alignment(
        project,
        "cmt",
        "conference",
        [NewPair(source=CMT + one, target=CONFERENCE + other) for one, other in pairs],
        method="by an agent",
        created_by=made_by,
    ).id


def remove(project: Workspace, id_: str, *pairs: int | str, caller: str = "run 1") -> ToolResult:
    """Remove pairs as an agent does; ``caller`` says in which run."""

    context = ToolContext(workspace=project, caller=caller)
    return default_registry().run(context, "remove_pairs", {"alignment": id_, "pairs": list(pairs)})


def the_only(project: Workspace) -> Alignment:
    (alignment,) = AlignmentStore(project.alignments_dir).all()
    return alignment


def names(project: Workspace) -> list[str]:
    """The pairs of the one alignment, each as ``Author=Writer``."""

    return [
        f"{pair.source.split('#')[1]}={pair.target.split('#')[1]}"
        for pair in the_only(project).pairs
    ]


def decide(project: Workspace, number: int, status: str) -> None:
    """Write into the alignment that somebody decided about one of its pairs."""

    alignment = the_only(project)
    pairs = list(alignment.pairs)
    pairs[number - 1] = pairs[number - 1].model_copy(update={"status": status})
    AlignmentStore(project.alignments_dir).save(
        alignment.model_copy(update={"pairs": tuple(pairs)})
    )


def log_of(project: Workspace) -> str:
    (log_file,) = (project.cache_dir / "logs").glob("*.log")
    return log_file.read_text(encoding="utf-8")


# ----- what is removed ------------------------------------------------------------------


def test_a_pair_is_removed_by_its_number_and_the_ones_after_it_move_up(
    project: Workspace,
) -> None:
    id_ = an_alignment(project)

    result = remove(project, id_, 2)

    assert result.ok
    assert result.text == (
        f"Removed 1 pair from alignment {id_}. It has 2 pairs now. Taken out:\n"
        "  2  Paper = Contribution\n"
        "The pairs after that have moved up and have new numbers: show_alignment gives them."
    )
    assert names(project) == ["Author=Writer", "Review=Report"]
    assert the_only(project).id == id_


@pytest.mark.parametrize(
    "named",
    [
        pytest.param("Author=Writer", id="the ends of the two IRIs"),
        pytest.param("author = writer", id="in small letters, with spaces"),
        pytest.param("Autorin=Writer", id="a label"),
        pytest.param(f"{CMT}Author={CONFERENCE}Writer", id="the two IRIs"),
        pytest.param("1", id="the number, written as a text"),
    ],
)
def test_a_pair_is_removed_by_the_names_of_its_two_things(project: Workspace, named: str) -> None:
    id_ = an_alignment(project)

    assert remove(project, id_, named).ok

    assert names(project) == ["Paper=Contribution", "Review=Report"]


def test_the_numbers_of_one_call_are_those_from_before_it(project: Workspace) -> None:
    # 1 and 2, not 1 and then the second of those that are left. And a pair
    # that is named twice is removed once.
    id_ = an_alignment(project)

    result = remove(project, id_, 1, 2, "Author=Writer")

    assert "Removed 2 pairs" in result.text
    assert names(project) == ["Review=Report"]


def test_nothing_is_said_of_new_numbers_when_the_last_ones_are_removed(
    project: Workspace,
) -> None:
    id_ = an_alignment(project)

    assert "moved up" not in remove(project, id_, 2, 3).text


def test_a_removed_pair_can_be_added_again_with_another_relation(project: Workspace) -> None:
    id_ = an_alignment(project)
    remove(project, id_, "Paper=Contribution")

    default_registry().run(
        ToolContext(workspace=project, caller="run 1"),
        "add_pairs",
        {
            "alignment": id_,
            "pairs": [{"source": "Paper", "target": "Contribution", "relation": "narrower"}],
        },
    )

    assert names(project) == ["Author=Writer", "Review=Report", "Paper=Contribution"]
    assert the_only(project).pairs[-1].relation == "narrower"


def test_a_removed_pair_is_remembered_with_who_removed_it_until_it_is_added_again(
    project: Workspace,
) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]
    remove(project, id_, "Paper=Contribution", "Review=Report")

    short = runner.invoke(app, ["alignment", "show", id_, *at]).output
    full = runner.invoke(app, ["alignment", "show", id_, "--full", *at]).output
    runner.invoke(app, ["alignment", "add", id_, "Review=Report", *at])

    assert "Removed" not in short
    assert "Removed, and left out when it is matched again:" in full
    assert "    Paper = Contribution  by run 1, " in full
    # The one that was added by name is off the list; the other stays on it.
    (still,) = the_only(project).removed
    assert still.source == CMT + "Paper"


def test_a_pair_can_be_removed_when_its_ontology_has_left_the_project(project: Workspace) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]
    assert runner.invoke(app, ["remove", "cmt", *at]).exit_code == 0

    result = runner.invoke(app, ["alignment", "remove", id_, "Author=Writer", "2", *at])

    assert result.exit_code == 0, result.output
    assert names(project) == ["Review=Report"]


# ----- what is refused ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("named", "why"),
    [
        pytest.param(4, "has no pair 4; it has the pairs 1 to 3", id="a number too high"),
        pytest.param(0, "has no pair 0", id="nought"),
        pytest.param("Author=Report", "has no pair Author = Report", id="no such pair"),
        pytest.param("Author", "'Author' names no pair", id="one thing alone"),
    ],
)
def test_one_wrong_name_and_none_of_the_call_is_removed(
    project: Workspace, named: int | str, why: str
) -> None:
    id_ = an_alignment(project)

    result = remove(project, id_, 1, named)

    assert not result.ok
    assert why in result.text
    assert len(the_only(project).pairs) == 3


def test_names_that_fit_several_pairs_are_refused_with_their_numbers(tmp_path: Path) -> None:
    # Two classes of the first ontology have the same label.
    two_chairs = ':Chair a owl:Class ; rdfs:label "Head" .\n:Boss a owl:Class ; rdfs:label "Head" .'
    (tmp_path / "cmt.ttl").write_text(CMT_TTL + two_chairs, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.cmt]\nsource = "cmt.ttl"\n\n'
        '[ontologies.conference]\nsource = "conference.ttl"\n',
    )
    project = Workspace.load(tmp_path)
    id_ = keep_alignment(
        project,
        "cmt",
        "conference",
        [
            NewPair(source=CMT + name, target=CONFERENCE + "Writer")
            for name in ("Author", "Chair", "Boss")
        ],
        method="by an agent",
        created_by="run 1",
    ).id

    result = remove(project, id_, "Head=Writer")

    assert f"fits several pairs of alignment {id_}: 2, 3." in result.text
    assert len(the_only(project).pairs) == 3


@pytest.mark.parametrize("status", ["accepted", "rejected"])
def test_a_pair_that_somebody_decided_about_stays(project: Workspace, status: str) -> None:
    id_ = an_alignment(project)
    decide(project, 2, status)

    result = remove(project, id_, 1, 2)

    assert not result.ok
    assert f"pair 2, Paper = Contribution, is {status}" in result.text
    assert len(the_only(project).pairs) == 3


def test_the_last_pair_is_not_removed_and_the_other_way_is_named(project: Workspace) -> None:
    id_ = an_alignment(project)

    result = remove(project, id_, 1, 2, 3)

    assert not result.ok
    assert "an alignment has at least one pair" in result.text
    assert f"semantic-agent alignment delete {id_}" in result.text
    assert len(the_only(project).pairs) == 3


def test_an_agent_removes_from_its_own_alignment_only_and_a_person_from_any(
    project: Workspace,
) -> None:
    id_ = an_alignment(project, made_by="run 1")

    other_run = remove(project, id_, 1, caller="run 2")
    person = default_registry().run_for_a_person(
        ToolContext(workspace=project, person="ann"),
        "remove_pairs",
        {"alignment": id_, "pairs": [3]},
    )

    assert not other_run.ok
    assert f"alignment {id_} was not made here" in other_run.text
    assert person.ok
    assert names(project) == ["Author=Writer", "Paper=Contribution"]


# ----- the command, and who has the tool ------------------------------------------------


def test_a_person_removes_pairs_with_the_command_and_after_a_slash_in_a_chat(
    project: Workspace,
) -> None:
    id_ = an_alignment(project)

    typed = runner.invoke(app, ["alignment", "remove", id_, "1", "--project", str(project.root)])
    shown: list[str] = []
    run_command_in_chat(
        ["alignment", "remove", id_, "Review=Report"], project.root, "ann", shown.append
    )

    assert typed.exit_code == 0
    assert f"'alignment show {id_}' prints them" in typed.output
    assert "It has 1 pair now." in "\n".join(shown)
    assert names(project) == ["Paper=Contribution"]


def test_the_tool_is_free_and_the_assistant_has_it_and_the_matcher_does_not() -> None:
    tool = default_registry().find("remove_pairs")
    assert tool is not None

    assert tool.effect == "propose"
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    assert "remove_pairs" in AGENTS["assistant"].tools
    assert "remove_pairs" not in AGENTS["matcher"].tools


# ----- deleting a whole alignment -------------------------------------------------------


def test_a_whole_alignment_is_deleted_after_a_yes(project: Workspace) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]

    result = runner.invoke(app, ["alignment", "delete", id_, *at], input="y\n")

    assert result.exit_code == 0
    # What it is about stands before the question.
    assert result.output.index("3 pairs: 3 proposed") < result.output.index(
        "Delete this alignment?"
    )
    assert f"Deleted alignment {id_}." in result.output
    assert AlignmentStore(project.alignments_dir).all() == []


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param("n\n", id="no"),
        pytest.param("\n", id="Enter alone"),
        pytest.param("", id="nobody is there to answer"),
    ],
)
def test_without_a_yes_the_alignment_stays(project: Workspace, answer: str) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]

    result = runner.invoke(app, ["alignment", "delete", id_, *at], input=answer)

    assert "Deleted alignment" not in result.output
    assert the_only(project).id == id_


def test_deleting_an_alignment_that_is_not_there_asks_nothing(project: Workspace) -> None:
    result = runner.invoke(
        app, ["alignment", "delete", "a-0000000000", "--project", str(project.root)]
    )

    assert result.exit_code == 1
    assert "no alignment 'a-0000000000'" in result.output
    assert "Delete this alignment?" not in result.output


def test_no_assistant_can_delete_one_and_in_a_chat_the_command_says_where_to_type_it(
    project: Workspace,
) -> None:
    id_ = an_alignment(project)
    shown: list[str] = []

    run_command_in_chat(["alignment", "delete", id_], project.root, "ann", shown.append)

    assert "alignment delete" in COMMANDS_WITHOUT_A_TOOL
    assert "type it in a terminal" in shown[0]
    assert the_only(project).id == id_


# ----- the debug log --------------------------------------------------------------------


def test_the_debug_log_counts_what_was_removed(project: Workspace) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]

    runner.invoke(app, ["--debug", "alignment", "remove", id_, "2", *at])
    assert f"removed 1 pair(s) from the alignment {id_}, which has 2 now" in log_of(project)


def test_the_debug_log_names_the_rule_of_a_refusal(project: Workspace) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]

    runner.invoke(app, ["--debug", "alignment", "remove", id_, "1", "2", "3", *at])

    assert (
        f"nothing was removed from {id_}: no pair would be left, and an alignment has at least one"
        in log_of(project)
    )


@pytest.mark.parametrize(
    ("answer", "line"),
    [
        pytest.param("y\n", "deleted the alignment {id} of 'cmt' and 'conference'", id="yes"),
        pytest.param("n\n", "the alignment {id} was not deleted: the answer was no", id="no"),
    ],
)
def test_the_debug_log_says_what_became_of_the_question(
    project: Workspace, answer: str, line: str
) -> None:
    id_ = an_alignment(project)
    at = ["--project", str(project.root)]

    runner.invoke(app, ["--debug", "alignment", "delete", id_, *at], input=answer)

    assert line.format(id=id_) in log_of(project)
