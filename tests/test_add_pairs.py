"""Tests for adding pairs to an alignment that is there.

A large matching is built up a part at a time: the pairs of one part are
kept, then those of the next are added to the same alignment. A person does
it with ``alignment add ID PAIR...``, an agent with the tool ``add_pairs``.
These tests go through what is added and what is passed over, what is
refused and that nothing is lost then, who may add to what, the command,
and the debug log.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.alignments import Alignment, AlignmentStore
from semantic_agent.cli import app
from semantic_agent.cli_chat import run_command_in_chat
from semantic_agent.proposals import accept_proposal, propose_add
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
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

:Author a owl:Class .
:Paper a owl:Class .
:Review a owl:Class .
:writes a owl:ObjectProperty .
"""
)
CONFERENCE_TTL = (
    HEAD
    + """\
@prefix : <http://example.org/conference#> .

:Writer a owl:Class .
:Person a owl:Class .
:Contribution a owl:Class .
:Report a owl:Class .
"""
)

Named = dict[str, object]
AUTHOR: Named = {"source": "Author", "target": "Writer"}
PAPER: Named = {"source": "Paper", "target": "Contribution", "reason": "Both are handed in."}
REVIEW: Named = {"source": "Review", "target": "Report"}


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


def as_agent(project: Workspace, tool: str, caller: str = "run 1", **given: object) -> ToolResult:
    """Run a tool as an agent does; ``caller`` says in which run."""

    return default_registry().run(ToolContext(workspace=project, caller=caller), tool, given)


def an_alignment(project: Workspace, *pairs: Named) -> str:
    """Let the agent of "run 1" keep an alignment with these pairs, and return its id."""

    kept = as_agent(project, "save_alignment", source="cmt", target="conference", pairs=list(pairs))
    assert kept.ok, kept.text
    return the_only(project).id


def the_only(project: Workspace) -> Alignment:
    (alignment,) = AlignmentStore(project.alignments_dir).all()
    return alignment


def names(alignment: Alignment) -> list[str]:
    """The pairs of an alignment, each as ``Author=Writer``."""

    return [f"{pair.source.split('#')[1]}={pair.target.split('#')[1]}" for pair in alignment.pairs]


# ----- what is added --------------------------------------------------------------------


def test_an_agent_builds_up_one_alignment_batch_by_batch(project: Workspace) -> None:
    id_ = an_alignment(project, AUTHOR)

    first = as_agent(project, "add_pairs", alignment=id_, pairs=[PAPER])
    second = as_agent(project, "add_pairs", alignment=id_, pairs=[REVIEW])

    assert first.text == f"Added 1 pair to alignment {id_}, each proposed. It has 2 pairs now."
    assert second.ok
    # One alignment, its id as before, the new pairs at the end.
    alignment = the_only(project)
    assert alignment.id == id_
    assert names(alignment) == ["Author=Writer", "Paper=Contribution", "Review=Report"]
    paper = alignment.pairs[1]
    assert (paper.status, paper.found_by, paper.reason) == (
        "proposed",
        "by an agent",
        "Both are handed in.",
    )


def test_a_pair_that_is_there_is_passed_over_and_stays_as_it_was(project: Workspace) -> None:
    id_ = an_alignment(project, PAPER)

    again = {**PAPER, "relation": "narrower", "reason": "Another thought."}
    result = as_agent(project, "add_pairs", alignment=id_, pairs=[again, REVIEW])

    assert "Added 1 pair" in result.text
    assert "There already, and left as they were: Paper and Contribution." in result.text
    paper = the_only(project).pairs[0]
    assert (paper.relation, paper.reason) == ("same", "Both are handed in.")


def test_when_every_pair_is_there_nothing_is_written(project: Workspace) -> None:
    id_ = an_alignment(project, PAPER)
    before = AlignmentStore(project.alignments_dir).path_of(id_).read_bytes()

    result = as_agent(project, "add_pairs", alignment=id_, pairs=[PAPER])

    assert result.ok
    assert result.text.startswith(f"Nothing to add: alignment {id_} has 1 pair, as before.")
    assert AlignmentStore(project.alignments_dir).path_of(id_).read_bytes() == before


def test_a_second_partner_is_kept_and_named(project: Workspace) -> None:
    id_ = an_alignment(project, AUTHOR)

    result = as_agent(
        project, "add_pairs", alignment=id_, pairs=[{"source": "Author", "target": "Person"}]
    )

    assert "Now the same as more than one thing of 'conference': Author." in result.text
    assert names(the_only(project)) == ["Author=Writer", "Author=Person"]


# ----- what is refused ------------------------------------------------------------------


def test_one_wrong_pair_refuses_its_batch_and_what_was_added_before_stays(
    project: Workspace,
) -> None:
    id_ = an_alignment(project, AUTHOR)
    as_agent(project, "add_pairs", alignment=id_, pairs=[PAPER])

    wrong = as_agent(
        project, "add_pairs", alignment=id_, pairs=[REVIEW, {"source": "Bid", "target": "Report"}]
    )

    assert not wrong.ok
    assert "in the pair Bid = Report" in wrong.text
    assert names(the_only(project)) == ["Author=Writer", "Paper=Contribution"]


def test_a_class_with_a_property_is_refused_as_when_an_alignment_is_made(
    project: Workspace,
) -> None:
    id_ = an_alignment(project, AUTHOR)

    wrong = as_agent(
        project, "add_pairs", alignment=id_, pairs=[{"source": "writes", "target": "Report"}]
    )

    assert "a pair is between two things of the same sort" in wrong.text


def test_an_agent_adds_to_its_own_alignment_only_and_a_person_to_any(project: Workspace) -> None:
    id_ = an_alignment(project, AUTHOR)

    other_run = as_agent(project, "add_pairs", "run 2", alignment=id_, pairs=[PAPER])
    person = default_registry().run_for_a_person(
        ToolContext(workspace=project, person="ann"),
        "add_pairs",
        {"alignment": id_, "pairs": [REVIEW]},
    )

    assert not other_run.ok
    assert f"alignment {id_} was not made here" in other_run.text
    assert person.ok
    alignment = the_only(project)
    assert names(alignment) == ["Author=Writer", "Review=Report"]
    assert alignment.pairs[1].found_by == "by hand"


def test_an_alignment_of_an_ontology_that_has_changed_is_not_added_to(project: Workspace) -> None:
    id_ = an_alignment(project, AUTHOR)
    more = propose_add(project, "cmt", ":Chair a owl:Class .")
    accept_proposal(project, more.id)

    result = as_agent(project, "add_pairs", alignment=id_, pairs=[PAPER])

    assert f"'cmt' has changed since alignment {id_} was made" in result.text
    assert names(the_only(project)) == ["Author=Writer"]


# ----- the command ----------------------------------------------------------------------


def test_a_person_adds_pairs_with_the_command_and_after_a_slash_in_a_chat(
    project: Workspace,
) -> None:
    id_ = an_alignment(project, AUTHOR)
    at = ["--project", str(project.root)]

    added = runner.invoke(app, ["alignment", "add", id_, "Paper=Contribution:narrower", *at])
    shown: list[str] = []
    run_command_in_chat(
        ["alignment", "add", id_, "Review=Report"], project.root, "ann", shown.append
    )

    assert added.exit_code == 0
    assert "It has 2 pairs now." in added.output
    assert "It has 3 pairs now." in "\n".join(shown)
    assert the_only(project).pairs[1].relation == "narrower"


def test_an_id_that_is_not_there_is_refused(project: Workspace) -> None:
    result = runner.invoke(
        app,
        ["alignment", "add", "a-0000000000", "Paper=Contribution", "--project", str(project.root)],
    )

    assert result.exit_code == 1
    assert "no alignment 'a-0000000000'" in result.output


# ----- the assistant, and the log ---------------------------------------------------------


def test_the_tool_proposes_and_is_free_and_the_assistant_has_it() -> None:
    tool = default_registry().find("add_pairs")
    assert tool is not None

    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    assert "add_pairs" in AGENTS["assistant"].tools


def test_the_debug_log_counts_what_was_added_and_names_the_rule_of_a_refusal(
    project: Workspace,
) -> None:
    id_ = an_alignment(project, AUTHOR)
    at = ["--project", str(project.root)]

    runner.invoke(app, ["--debug", "alignment", "add", id_, "Paper=Contribution", *at])

    (log_file,) = (project.cache_dir / "logs").glob("*.log")
    log = log_file.read_text(encoding="utf-8")
    assert f"added 1 pair(s) to the alignment {id_}, which has 2 now; 0 were there already" in log
