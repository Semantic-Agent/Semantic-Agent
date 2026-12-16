"""Tests for ``alignment missing``: what nobody looked at, and what stands beside the pairs.

An alignment that was matched a part at a time has been through some things
and not through others. The program knows which (``Alignment.looked_at``, its
pairs, the judgments that are kept). The second look goes by the hierarchy
and not by names: below two classes that are a pair, the subclasses without
a partner are held against each other.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from knowing import Knowing, the_model_is
from semantic_agent.alignments import Alignment, AlignmentStore, parts
from semantic_agent.alignments.parts import parts_of
from semantic_agent.cli import app
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()


def ontology(prefix: str, *lines: str) -> str:
    """Write an ontology: each line is a class and what it is a subclass of, if anything."""

    text = (
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        f"@prefix : <http://example.org/{prefix}#> .\n"
    )
    for line in lines:
        name, *above = line.split()
        text += f":{name} a owl:Class" + "".join(f" ; rdfs:subClassOf :{a}" for a in above) + " .\n"
    return text


BODY = ontology("body", "Limb", "Hand Limb", "Digit Hand", "Palm Hand", "Elbows", "Zyx")
ANATOMY = ontology(
    "anatomy", "Extremity", "Hand Extremity", "Finger Hand", "Wrist Hand", "Elbow", "Liver", "Skull"
)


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
    knowing = Knowing(replies=[], known={"Elbows": ("Elbow", "same", True)})
    the_model_is(monkeypatch, knowing)
    return knowing


def typed(project: Workspace, *words: str) -> str:
    result = runner.invoke(app, ["alignment", *words, "--project", str(project.root)])
    return result.output


def the_only(project: Workspace) -> Alignment:
    (alignment,) = AlignmentStore(project.alignments_dir).all()
    return alignment


def matched(project: Workspace, *options: str) -> str:
    """Match in groups, and return the id of the alignment."""

    typed(project, "match", "body", "anatomy", "--method", "grouped", *options)
    return the_only(project).id


# ----- what was not looked at ---------------------------------------------------------------


def test_after_the_whole_was_matched_nothing_is_left_that_nobody_looked_at(
    project: Workspace,
) -> None:
    output = typed(project, "missing", matched(project))

    assert "Of the 6 classes and properties of 'body', the smaller of the two:" in output
    assert "1 clear, 1 matched" in output
    assert "Not looked at yet: nothing. Every one of them was considered." in output


def test_what_was_not_looked_at_is_named_by_its_part(project: Workspace) -> None:
    id_ = matched(project, "--source-root", "Limb")

    output = typed(project, "missing", id_)

    assert "Not looked at yet: 2." in output
    assert "  body part 1, 2 of its 6: Elbows, Zyx" in output


def test_a_part_without_a_pair_is_recorded_when_it_is_matched_into_an_alignment(
    project: Workspace, judging: Knowing
) -> None:
    # Zyx has no partner, and while there is no alignment nothing records that.
    first = typed(
        project, "match", "body", "anatomy", "--method", "grouped", "--source-root", "Zyx"
    )
    id_ = matched(project, "--source-root", "Limb")
    asked = len(judging.sent)
    before = typed(project, "missing", id_)

    again = ["--source-root", "Zyx", "--alignment", id_]
    typed(project, "match", "body", "anatomy", "--method", "grouped", *again)

    assert "Once there is an alignment, match them into it" in first
    assert "Elbows, Zyx" in before
    assert "Zyx" not in typed(project, "missing", id_).split("Second look")[0]
    assert len(judging.sent) == asked


def test_a_pair_made_by_hand_and_a_thing_judged_by_itself_count_as_looked_at(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from semantic_agent.agents.judge import ANSWER
    from semantic_agent.agents.scripted import ScriptedProvider, calls

    typed(project, "save", "body", "anatomy", "Hand=Hand")
    none = {"candidate": 0, "sure": True, "confidence": 0.9, "reason": "Another thing."}
    the_model_is(monkeypatch, ScriptedProvider([calls((ANSWER, none))]))
    typed(project, "judge", "body", "anatomy", "Zyx", "--with", "Skull")

    output = typed(project, "missing", the_only(project).id)

    assert "Not looked at yet: 4." in output
    assert "Zyx" not in output.split("Second look")[0].split("Not looked at yet")[1]


def test_a_thing_whose_partner_an_earlier_part_has_was_looked_at_too(
    project: Workspace, judging: Knowing
) -> None:
    judging.known["Palm"] = ("Elbow", "same", True)
    judging.known["Digit"] = ("Wrist", "narrower", True)
    # Elbow goes to Palm, by hand, and then Elbows asks for it.
    typed(project, "save", "body", "anatomy", "Palm=Elbow")

    typed(
        project,
        *("match", "body", "anatomy", "--method", "grouped", "--same-only"),
        *("--alignment", the_only(project).id),
    )

    became = {one.thing.split("#")[1]: one.became for one in the_only(project).looked_at}
    assert became["Elbows"] == "lost its partner"
    output = typed(project, "missing", the_only(project).id)
    assert "1 lost its partner" in output
    assert "Not looked at yet: nothing." in output


def test_a_thing_that_is_only_narrower_was_looked_at_where_the_same_was_asked_for(
    project: Workspace, judging: Knowing
) -> None:
    judging.known["Elbows"] = ("Elbow", "narrower", True)

    output = typed(project, "missing", matched(project, "--same-only"))

    assert "Elbows=Elbow" not in output
    assert "Not looked at yet: nothing." in output


def test_a_pair_that_was_added_later_is_no_longer_without_a_partner(project: Workspace) -> None:
    id_ = matched(project)
    typed(project, "add", id_, "Digit=Finger")

    output = typed(project, "missing", id_)

    assert "1 clear, 2 matched" in output
    assert "Digit" not in output


def test_the_parts_that_are_done_are_named(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three parts of two classes each.
    monkeypatch.setattr(parts, "LARGEST_PART", 2)
    monkeypatch.setattr(parts, "OWN_PART", 2)
    of_body = parts_of(project.load_snapshot("body").ontology)
    with_zyx = next(p for p in of_body if any(iri.endswith("Zyx") for iri in p.things))

    id_ = matched(project, "--source-root", "Limb")
    output = typed(project, "missing", id_)

    *most, last = [str(p.number) for p in of_body if p != with_zyx]
    assert f"Done, nothing left to look at: body parts {', '.join(most)} and {last}." in output
    assert f"  body part {with_zyx.number}, 2 of its 2: Elbows, Zyx" in output


# ----- the second look -------------------------------------------------------------------------


def test_the_second_look_goes_by_the_hierarchy_and_not_by_names(project: Workspace) -> None:
    output = typed(project, "missing", matched(project))

    second = output.split("Second look: ")[1].splitlines()
    assert second[0].startswith("3 of 'body' have no partner")
    assert "  Digit: Finger, Wrist  (below Hand = Hand)" in second
    assert "  Palm: Finger, Wrist  (below Hand = Hand)" in second
    assert "  Limb: Extremity  (above Hand = Hand)" in second


def test_what_was_removed_does_not_come_back_in_the_second_look(project: Workspace) -> None:
    id_ = matched(project)
    typed(project, "add", id_, "Digit=Finger")
    typed(project, "remove", id_, "Digit=Finger")

    output = typed(project, "missing", id_)

    assert "1 removed" in output
    assert "Digit:" not in output
    assert "  Palm: Wrist  (below Hand = Hand)" in output


def test_a_long_second_look_comes_in_pages(project: Workspace) -> None:
    id_ = matched(project)

    first = typed(project, "missing", id_, "--limit", "2")
    last = typed(project, "missing", id_, "--offset", "3", "--limit", "2")

    assert "Shown: 1 to 2 of 3. Use --offset 3 to go on." in first
    assert "Shown:" not in last
    assert "Palm:" in last
    assert "Digit:" not in last


def test_it_works_whichever_ontology_is_the_smaller(project: Workspace) -> None:
    typed(project, "match", "anatomy", "body", "--method", "grouped")

    output = typed(project, "missing", the_only(project).id)

    assert "of 'body', the smaller of the two" in output
    assert "  Digit: Finger, Wrist  (below Hand = Hand)" in output


# ----- the tool, and what is refused ------------------------------------------------------------


def test_a_model_is_told_an_argument_to_go_on_with(project: Workspace) -> None:
    id_ = matched(project)

    result = default_registry().run(
        ToolContext(workspace=project), "find_missing", {"alignment": id_, "limit": 1}
    )

    assert "Use offset=2 to go on." in result.text
    assert "--offset" not in result.text


def test_nothing_is_asked_and_nothing_is_changed(project: Workspace, judging: Knowing) -> None:
    id_ = matched(project)
    before = AlignmentStore(project.alignments_dir).path_of(id_).read_bytes()
    asked = len(judging.sent)

    typed(project, "missing", id_)

    assert len(judging.sent) == asked
    assert AlignmentStore(project.alignments_dir).path_of(id_).read_bytes() == before


def test_an_alignment_that_is_not_there_is_refused(project: Workspace) -> None:
    assert "no alignment 'a-0000000000'" in typed(project, "missing", "a-0000000000")


def test_the_debug_log_counts_both(project: Workspace) -> None:
    id_ = matched(project, "--source-root", "Limb")

    runner.invoke(app, ["--debug", "alignment", "missing", id_, "--project", str(project.root)])

    (log_file,) = (project.cache_dir / "logs").glob("*.log")
    log = log_file.read_text(encoding="utf-8")
    assert "of 6 thing(s) of 'body', the smaller one, 2 were not looked at" in log
    assert "second look: 3 thing(s) of 'body' without a partner stand beside a matched pair" in log
