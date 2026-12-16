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
from semantic_agent.agents.judge import ANSWER
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import Alignment, AlignmentStore, missing, parts
from semantic_agent.alignments.missing import what_became_of
from semantic_agent.alignments.parts import parts_of
from semantic_agent.cli import app
from semantic_agent.proposals import accept_proposal, propose_add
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

    # (There are four, and that one is the first.)
    assert with_zyx.number == 1
    assert "Done, nothing left to look at: body parts 2 to 4." in output
    # Of that part nothing was looked at, so its number says it all.
    assert "Not looked at yet: 2.\n  nothing of body part 1\n" in output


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


# ----- what is said of a thing that could be said in two ways -------------------------------


def judged(
    project: Workspace, monkeypatch: pytest.MonkeyPatch, thing: str, *others: str, chosen: int
) -> None:
    """Let a model judge one class of ``body`` against classes of ``anatomy`` that are named."""

    answer = {"candidate": chosen, "sure": True, "confidence": 0.9, "reason": "-"}
    the_model_is(monkeypatch, ScriptedProvider([calls((ANSWER, answer))]))
    named = [word for other in others for word in ("--with", other)]
    typed(project, "judge", "body", "anatomy", thing, *named)


def test_a_partner_that_a_judgment_chose_and_nobody_kept_is_named(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    typed(project, "save", "body", "anatomy", "Hand=Hand")
    judged(project, monkeypatch, "Digit", "Finger", chosen=1)

    output = typed(project, "missing", the_only(project).id)

    assert "1 matched, 1 chosen, not kept, 4 not looked at yet" in output
    assert (
        "Chosen by a model in a judgment, and not kept as a pair: 1.\n  Digit and Finger" in output
    )
    # It was held against Finger already, and not against Wrist.
    assert "  Digit: Wrist  (below Hand = Hand)" in output


def test_what_was_only_a_candidate_in_a_question_was_not_looked_at(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    typed(project, "save", "body", "anatomy", "Hand=Hand")
    # Asked from the larger side: is Finger one of these three?
    none = {"candidate": 0, "sure": True, "confidence": 0.9, "reason": "-"}
    the_model_is(monkeypatch, ScriptedProvider([calls((ANSWER, none))]))
    named = ["--with", "Digit", "--with", "Palm", "--with", "Zyx"]
    typed(project, "judge", "anatomy", "body", "Finger", *named)

    output = typed(project, "missing", the_only(project).id)

    assert "Not looked at yet: 5." in output


def test_a_judgment_counts_whichever_way_round_the_alignment_was_made(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    typed(project, "save", "anatomy", "body", "Hand=Hand")
    judged(project, monkeypatch, "Zyx", "Skull", chosen=0)

    output = typed(project, "missing", the_only(project).id)

    assert "1 matched, 1 no partner, 4 not looked at yet" in output


def test_a_judgment_against_another_ontology_says_nothing_here(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project.root / "third.ttl").write_text(ontology("third", "Zebra"), encoding="utf-8")
    write_manifest(
        project.root,
        "".join(
            f'[ontologies.{name}]\nsource = "{name}.ttl"\n\n'
            for name in ("body", "anatomy", "third")
        ),
    )
    project = Workspace.load(project.root)
    typed(project, "save", "body", "anatomy", "Hand=Hand")
    none = {"candidate": 0, "sure": True, "confidence": 0.9, "reason": "-"}
    the_model_is(monkeypatch, ScriptedProvider([calls((ANSWER, none))]))
    typed(project, "judge", "body", "third", "Zyx", "--with", "Zebra")

    assert "1 matched, 5 not looked at yet" in typed(project, "missing", the_only(project).id)


def test_the_neighbours_of_a_narrower_pair_are_not_held_against_each_other(
    project: Workspace,
) -> None:
    typed(project, "save", "body", "anatomy", "Hand=Hand:narrower")

    output = typed(project, "missing", the_only(project).id)

    assert "Second look, beside the pairs that are matched: nothing more to look at." in output


def test_of_two_that_choose_one_partner_the_other_lost_it(
    project: Workspace, judging: Knowing
) -> None:
    # A second class whose name is like Elbow. The model is less sure of it.
    two_elbows = ontology("body", "Hand", "Elbows", "Elbower")
    (project.root / "body.ttl").write_text(two_elbows, encoding="utf-8")
    judging.known["Elbower"] = ("Elbow", "same", False)

    output = typed(project, "missing", matched(project))

    became = {one.thing.split("#")[1]: one.became for one in the_only(project).looked_at}
    assert became == {"Elbower": "lost its partner"}
    assert "1 clear, 1 matched, 1 lost its partner." in output


def test_a_pair_of_the_same_comes_before_one_that_is_narrower_or_broader(
    project: Workspace,
) -> None:
    typed(project, "save", "body", "anatomy", "Hand=Hand")
    id_ = the_only(project).id
    typed(project, "add", id_, "Hand=Extremity:narrower")

    output = typed(project, "missing", id_)

    assert "  Digit: Finger, Wrist  (below Hand = Hand)" in output


def test_a_rejected_pair_gives_way_to_another_one(project: Workspace) -> None:
    typed(project, "save", "body", "anatomy", "Digit=Finger", "Digit=Wrist:narrower")
    alignment = the_only(project)
    rejected = alignment.pairs[0].model_copy(update={"status": "rejected"})
    AlignmentStore(project.alignments_dir).save(
        alignment.model_copy(update={"pairs": (alignment.pairs[1], rejected)})
    )

    output = typed(project, "missing", alignment.id)

    assert "1 matched, 5 not looked at yet" in output


def test_a_thing_that_both_ontologies_have_keeps_its_two_sides_apart(tmp_path: Path) -> None:
    # Both have the class shared#Person. In the first, Agent is matched with it.
    shared = "http://example.org/shared#Person"
    person = f"<{shared}> a owl:Class .\n"
    (tmp_path / "one.ttl").write_text(ontology("one", "Agent") + person, encoding="utf-8")
    (tmp_path / "two.ttl").write_text(ontology("two", "Dog", "Cat") + person, encoding="utf-8")
    write_manifest(
        tmp_path, '[ontologies.one]\nsource = "one.ttl"\n\n[ontologies.two]\nsource = "two.ttl"\n'
    )
    project = Workspace.load(tmp_path)
    typed(project, "save", "one", "two", f"Agent={shared}")
    one, two = (project.load_snapshot(name).ontology for name in ("one", "two"))

    became = what_became_of(one, two, "one", "two", [the_only(project)])

    # In the first it is only a thing that the second has too. In the second it has a partner.
    assert became.of_small[shared].what == "in both"
    assert became.of_large[shared].what == "matched"


def test_a_thing_held_against_a_part_only_was_not_looked_at(project: Workspace) -> None:
    # Digit and Palm stand below Hand, and are held against what is below Hand there.
    id_ = matched(project, "--source-root", "Hand", "--target-root", "Hand")

    in_the_part = typed(project, "missing", id_)
    again = ["--source-root", "Hand", "--alignment", id_]
    typed(project, "match", "body", "anatomy", "--method", "grouped", *again)
    in_the_whole = typed(project, "missing", id_)

    assert "1 clear, 5 not looked at yet" in in_the_part
    assert "1 clear, 2 nothing like it, 3 not looked at yet" in in_the_whole


# ----- the second look leaves nothing out without a word --------------------------------------


def test_a_candidate_that_nobody_was_asked_about_is_put_forward(tmp_path: Path) -> None:
    # Digit and Digits_unit are written a little alike, but nobody was asked: the pair of the
    # hands was made by hand, and Digit was not looked at.
    body = ontology("body", "Hand", "Digit Hand")
    anatomy = ontology("anatomy", "Hand", "Digits Hand", "Toe Hand")
    (tmp_path / "body.ttl").write_text(body, encoding="utf-8")
    (tmp_path / "anatomy.ttl").write_text(anatomy, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.body]\nsource = "body.ttl"\n\n[ontologies.anatomy]\nsource = "anatomy.ttl"\n',
    )
    project = Workspace.load(tmp_path)
    typed(project, "save", "body", "anatomy", "Hand=Hand")

    output = typed(project, "missing", the_only(project).id)

    assert "  Digit: Digits, Toe  (below Hand = Hand)" in output


def test_a_candidate_that_a_thing_was_held_against_is_not_put_forward_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = ontology("body", "Hand", "Digit Hand")
    anatomy = ontology("anatomy", "Hand", "Digits Hand", "Toe Hand")
    (tmp_path / "body.ttl").write_text(body, encoding="utf-8")
    (tmp_path / "anatomy.ttl").write_text(anatomy, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.body]\nsource = "body.ttl"\n\n[ontologies.anatomy]\nsource = "anatomy.ttl"\n',
    )
    project = Workspace.load(tmp_path)
    # Asked in a group whether Digit is Digits, the model says no.
    the_model_is(monkeypatch, Knowing(replies=[]))

    output = typed(project, "missing", matched(project))

    assert "1 no partner" in output
    assert "  Digit: Toe  (below Hand = Hand)" in output


def test_many_side_by_side_count_only_while_they_have_no_partner(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two below Hand on each side: more than one pair to look at.
    monkeypatch.setattr(missing, "_MOST_TOGETHER", 1)
    typed(project, "save", "body", "anatomy", "Hand=Hand")
    id_ = the_only(project).id

    too_many = typed(project, "missing", id_)
    typed(project, "add", id_, "Palm=Wrist")
    one_left = typed(project, "missing", id_)

    assert "Not listed, since too many without a partner stand side by side" in too_many
    assert "  below Hand = Hand: 2 and 2" in too_many
    assert "Digit:" not in too_many
    assert "  Digit: Finger  (below Hand = Hand)" in one_left
    assert "Not listed" not in one_left


def test_a_thing_beside_two_pairs_is_named_where_it_has_the_fewest_candidates(
    tmp_path: Path,
) -> None:
    # Nail stands below Hand and below Digit. There are three things below the one's
    # partner, and one below the other's.
    body = ontology("body", "Hand", "Digit", "Nail Hand Digit")
    anatomy = ontology("anatomy", "Hand", "A Hand", "B Hand", "C Hand", "Digit", "Claw Digit")
    (tmp_path / "body.ttl").write_text(body, encoding="utf-8")
    (tmp_path / "anatomy.ttl").write_text(anatomy, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.body]\nsource = "body.ttl"\n\n[ontologies.anatomy]\nsource = "anatomy.ttl"\n',
    )
    project = Workspace.load(tmp_path)
    for order in (("Hand=Hand", "Digit=Digit"), ("Digit=Digit", "Hand=Hand")):
        typed(project, "save", "body", "anatomy", *order)

    for alignment in AlignmentStore(project.alignments_dir).all():
        assert "  Nail: Claw  (below Digit = Digit)" in typed(project, "missing", alignment.id)


# ----- what else is said ---------------------------------------------------------------------


def test_an_ontology_that_has_changed_since_is_named(project: Workspace) -> None:
    id_ = matched(project)
    accept_proposal(project, propose_add(project, "body", ":Nail a owl:Class .").id)

    output = typed(project, "missing", id_)

    assert output.startswith("'body' has changed since this alignment was made")
    assert "'anatomy' has changed" not in output
    assert "1 not looked at yet" in output


def test_an_ontology_with_nothing_in_it_is_said(tmp_path: Path) -> None:
    only_people = (
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://example.org/Ann> a owl:NamedIndividual .\n"
    )
    for name in ("one", "two"):
        (tmp_path / f"{name}.ttl").write_text(only_people, encoding="utf-8")
    write_manifest(
        tmp_path, '[ontologies.one]\nsource = "one.ttl"\n\n[ontologies.two]\nsource = "two.ttl"\n'
    )
    project = Workspace.load(tmp_path)
    ann = "http://example.org/Ann"
    typed(project, "save", "one", "two", f"{ann}={ann}")

    output = typed(project, "missing", the_only(project).id)

    assert output == "'one' has no class and no property: there is nothing to match.\n"


def test_a_judgment_that_cannot_be_read_is_passed_over(project: Workspace) -> None:
    id_ = matched(project)
    (project.judgments_dir / "j-0123456789.json").write_text("spoiled", encoding="utf-8")

    assert "Not looked at yet: nothing." in typed(project, "missing", id_)


def test_numbers_that_follow_each_other_are_written_short() -> None:
    write = missing._numbers_in_words

    assert write([2]) == "part 2"
    assert write([2, 3]) == "parts 2 and 3"
    assert write([1, 3, 4, 6, 7, 8, 20]) == "parts 1, 3, 4, 6 to 8 and 20"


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
