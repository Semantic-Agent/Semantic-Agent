"""Tests for matching in groups: ``alignment match A B --method grouped``.

It is made for large ontologies. The program keeps what is clear by the
letters of the names, and asks a model about the rest, many things in one
request and in two rounds: which could it be, and then which one it is. The
pairs are kept after every answer, in a new alignment or in one that is
named. No real model is asked here: ``Knowing`` stands in for one. It reads
the question and answers what a test says it knows.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.judge import ANSWER, JudgmentStore
from semantic_agent.agents.provider import ProviderError, Reply
from semantic_agent.agents.scripted import ScriptedProvider, calls
from semantic_agent.alignments import Alignment, AlignmentStore, parts
from semantic_agent.alignments.grouped import LEAST_LIKE, plan_groups
from semantic_agent.alignments.parts import parts_of
from semantic_agent.cli import app
from semantic_agent.ontology.records import short_name
from semantic_agent.proposals import accept_proposal, propose_add
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""

# The smaller ontology. Bowl has a partner of the same name and no rival;
# nothing is written like Zither; the other four have to be asked about.
FINDS = (
    HEAD
    + """\
@prefix : <http://example.org/finds#> .

:Find a owl:Class .
:Bowl a owl:Class ; rdfs:subClassOf :Find .
:Shipwrecks a owl:Class ; rdfs:subClassOf :Find .
:Amphore a owl:Class ; rdfs:subClassOf :Find ; rdfs:comment "A jar with two handles." .
:Potsherd a owl:Class ; rdfs:subClassOf :Find .
:Zither a owl:Class .
"""
)
OBJECTS = (
    HEAD
    + """\
@prefix : <http://example.org/objects#> .

:Object a owl:Class .
:Finding a owl:Class .
:Bowl a owl:Class ; rdfs:subClassOf :Object .
:Shipwreck a owl:Class ; rdfs:subClassOf :Object ; skos:altLabel "Sunken ship" .
:Amphora a owl:Class ; rdfs:subClassOf :Object .
:Potsherds a owl:Class ; rdfs:subClassOf :Object .
:Pottery a owl:Class ; rdfs:subClassOf :Object .
:Mudguard a owl:Class .
"""
)

# What the stand-in knows: for a thing, its partner, the relation, and
# whether it is sure. A thing that is not here has no partner.
Known = dict[str, tuple[str, str, bool]]
KNOWN: Known = {
    "Shipwrecks": ("Shipwreck", "same", True),
    "Amphore": ("Amphora", "same", True),
    "Potsherd": ("Pottery", "narrower", False),
}


@dataclass
class Knowing(ScriptedProvider):
    """A stand-in for a model: it reads the question and answers what it knows."""

    known: Known = field(default_factory=dict)
    # After so many requests it cannot be reached any more; None: always there.
    breaks_after: int | None = None

    def questions(self, round_: int) -> list[str]:
        """Return the questions it was sent in the first round, or in the second."""

        begins = "THINGS\n" if round_ == 1 else "THING 1\n"
        return [sent.text for sent in self.sent if sent.text.startswith(begins)]

    def send(self, text: str = "", answers: object = (), on_text: object = None) -> Reply:
        if self.breaks_after is not None and len(self.sent) >= self.breaks_after:
            msg = "the model cannot be reached"
            raise ProviderError(msg)
        self.replies = [self._first(text) if text.startswith("THINGS\n") else self._second(text)]
        return super().send(text)

    def _first(self, text: str) -> Reply:
        things, candidates = text.split("\nCANDIDATES\n")
        names = re.findall(r"^\d+\. class (\w+)", candidates, re.M)
        entries = []
        for number, name in re.findall(r"^(\d+)\. class (\w+)", things, re.M):
            partner = self.known.get(name, ("", "", True))[0]
            left = [names.index(partner) + 1] if partner in names else []
            entries.append({"thing": int(number), "candidates": left})
        return calls((ANSWER, {"things": entries}))

    def _second(self, text: str) -> Reply:
        entries: list[dict[str, object]] = []
        for block in text.split("\n\nTHING "):
            name = re.search(r"^class (\w+)", block, re.M)
            assert name is not None
            candidates = re.findall(r"^\d+\. class (\w+)", block, re.M)
            partner, relation, sure = self.known[name[1]]
            entries.append(
                {
                    "thing": len(entries) + 1,
                    "candidate": candidates.index(partner) + 1,
                    "relation": relation,
                    "sure": sure,
                    "reason": f"{name[1]} is {partner}.",
                }
            )
        return calls((ANSWER, {"things": entries}))


def the_model_is(monkeypatch: pytest.MonkeyPatch, model: ScriptedProvider) -> ScriptedProvider:
    """Let the run reach this stand-in in place of a real model."""

    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for", lambda _config, *, report: model
    )
    return model


def a_project(folder: Path, **ontologies: str) -> Workspace:
    manifest = ""
    for name, text in ontologies.items():
        (folder / f"{name}.ttl").write_text(text, encoding="utf-8")
        manifest += f'[ontologies.{name}]\nsource = "{name}.ttl"\n\n'
    write_manifest(folder, manifest)
    return Workspace.load(folder)


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    return a_project(tmp_path, finds=FINDS, objects=OBJECTS)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Knowing:
    """The stand-in, which knows the partners of three things."""

    knowing = Knowing(replies=[], known=dict(KNOWN))
    the_model_is(monkeypatch, knowing)
    return knowing


def match(project: Workspace, *words: str, names: tuple[str, str] = ("finds", "objects")) -> str:
    """Run ``alignment match finds objects --method grouped WORDS``, and return what it printed."""

    result = runner.invoke(
        app,
        [
            "alignment",
            "match",
            *names,
            "--method",
            "grouped",
            *words,
            "--project",
            str(project.root),
        ],
    )
    return result.output


def as_agent(project: Workspace, caller: str = "run 1", **given: object) -> ToolResult:
    context = ToolContext(workspace=project, caller=caller)
    arguments = {"source": "finds", "target": "objects", "method": "grouped", **given}
    return default_registry().run(context, "match_ontologies", arguments)


def alignments(project: Workspace) -> list[Alignment]:
    return AlignmentStore(project.alignments_dir).all()


def pairs(alignment: Alignment) -> dict[str, str]:
    """The pairs of an alignment, each as ``Bowl = Bowl``, with how it was found."""

    sign = {"same": "=", "narrower": "<", "broader": ">"}
    return {
        f"{short_name(pair.source)} {sign[pair.relation]} {short_name(pair.target)}": pair.found_by
        for pair in alignment.pairs
    }


def log_of(project: Workspace) -> str:
    (log_file,) = (project.cache_dir / "logs").glob("*.log")
    return log_file.read_text(encoding="utf-8")


# ----- what a run does -----------------------------------------------------------------------


def test_clear_pairs_are_kept_and_the_model_is_asked_about_the_rest(
    project: Workspace, model: Knowing
) -> None:
    output = match(project)

    (alignment,) = alignments(project)
    assert alignment.method == "by grouped judgments"
    assert pairs(alignment) == {
        "Bowl = Bowl": "by equal names",
        "Shipwrecks = Shipwreck": "by a judgment",
        "Amphore = Amphora": "by a judgment",
        "Potsherd < Pottery": "by a judgment, not sure",
    }
    # Two requests: one for each round, with all the things in it.
    assert (len(model.questions(1)), len(model.questions(2))) == (1, 1)
    assert "1 clear, 4 to ask about, 1 that nothing resembles" in output
    assert "2 answers, 0 of them kept already; 4 pairs (3 same, 1 narrower, 0 broader)" in output


def test_the_first_round_shows_a_line_of_each_and_the_second_the_few_that_are_left_in_full(
    project: Workspace, model: Knowing
) -> None:
    match(project)

    (first,), (second,) = model.questions(1), model.questions(2)
    # A candidate that several things share is described once, with its other names.
    assert first.count("class Shipwreck:") == 1
    assert 'also called "Sunken ship"' in first
    assert "A jar with two handles" not in first
    assert "written most alike:" in first
    # What is clear, and what nothing resembles, is not asked about.
    assert "class Bowl: subclass of Find" not in first
    assert "Zither" not in first
    # Only what the first round left, with its definition. Find has nothing left.
    assert "A jar with two handles" in second
    assert "CANDIDATES FOR THING 3" in second
    assert "THING 4" not in second
    assert "class Find " not in second


def test_the_result_names_what_to_look_at_and_not_the_other_pairs(
    project: Workspace, model: Knowing
) -> None:
    lines = match(project).splitlines()

    place = lines.index("Not sure, look at these:")
    (alignment,) = alignments(project)
    # The number is that of `alignment show`, by which it can be removed.
    number = next(n for n, pair in enumerate(alignment.pairs, start=1) if "Potsherd" in pair.source)
    assert lines[place + 1] == f'  {number:>4}  Potsherd < Pottery  "Potsherd is Pottery."'
    assert "Not asked about, since nothing is written like them: Zither" in lines
    assert not any("Amphore = Amphora" in line for line in lines)


def test_the_smaller_side_asks_and_the_pairs_keep_the_direction_that_was_named(
    project: Workspace, model: Knowing
) -> None:
    output = match(project, names=("objects", "finds"))

    assert "of 'finds', the smaller side" in output
    (alignment,) = alignments(project)
    assert (alignment.source, alignment.target) == ("objects", "finds")
    # What was narrower, seen from the other side, is broader.
    assert "Pottery > Potsherd" in pairs(alignment)
    assert "Shipwreck = Shipwrecks" in pairs(alignment)


def test_same_only_leaves_narrower_and_broader_out(project: Workspace, model: Knowing) -> None:
    output = match(project, "--same-only")

    assert "1 chosen as narrower or broader and left out" in output
    assert "Potsherd < Pottery" not in pairs(alignments(project)[0])


def test_of_two_things_that_choose_one_partner_the_stronger_pair_keeps_it(
    project: Workspace, model: Knowing
) -> None:
    model.known["Potsherd"] = ("Potsherds", "same", False)
    model.known["Find"] = ("Finding", "same", True)
    model.known["Amphore"] = ("Potsherds", "same", True)

    output = match(project)

    # (Potsherds was shown for another thing of the group: it may be named all the same.)
    assert "Amphore = Potsherds" in pairs(alignments(project)[0])
    assert "Potsherd = Potsherds" not in pairs(alignments(project)[0])
    assert "Lost their partner to a stronger pair:" in output
    assert "  Potsherd = Potsherds; kept is Amphore = Potsherds" in output


def test_where_nothing_is_found_no_alignment_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = HEAD + "@prefix : <http://example.org/one#> .\n:Shipwrecks a owl:Class .\n"
    other = HEAD + "@prefix : <http://example.org/other#> .\n:Shipwreck a owl:Class .\n"
    project = a_project(tmp_path, one=one, other=other)
    the_model_is(monkeypatch, Knowing(replies=[]))

    output = match(project, names=("one", "other"))

    assert "There is no pair: no alignment was kept." in output
    assert alignments(project) == []


# ----- groups ---------------------------------------------------------------------------------


def many(prefix: str, names: list[str]) -> str:
    text = HEAD + f"@prefix : <http://example.org/{prefix}#> .\n"
    return text + "".join(f":{name} a owl:Class .\n" for name in names)


# Five kinds of things, each written in four ways that are alike.
KINDS = ("Amphora", "Basilica", "Necropolis", "Shipwreck", "Fibula")
MANY_FINDS = many("finds", [f"{kind}_{way}" for way in ("a", "b", "c", "d") for kind in KINDS])
MANY_OBJECTS = many("objects", [f"{kind}_{way}s" for kind in KINDS for way in "vwxyz"])


def test_things_that_share_candidates_stand_in_one_request(tmp_path: Path) -> None:
    project = a_project(tmp_path, finds=MANY_FINDS, objects=MANY_OBJECTS)
    first, second = (project.load_snapshot(name).ontology for name in ("finds", "objects"))

    plan = plan_groups(first, second, "finds", "objects", limit=5, group_size=4)

    kinds = [{short_name(thing.iri).split("_")[0] for thing in group} for group in plan.groups]
    assert sorted(kinds, key=str) == sorted([{kind} for kind in KINDS], key=str)
    assert plan.most_requests == 10


def test_the_same_ontologies_always_give_the_same_groups(tmp_path: Path) -> None:
    # The kept answers rest on it: another group would be another question.
    project = a_project(tmp_path, finds=MANY_FINDS, objects=MANY_OBJECTS)
    first, second = (project.load_snapshot(name).ontology for name in ("finds", "objects"))

    one, other = (plan_groups(first, second, "finds", "objects").groups for _ in range(2))

    assert one == other
    assert sum(len(group) for group in one) == 20
    assert max(len(group) for group in one) == 10


def test_a_thing_is_not_asked_about_if_nothing_scores_enough(project: Workspace) -> None:
    first, second = (project.load_snapshot(name).ontology for name in ("finds", "objects"))

    plan = plan_groups(first, second, "finds", "objects")

    assert [short_name(iri) for iri in plan.unlike] == ["Zither"]
    assert all(thing.candidates[0].score >= LEAST_LIKE for group in plan.groups for thing in group)


def test_a_pair_that_is_easy_in_a_part_and_has_a_rival_outside_it_is_asked_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two classes of the first are called Head, in two branches.
    text = HEAD + "@prefix : <http://example.org/finds#> .\n"
    for name, label, above in (
        ("Statue", "Statue", ""),
        ("h1", "Head", "Statue"),
        ("Body", "Body", ""),
        ("h2", "Head", "Body"),
    ):
        text += f':{name} a owl:Class ; rdfs:label "{label}"'
        text += f" ; rdfs:subClassOf :{above} .\n" if above else " .\n"
    other = many("objects", ["Head", "Torso", "Limb", "Trunk", "Arm"])
    project = a_project(tmp_path, finds=text, objects=other)
    knowing = Knowing(replies=[], known={"h1": ("Head", "same", True)})
    the_model_is(monkeypatch, knowing)

    match(project, "--source-root", "Statue")

    assert 'class h1 "Head"' in knowing.questions(1)[0]
    # The names agree, and the model said so too.
    assert pairs(alignments(project)[0]) == {"h1 = Head": "by a judgment and equal names"}


# ----- a dry run ------------------------------------------------------------------------------


def test_a_dry_run_says_what_it_would_take_and_asks_and_keeps_nothing(
    project: Workspace, model: Knowing
) -> None:
    output = match(project, "--dry-run", "--group-size", "2")

    assert (
        "Requests: 2 in the first round and at most 2 in the second, in groups of 2; one call "
        "makes at most 50." in output
    )
    assert "Nothing was asked and nothing was kept." in output
    assert model.sent == []
    assert alignments(project) == []
    assert JudgmentStore(project.judgments_dir).all() == []


# ----- nothing is lost ------------------------------------------------------------------------


def test_a_call_that_reaches_the_limit_keeps_what_it_has_and_the_next_goes_on(
    project: Workspace, model: Knowing
) -> None:
    stopped = match(project, "--group-size", "2", "--max-judgments", "2")

    (alignment,) = alignments(project)
    assert "Not decided yet:" in stopped
    assert f"run it again with --alignment {alignment.id} to go on." in stopped
    assert "Bowl = Bowl" in pairs(alignment)
    before = len(model.sent)

    finished = match(project, "--group-size", "2", "--alignment", alignment.id)

    # One alignment still, with everything; what was answered was not asked again.
    (whole,) = alignments(project)
    assert whole.id == alignment.id
    assert set(pairs(whole)) == {
        "Bowl = Bowl",
        "Shipwrecks = Shipwreck",
        "Amphore = Amphora",
        "Potsherd < Pottery",
    }
    assert "2 of them kept already" in finished
    assert "Not decided yet" not in finished
    assert before == 2
    assert len({sent.text for sent in model.sent}) == len(model.sent)


def test_when_the_model_breaks_off_the_pairs_so_far_are_kept_and_the_error_says_where(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    the_model_is(monkeypatch, Knowing(replies=[], known=dict(KNOWN), breaks_after=2))

    output = match(project, "--group-size", "2")

    (alignment,) = alignments(project)
    assert "Error: the model cannot be reached" in output
    assert f"kept in alignment {alignment.id}. Go on with --alignment {alignment.id}" in output
    assert "Bowl = Bowl" in pairs(alignment)


def test_the_same_call_again_asks_nothing(project: Workspace, model: Knowing) -> None:
    match(project)
    asked = len(model.sent)

    match(project)

    assert len(model.sent) == asked
    first, second = alignments(project)
    assert pairs(first) == pairs(second)


# ----- into one alignment, part by part --------------------------------------------------------


@pytest.fixture
def two_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``finds`` have two parts: at most five things, and no branch by itself."""

    monkeypatch.setattr(parts, "LARGEST_PART", 5)


def part_with(project: Workspace, name: str) -> str:
    """Return the number of the part of ``finds`` that holds this class."""

    ontology = project.load_snapshot("finds").ontology
    return next(
        str(part.number)
        for part in parts_of(ontology)
        if name in {short_name(iri) for iri in part.things}
    )


@pytest.mark.usefixtures("two_parts")
def test_the_parts_of_an_ontology_are_matched_into_one_alignment(
    project: Workspace, model: Knowing
) -> None:
    one, other = part_with(project, "Bowl"), part_with(project, "Zither")
    assert one != other
    model.known["Zither"] = ("Mudguard", "same", True)

    match(project, "--source-part", one)
    (alignment,) = alignments(project)
    assert alignment.part_of("source").startswith(f"part {one}, ")
    match(project, "--source-part", other, "--alignment", alignment.id)

    (whole,) = alignments(project)
    assert "Amphore = Amphora" in pairs(whole)
    assert whole.part_of("source") == f"parts {min(one, other)} and {max(one, other)}"


def test_what_the_alignment_has_stays_and_another_partner_is_named(
    project: Workspace, model: Knowing
) -> None:
    runner.invoke(
        app,
        [
            "alignment",
            "save",
            "finds",
            "objects",
            "Amphore=Pottery",
            "--project",
            str(project.root),
        ],
    )
    (by_hand,) = alignments(project)

    output = match(project, "--alignment", by_hand.id)

    (alignment,) = alignments(project)
    assert pairs(alignment)["Amphore = Pottery"] == "by hand"
    assert "Amphore = Amphora" not in pairs(alignment)
    assert "Not kept, since the alignment has another partner already:" in output
    assert "  Amphore = Amphora; there is Amphore = Pottery" in output


def test_a_rejected_pair_does_not_come_back(project: Workspace, model: Knowing) -> None:
    match(project)
    (alignment,) = alignments(project)
    rejected = tuple(
        pair.model_copy(update={"status": "rejected"}) if "Amphore" in pair.source else pair
        for pair in alignment.pairs
    )
    AlignmentStore(project.alignments_dir).save(alignment.model_copy(update={"pairs": rejected}))

    match(project, "--alignment", alignment.id)

    (after,) = alignments(project)
    assert after.pairs == rejected


def test_a_removed_pair_does_not_come_back_and_takes_no_partner_from_another(
    project: Workspace, model: Knowing
) -> None:
    # Both choose Potsherds. Amphore is sure of it, so it has the partner.
    model.known["Amphore"] = ("Potsherds", "same", True)
    model.known["Potsherd"] = ("Potsherds", "same", False)
    match(project)
    (alignment,) = alignments(project)
    assert "Amphore = Potsherds" in pairs(alignment)
    at = ["--project", str(project.root)]
    wrong = ["Amphore=Potsherds", "Bowl=Bowl"]
    runner.invoke(app, ["alignment", "remove", alignment.id, *wrong, *at])

    output = match(project, "--alignment", alignment.id)

    (after,) = alignments(project)
    assert "Amphore = Potsherds" not in pairs(after)
    assert "Bowl = Bowl" not in pairs(after)
    assert "Potsherd = Potsherds" in pairs(after)
    assert "Not kept, since they were removed from the alignment before:" in output
    assert "  Amphore = Potsherds" in output.splitlines()


# ----- what is refused -------------------------------------------------------------------------


def test_an_agent_adds_to_its_own_alignment_only(project: Workspace, model: Knowing) -> None:
    first = as_agent(project, "run 1")
    assert first.ok, first.text
    (alignment,) = alignments(project)
    asked = len(model.sent)

    other = as_agent(project, "run 2", alignment=alignment.id)

    assert not other.ok
    assert f"alignment {alignment.id} was not made here" in other.text
    assert len(model.sent) == asked


def test_an_alignment_of_the_other_direction_or_of_an_older_ontology_is_refused(
    project: Workspace, model: Knowing
) -> None:
    match(project)
    (alignment,) = alignments(project)
    asked = len(model.sent)

    turned = match(project, "--alignment", alignment.id, names=("objects", "finds"))
    accept_proposal(project, propose_add(project, "finds", ":Chair a owl:Class .").id)
    changed = match(project, "--alignment", alignment.id)

    assert f"alignment {alignment.id} is from 'finds' to 'objects'" in turned
    assert "'finds' has changed since" in changed
    assert len(model.sent) == asked


@pytest.mark.parametrize(
    "option", [["--alignment", "a-0000000000"], ["--dry-run"], ["--group-size", "5"]]
)
@pytest.mark.parametrize("method", ["words", "judgments"])
def test_what_is_for_this_method_is_refused_with_the_others(
    project: Workspace, model: Knowing, option: list[str], method: str
) -> None:
    words = ["alignment", "match", "finds", "objects", "--method", method, *option]
    result = runner.invoke(app, [*words, "--project", str(project.root)])

    assert result.exit_code == 1
    assert result.output == f'Error: {option[0]} is for the method "grouped" only\n'
    assert model.sent == []


def test_asked_anew_everything_has_to_fit_into_one_call(project: Workspace, model: Knowing) -> None:
    match(project)
    asked = len(model.sent)

    refused = match(project, "--anew", "--max-judgments", "1")
    match(project, "--anew")

    assert "asked anew, every question is asked again in one call: up to 2 requests" in refused
    assert len(model.sent) == 2 * asked


def test_an_answer_that_leaves_a_thing_out_is_sent_back(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    not_all = calls((ANSWER, {"things": [{"thing": 1, "candidates": []}]}))
    unknown = calls((ANSWER, {"things": [{"thing": n, "candidates": [99]} for n in (1, 2, 3, 4)]}))
    none = calls((ANSWER, {"things": [{"thing": n, "candidates": []} for n in (1, 2, 3, 4)]}))
    model = the_model_is(monkeypatch, ScriptedProvider([not_all, unknown, none]))

    output = match(project)

    told = [answer.text for sent in model.sent for answer in sent.answers]
    assert "Things 2, 3, 4 have no entry; every thing needs one." in told[0]
    assert "99 is none of them" in told[1]
    assert "4 with none" in output


def test_another_chat_program_is_not_given_the_method(project: Workspace, model: Knowing) -> None:
    context = ToolContext(workspace=project, caller="mcp", through_mcp=True)

    result = default_registry().run(
        context, "match_ontologies", {"source": "finds", "target": "objects", "method": "grouped"}
    )

    assert not result.ok
    assert "--method grouped" in result.text
    assert model.sent == []


# ----- for a model, and the debug log -----------------------------------------------------------


def test_a_model_is_told_the_tool_to_go_on_with_and_not_the_command(
    project: Workspace, model: Knowing
) -> None:
    result = as_agent(project, max_judgments=1)

    (alignment,) = alignments(project)
    assert f"call it again with alignment set to {alignment.id} to go on." in result.text
    assert f"See it with show_alignment and the id {alignment.id}" in result.text
    assert "semantic-agent" not in result.text


def test_the_assistant_has_the_method_and_is_not_shown_the_size_of_a_group() -> None:
    tool = default_registry().find("match_ontologies")
    assert tool is not None

    shown = tool.schema()["properties"]
    assert "grouped" in shown["method"]["enum"]
    assert {"alignment", "dry_run"} <= set(shown)
    assert "group_size" not in shown
    assert "match_ontologies" in AGENTS["assistant"].tools
    assert "match_ontologies" not in AGENTS["matcher"].tools


def test_the_debug_log_says_what_was_decided_and_never_what_was_answered(
    project: Workspace, model: Knowing
) -> None:
    words = ["alignment", "match", "finds", "objects", "--method", "grouped"]
    runner.invoke(
        app,
        [
            "--debug",
            *words,
            "--group-size",
            "2",
            "--max-judgments",
            "2",
            "--project",
            str(project.root),
        ],
    )

    log = log_of(project)
    assert "grouped: 'finds' asks, the smaller side, with 6 thing(s): 1 easy, 1 not asked" in log
    assert "4 to ask about in 2 group(s) of at most 2" in log
    assert "first round j-" in log
    assert "the limit of 2 new judgments in one call was reached" in log
    assert "is Amphora." not in log
