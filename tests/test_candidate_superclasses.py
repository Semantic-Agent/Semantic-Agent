"""Tests for the candidate superclasses of a new concept.

``subsumption superclasses NAME LABEL`` lists the classes of one ontology
that may be superclasses of a concept the ontology does not have yet, by
the words of its label. No model is asked.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS, missing_tools
from semantic_agent.agents.catalog import is_built
from semantic_agent.cli import app
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.ontology.candidate_superclasses import candidate_superclasses
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/periods#"

# One small ontology:
#
#     Period
#       Copper_age           also labelled "Kupferzeit"
#         Late_Copper_age
#         Middle_Copper_age
#       Bronze_age
#         Early_Bronze_age
#       Stone_age
#     Site
#       Copper_mine
#     follows                a property
PERIODS_TTL = """\
@prefix : <http://example.org/periods#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Period a owl:Class .
:Copper_age a owl:Class ; rdfs:subClassOf :Period ; rdfs:label "Kupferzeit"@de .
:Late_Copper_age a owl:Class ; rdfs:subClassOf :Copper_age .
:Middle_Copper_age a owl:Class ; rdfs:subClassOf :Copper_age .
:Bronze_age a owl:Class ; rdfs:subClassOf :Period .
:Early_Bronze_age a owl:Class ; rdfs:subClassOf :Bronze_age .
:Stone_age a owl:Class ; rdfs:subClassOf :Period .
:Site a owl:Class .
:Copper_mine a owl:Class ; rdfs:subClassOf :Site .
:follows a owl:ObjectProperty ; rdfs:label "follows the copper age" .
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project with the one ontology, ``periods``."""

    (tmp_path / "periods.ttl").write_text(PERIODS_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.periods]\nsource = "periods.ttl"\n')
    return tmp_path


def superclasses(project: Path, *words: str) -> tuple[int, list[str]]:
    """Run ``semantic-agent subsumption superclasses periods WORDS``; return status and lines."""

    result = runner.invoke(
        app, ["subsumption", "superclasses", "periods", *words, "--project", str(project)]
    )
    return result.exit_code, result.output.splitlines()


def names_of(lines: list[str]) -> list[str]:
    """The classes of the lines of candidates, in their order: the third word of each."""

    return [line.split()[2] for line in lines[1:]]


# ----- the rule --------------------------------------------------------------------------


def test_the_subclasses_that_share_words_speak_for_their_superclass(project: Path) -> None:
    status, lines = superclasses(project, "Early Copper Age")

    assert status == 0
    # Seven classes share words with the label; Period and Site share
    # none, and are candidates through their subclasses.
    assert lines[0] == 'periods: 9 candidate superclasses for "Early Copper Age", by its words'
    # Copper_age shares words itself, and two of its subclasses do: it
    # stands first. The line names them.
    assert lines[1].split("  ", 1)[1] == (
        'class Copper_age "Kupferzeit"  shares words itself; 2 subclasses share words: '
        "Late_Copper_age, Middle_Copper_age"
    )
    # Period shares no word with the label: its three subclasses speak for
    # it, the one with the highest score first.
    period = next(line for line in lines if "  class Period  " in line)
    assert period.split("  ", 2)[2] == (
        '3 subclasses share words: Copper_age "Kupferzeit", Bronze_age, Stone_age'
    )
    # A class with no subclass that shares words is a candidate by its own words.
    early = next(line for line in lines if "  class Early_Bronze_age  " in line)
    assert early.endswith("  shares words itself")
    # A property is no candidate, whatever its words.
    assert "follows" not in "\n".join(lines)


def test_the_number_is_the_own_score_and_half_of_each_such_subclass(project: Path) -> None:
    ontology = Workspace.load(project).load_snapshot("periods").ontology
    hierarchy = hierarchy_of(ontology)

    found = candidate_superclasses(ontology, "periods", hierarchy, ["Early Copper Age"])

    by_class = {one.iri.removeprefix(NS): one for one in found.candidates}
    copper = by_class["Copper_age"]
    late, middle = by_class["Late_Copper_age"], by_class["Middle_Copper_age"]
    assert copper.subclasses == (NS + "Late_Copper_age", NS + "Middle_Copper_age")
    assert copper.number == pytest.approx(
        copper.own_score + 0.5 * (late.own_score + middle.own_score)
    )
    # A class that shares no word itself has the halves alone.
    period = by_class["Period"]
    assert period.own_score == 0
    assert period.number == pytest.approx(
        0.5 * sum(by_class[name].own_score for name in ("Copper_age", "Bronze_age", "Stone_age"))
    )
    # The highest number first.
    numbers = [one.number for one in found.candidates]
    assert numbers == sorted(numbers, reverse=True)
    assert found.candidates[0].iri == NS + "Copper_age"


def test_a_label_is_one_argument_or_several_words_and_further_labels_come_with_also(
    project: Path,
) -> None:
    _, as_words = superclasses(project, "Early", "Copper", "Age")
    _, as_one = superclasses(project, "Early Copper Age")
    status, with_another = superclasses(project, "Early Copper Age", "--also", "Kupferzeit")

    assert as_words == as_one
    # The second label has the very words of a label of Copper_age: its
    # own score is 1, and its number is higher than with the first alone.
    assert status == 0
    assert with_another[0] == (
        'periods: 9 candidate superclasses for "Early Copper Age", "Kupferzeit", by its words'
    )
    assert float(with_another[1].split()[0]) > float(as_one[1].split()[0])


# ----- how many, and a part --------------------------------------------------------------


def test_at_most_so_many_candidates_are_given_and_the_line_says_how_many_there_are(
    project: Path,
) -> None:
    status, lines = superclasses(project, "Early Copper Age", "--limit", "2")
    refused = superclasses(project, "Early Copper Age", "--limit", "51")

    assert status == 0
    assert lines[0] == (
        'periods: the first 2 of 9 candidate superclasses for "Early Copper Age", by its words'
    )
    assert len(lines) == 3
    assert refused == (1, ["Error: --limit must be between 1 and 50"])


def test_a_part_of_the_ontology_can_be_looked_at(project: Path) -> None:
    _, below_a_class = superclasses(project, "Early Copper Age", "--root", "Copper_age")
    # A block of two lines of the file, which is about Bronze_age and Early_Bronze_age.
    taken = runner.invoke(
        app, ["block", "get", "periods", "--lines", "9-10", "--project", str(project)]
    )
    assert taken.exit_code == 0, taken.output
    # The first line names the block: "Block b-8c8c3f041f@c42cb272  (new)".
    block = taken.output.split()[1].partition("@")[0]
    _, of_a_block = superclasses(project, "Early Copper Age", "--block", block)

    # Below Copper_age: that class and its two subclasses, and nothing of
    # another branch. Its subclasses still speak for it.
    assert below_a_class[0] == (
        'periods (Copper_age "Kupferzeit" and its descendants): 3 candidate superclasses '
        'for "Early Copper Age", by its words'
    )
    assert names_of(below_a_class) == ["Copper_age", "Late_Copper_age", "Middle_Copper_age"]
    assert "2 subclasses share words" in below_a_class[1]
    assert of_a_block[0].startswith(f"periods (block {block}): 2 candidate superclasses for ")
    assert sorted(names_of(of_a_block)) == ["Bronze_age", "Early_Bronze_age"]


def test_a_label_that_shares_no_word_has_no_candidate(project: Path) -> None:
    result = superclasses(project, "Renaissance")

    assert result == (
        0,
        [
            'periods: no candidate superclass for "Renaissance": no class shares a word with '
            "it, and no class has a subclass that does"
        ],
    )


# ----- the tool --------------------------------------------------------------------------


def call_as_the_assistant(project: Path, **arguments: object) -> ToolResult:
    """Call ``find_candidate_superclasses`` as a model does, for the ontology periods."""

    context = ToolContext(workspace=Workspace.load(project), caller="assistant")
    return default_registry().run(
        context, "find_candidate_superclasses", {"ontology": "periods", **arguments}
    )


def test_an_agent_gets_the_same_lines(project: Path) -> None:
    _, typed = superclasses(project, "Early Copper Age")

    result = call_as_the_assistant(project, labels=["Early Copper Age"])

    assert result.ok
    assert result.text.splitlines() == typed


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        pytest.param([], "a new concept is given 1 to 5 labels, and this one has 0", id="none"),
        pytest.param(
            ["a", "b", "c", "d", "e", "f"],
            "a new concept is given 1 to 5 labels, and this one has 6",
            id="six",
        ),
        pytest.param(
            ["Copper Age", "..."],
            "'...' has no word: a label is one or more words, by which classes are found",
            id="a label of signs only",
        ),
    ],
)
def test_labels_that_cannot_be_looked_for_are_refused(
    project: Path, labels: list[str], message: str
) -> None:
    result = call_as_the_assistant(project, labels=labels)

    assert not result.ok
    assert result.text == message


def test_a_part_that_is_named_badly_is_refused(project: Path) -> None:
    both = superclasses(project, "Copper", "--root", "Period", "--block", "b-0000000000")
    no_class = superclasses(project, "Copper", "--root", "follows")

    assert both == (
        1,
        ["Error: name a part of the ontology by a root or by a block, not by both"],
    )
    assert no_class[0] == 1
    assert "'follows' is not a class of 'periods'" in no_class[1][0]


def test_the_tool_has_its_command_and_its_place() -> None:
    tool = default_registry().find("find_candidate_superclasses")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == (
        "ontology",
        "read",
        "subsumption superclasses",
    )
    assert list(tool.schema()["properties"]) == ["ontology", "labels", "limit", "root", "block"]
    assert tool.only_for_a_person() == ()
    # It only reads: free in every mode, and offered to another chat program.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    assert "find_candidate_superclasses" not in NOT_OFFERED
    assert "find_candidate_superclasses" in AGENTS["assistant"].tools
    # The matcher is as it was.
    assert "find_candidate_superclasses" not in AGENTS["matcher"].tools


def test_the_placer_names_the_tool_and_is_still_not_built(project: Path) -> None:
    placer = AGENTS["placer"]

    # Every tool it names is there now ...
    assert "find_candidate_superclasses" in placer.tools
    assert missing_tools(placer, default_registry()) == []
    # ... and what it hands in is not written: it cannot be run.
    assert not is_built(placer)
    listed = runner.invoke(app, ["agent", "list"]).output.splitlines()
    assert "  not built yet  " in next(line for line in listed if line.startswith("placer"))
    run = runner.invoke(app, ["agent", "run", "placer", "Place it.", "--project", str(project)])
    assert run.exit_code == 1
    assert run.output.strip() == (
        "Error: agent 'placer' cannot run yet. It is not built yet: its tools are there; what "
        "it hands in, and the check of that, are not written."
    )
    # The agents that are written are built, the assistant too.
    assert all(is_built(AGENTS[name]) for name in ("explorer", "editor", "matcher", "assistant"))


# ----- in a chat, and the debug log ------------------------------------------------------


def test_the_command_can_be_typed_after_a_slash_in_a_chat(project: Path) -> None:
    from semantic_agent.agents.chat import ChatIO, ChatSession
    from semantic_agent.agents.scripted import ScriptedProvider
    from semantic_agent.cli_chat import run_command_in_chat

    shown: list[str] = []
    chat = ChatSession(
        Workspace.load(project),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=shown.append, ask=lambda _question: ""),
        person="ann",
        make_provider=lambda _config: ScriptedProvider([]),
        run_command=run_command_in_chat,  # as the terminal's chat has it
    )

    chat.handle("/subsumption superclasses periods Early Copper Age")

    assert 'periods: 9 candidate superclasses for "Early Copper Age", by its words' in "\n".join(
        shown
    )


def test_the_detailed_log_says_how_many_were_found(project: Path) -> None:
    words = ["subsumption", "superclasses", "periods", "Early Copper Age", "--limit", "3"]
    runner.invoke(app, ["--debug", *words, "--project", str(project)])
    (less_detailed,) = (project / ".semantic-space" / "cache" / "logs").glob("*.log")
    short = less_detailed.read_text(encoding="utf-8")
    less_detailed.unlink()
    runner.invoke(app, ["--debug-all", *words, "--project", str(project)])
    (detailed,) = (project / ".semantic-space" / "cache" / "logs").glob("*.log")

    line = (
        "candidate superclasses in 'periods' for a concept with 1 label(s): 7 class(es) share "
        "words, 9 candidate(s), 3 given"
    )
    # It only reads: a detail, and no line of the less detailed log.
    assert line in detailed.read_text(encoding="utf-8")
    assert "candidate superclasses in" not in short
