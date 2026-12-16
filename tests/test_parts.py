"""Tests for the list of parts: a large ontology cut up, to match it a part at a time.

``alignment parts A B`` and the tool ``find_parts`` cut the smaller of two
ontologies into numbered parts and say how much work is in each. A part is
then named by its number: ``--source-part 2``, or the argument
``source_part``. These tests go through how an ontology is cut, the
numbers, what a line of the list says, the use of a part afterwards, what
is refused, and the debug log.

A real part has up to 200 things. Here a part has at most six, and a branch
of three is a part of its own, so that the ontologies can be read.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.catalog import tools_given_to
from semantic_agent.alignments import AlignmentStore, parts
from semantic_agent.alignments.parts import parts_of
from semantic_agent.cli import app
from semantic_agent.ontology import Ontology
from semantic_agent.ontology.records import short_name
from semantic_agent.switches import switches_of
from semantic_agent.tools import Tool, ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""


def classes(prefix: str, *lines: str, properties: str = "") -> str:
    """Write an ontology: each line is a class and what it is a subclass of.

    ``"Vase Vessel"`` is a class Vase, a subclass of Vessel; ``"Vessel"`` a
    class that is a subclass of nothing; ``"Amphora Vessel Find"`` one with
    two superclasses.
    """

    text = HEAD + f"@prefix : <http://example.org/{prefix}#> .\n"
    for line in lines:
        name, *above = line.split()
        text += f":{name} a owl:Class"
        text += "".join(f" ; rdfs:subClassOf :{one}" for one in above) + " .\n"
    for name in properties.split():
        text += f":{name} a owl:ObjectProperty .\n"
    return text


# Ten classes and two properties. Vessel has four classes in its branch, Tool
# three; Coin and Bead have nothing below them.
FINDS = classes(
    "finds",
    "Find",
    "Vessel Find",
    "Bowl Vessel",
    "Cup Vessel",
    "Jar Vessel",
    "Tool Find",
    "Axe Tool",
    "Knife Tool",
    "Bead Find",
    "Coin Find",
    properties="foundAt madeOf",
)
# A larger one, in which some of those have a partner with the same name.
OBJECTS = classes(
    "objects",
    "Object",
    "Container Object",
    "Bowl Container",
    "Cup Container",
    "Jars Container",
    "Implement Object",
    "Axe Implement",
    "Knives Implement",
    "Ornament Object",
    "Beads Ornament",
    "Ring Ornament",
    "Brooch Ornament",
    "Pin Ornament",
    "Money Object",
    properties="foundAt madeFrom",
)


@pytest.fixture(autouse=True)
def small_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a part have at most six things, and a branch of three be a part of its own."""

    monkeypatch.setattr(parts, "LARGEST_PART", 6)
    monkeypatch.setattr(parts, "OWN_PART", 3)


def a_project(folder: Path, **ontologies: str) -> Workspace:
    """Make a project with these ontologies, each given as Turtle."""

    manifest = ""
    for name, text in ontologies.items():
        (folder / f"{name}.ttl").write_text(text, encoding="utf-8")
        manifest += f'[ontologies.{name}]\nsource = "{name}.ttl"\n\n'
    write_manifest(folder, manifest)
    return Workspace.load(folder)


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    return a_project(tmp_path, finds=FINDS, objects=OBJECTS)


def the_ontology(project: Workspace, name: str) -> Ontology:
    return project.load_snapshot(name).ontology


def cut(ontology: Ontology) -> dict[str, list[str]]:
    """Cut an ontology, and return the names of the things of each part under its name."""

    return {
        part.name: sorted(short_name(iri) for iri in part.things) for part in parts_of(ontology)
    }


def as_agent(project: Workspace, tool: str, **given: object) -> ToolResult:
    return default_registry().run(ToolContext(workspace=project, caller="run 1"), tool, given)


def typed(project: Workspace, *words: str) -> tuple[int, str]:
    result = runner.invoke(app, [*words, "--project", str(project.root)])
    return result.exit_code, result.output


def log_of(project: Workspace) -> str:
    (log_file,) = (project.cache_dir / "logs").glob("*.log")
    return log_file.read_text(encoding="utf-8")


# ----- how an ontology is cut -------------------------------------------------------------


def test_large_branches_are_parts_and_small_ones_are_gathered(project: Workspace) -> None:
    assert cut(the_ontology(project, "finds")) == {
        # The branches that are large enough, each a part of its own ...
        "Tool and its descendants": ["Axe", "Knife", "Tool"],
        "Vessel and its descendants": ["Bowl", "Cup", "Jar", "Vessel"],
        # ... the class above them, with the small branches below it ...
        "Find and 2 branches below it, Bead to Coin": ["Bead", "Coin", "Find"],
        # ... and the properties by themselves.
        "2 properties, foundAt to madeOf": ["foundAt", "madeOf"],
    }


def test_an_ontology_that_fits_into_one_part_is_one_part(tmp_path: Path) -> None:
    project = a_project(tmp_path, small=classes("small", "Find", "Coin Find", "Bead Find"))

    assert cut(the_ontology(project, "small")) == {
        "Find and its descendants": ["Bead", "Coin", "Find"]
    }


def test_many_classes_side_by_side_are_gathered_up_to_the_largest_part(tmp_path: Path) -> None:
    # Eight classes with nothing above and nothing below them.
    project = a_project(tmp_path, flat=classes("flat", *"ABCDEFGH"))

    assert cut(the_ontology(project, "flat")) == {
        "6 branches at the top, A to F": list("ABCDEF"),
        "2 branches at the top, G to H": list("GH"),
    }


def test_small_branches_that_do_not_fit_with_their_superclass_name_it_all_the_same(
    tmp_path: Path,
) -> None:
    below = [f"{letter} Find" for letter in "ABCDEFG"]
    project = a_project(tmp_path, finds=classes("finds", "Find", *below))

    assert list(cut(the_ontology(project, "finds"))) == [
        "Find and 5 branches below it, A to E",
        "2 branches below Find, F to G",
    ]


def test_every_thing_is_in_exactly_one_part_and_no_part_is_too_large(tmp_path: Path) -> None:
    # Both stands below two classes, and a damaged file holds a ring: One is
    # a subclass of Two, and Two of One. The ring has no top.
    project = a_project(
        tmp_path,
        odd=classes(
            "odd", *"ABCDEFG", "Both A B", "Below Both", "One Two", "Two One", properties="p q"
        ),
    )
    ontology = the_ontology(project, "odd")

    found = parts_of(ontology)

    every_thing = [iri for part in found for iri in part.things]
    assert sorted(every_thing) == sorted([*ontology.classes, *ontology.properties])
    assert max(len(part.things) for part in found) <= 6


def test_a_very_deep_hierarchy_is_cut_too(tmp_path: Path) -> None:
    # 1,500 classes, each a subclass of the one before.
    chain = ["C0", *(f"C{number} C{number - 1}" for number in range(1, 1500))]
    project = a_project(tmp_path, deep=classes("deep", *chain))

    found = parts_of(the_ontology(project, "deep"))

    assert sum(len(part.things) for part in found) == 1500


def test_the_numbers_do_not_depend_on_the_order_in_which_the_file_was_read(
    project: Workspace,
) -> None:
    ontology = the_ontology(project, "objects")
    other_way_round = replace(
        ontology,
        classes=dict(reversed(ontology.classes.items())),
        properties=dict(reversed(ontology.properties.items())),
    )

    assert parts_of(other_way_round) == parts_of(ontology)
    assert [part.number for part in parts_of(ontology)] == [1, 2, 3, 4, 5]


# ----- what the list says ------------------------------------------------------------------


def test_the_smaller_ontology_is_cut_whichever_is_named_first(project: Workspace) -> None:
    one_way = typed(project, "alignment", "parts", "finds", "objects")
    other_way = typed(project, "alignment", "parts", "objects", "finds")

    assert one_way == other_way
    assert one_way[0] == 0
    assert one_way[1].startswith(
        "'finds' is the smaller of the two, with 12 classes and properties; 'objects' has 16.\n"
        "It is cut into 4 parts. Each row is one part of 'finds':\n"
    )


def row_of(output: str, part: str) -> dict[str, str]:
    """Return the numbers of one line of the list, each under the heading of its column."""

    lines = output.splitlines()
    heading = next(line for line in lines if line.split()[:3] == ["finds", "part", "things"])
    # Only the columns of numbers, which stand in front of the words.
    names = heading.split("mostly in")[0].replace("finds part", "part").split()
    line = next(line for line in lines if part in line)
    return dict(zip(names, line.split(), strict=False))


def test_a_line_counts_the_work_in_a_part_and_the_last_one_adds_it_up(project: Workspace) -> None:
    _, output = typed(project, "alignment", "parts", "finds", "objects")

    # Of Axe, Knife and Tool: Axe has a partner of the same name, Knife is
    # like Knives, and nothing is written like Tool.
    tools = row_of(output, "Tool and its descendants")
    assert (tools["things"], tools["easy"], tools["open"], tools["none"]) == ("3", "1", "1", "1")
    # Axe, Bowl, Cup and foundAt are the easy ones.
    every_part = row_of(output, "  all  ")
    assert (every_part["part"], every_part["things"], every_part["easy"]) == ("all", "12", "4")
    assert "alignment candidates finds objects --method letters --source-part 1" in output


def test_every_number_of_a_part_says_whose_it_is(project: Workspace) -> None:
    # Both ontologies have a part 1 and a part 2, and they are different things.
    _, output = typed(project, "alignment", "parts", "finds", "objects")

    heading = next(line for line in output.splitlines() if "things" in line and "easy" in line)
    assert "finds part" in heading
    assert "mostly in these objects parts" in heading
    assert heading.endswith("what the finds part is")
    # The numbers of the other's parts are explained below the list, each with its name.
    _, below = output.split("numbers of their own. Those named above are:\n")
    number = number_of(project, "objects", "Container and its descendants")
    assert f"  objects part {number}  Container and its descendants" in below


def test_the_list_says_what_its_columns_count(project: Workspace) -> None:
    _, output = typed(project, "alignment", "parts", "finds", "objects")

    lines = output.splitlines()
    assert "  easy  has a partner with the same letters in a label, and no rival" in lines
    assert "  open  has candidates, and someone has to judge them" in lines
    assert "  none  has no candidate at all" in lines
    # A column that is not there is not explained.
    assert not any(line.startswith("  in both") for line in lines)


def test_the_list_says_how_many_pairs_an_alignment_has_from_each_part(project: Workspace) -> None:
    # Made the other way round: from the ontology that is not cut.
    as_agent(
        project,
        "save_alignment",
        source="objects",
        target="finds",
        pairs=[{"source": "Axe", "target": "Axe"}, {"source": "Knives", "target": "Knife"}],
    )
    (alignment,) = AlignmentStore(project.alignments_dir).all()

    result = as_agent(
        project, "find_parts", source="finds", target="objects", alignment=alignment.id
    )

    assert row_of(result.text, "Tool and its descendants")["pairs"] == "2"
    assert row_of(result.text, "Vessel and its descendants")["pairs"] == "0"


def test_a_model_is_told_the_tool_to_go_on_with(project: Workspace) -> None:
    result = as_agent(project, "find_parts", source="finds", target="objects")

    assert (
        "call match_ontologies with source 'finds', target 'objects', method 'grouped' and "
        "source_part set to its number." in result.text
    )
    assert "call find_candidates with source 'finds', target 'objects'" in result.text
    assert "semantic-agent" not in result.text


def test_a_model_is_told_the_call_in_the_order_in_which_it_named_the_two(
    project: Workspace,
) -> None:
    # `finds` is cut all the same. The pairs are kept from objects to finds.
    result = as_agent(project, "find_parts", source="objects", target="finds")

    assert (
        "To match one finds part with the whole of 'objects', call match_ontologies with source "
        "'objects', target 'finds', method 'grouped' and target_part set to its number."
        in result.text
    )


def test_two_ontologies_with_nothing_in_them_to_match(tmp_path: Path) -> None:
    project = a_project(tmp_path, one=HEAD, other=HEAD)

    code, output = typed(project, "alignment", "parts", "one", "other")

    assert (code, output) == (
        0,
        "'one' has no class and no property: there is nothing to cut into parts.\n",
    )


# ----- a part, named by its number ----------------------------------------------------------


def number_of(project: Workspace, ontology: str, name: str) -> int:
    """Return the number of the part that has this name."""

    return next(p.number for p in parts_of(the_ontology(project, ontology)) if p.name == name)


def test_candidates_are_looked_for_for_one_part_only(project: Workspace) -> None:
    tools = number_of(project, "finds", "Tool and its descendants")

    code, output = typed(
        project, "alignment", "candidates", "finds", "objects", "--source-part", str(tools)
    )

    assert code == 0
    head, *lines = output.splitlines()
    assert head.startswith(f"finds (part {tools}, Tool and its descendants) -> objects: 3 classes")
    assert [line.split(":")[0] for line in lines] == ["class Axe", "class Knife", "class Tool"]


def test_candidates_are_looked_for_in_one_part_only(project: Workspace) -> None:
    containers = number_of(project, "objects", "Container and its descendants")

    result = as_agent(
        project,
        "find_candidates",
        source="finds",
        target="objects",
        target_part=containers,
        method="letters",
    )

    assert "class Bowl: 1.00 Bowl (easy)" in result.text
    # Axe has its partner in another part.
    assert "1.00 Axe" not in result.text


def test_a_part_is_matched_and_the_alignment_says_which(project: Workspace) -> None:
    vessels = number_of(project, "finds", "Vessel and its descendants")

    code, _ = typed(
        project,
        *["alignment", "match", "finds", "objects", "--method", "words"],
        *["--source-part", str(vessels)],
    )
    (alignment,) = AlignmentStore(project.alignments_dir).all()
    _, shown = typed(project, "alignment", "show", alignment.id)
    _, listed = typed(project, "alignment", "list")

    assert code == 0
    assert sorted(short_name(pair.source) for pair in alignment.pairs) == ["Bowl", "Cup"]
    assert f"of finds only: part {vessels}, Vessel and its descendants" in shown
    assert "finds (a part) -> objects" in listed


def test_every_tool_that_takes_a_root_or_a_block_takes_the_number_of_a_part() -> None:
    for name in ("find_candidates", "judge_candidates", "match_ontologies"):
        tool = default_registry().find(name)
        assert tool is not None
        assert {"source_part", "target_part"} <= set(tool.parameters.model_fields), name


# ----- what is refused ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "why"),
    [
        (["--source-part", "9"], "'finds' has no part 9; it has the parts 1 to 4"),
        (["--target-part", "9"], "'objects' has no part 9; it has the parts 1 to 5"),
        (
            ["--source-part", "1", "--source-root", "Tool"],
            "name a part of the first ontology by its number, or by a root or a block, not by both",
        ),
    ],
)
def test_a_part_that_is_not_named_well_is_refused(
    project: Workspace, options: list[str], why: str
) -> None:
    code, output = typed(project, "alignment", "candidates", "finds", "objects", *options)

    assert code == 1
    assert output == f"Error: {why}\n"


def test_the_number_of_a_part_cannot_stand_beside_a_pair_that_is_named(project: Workspace) -> None:
    words = ["alignment", "judge", "finds", "objects", "Axe", "--with", "Axe"]

    code, output = typed(project, *words, "--source-part", "1")

    assert code == 1
    assert "--source-part cannot be used with --with" in output


def test_an_alignment_between_other_ontologies_is_refused(tmp_path: Path) -> None:
    project = a_project(tmp_path, finds=FINDS, objects=OBJECTS, flat=classes("flat", "Axe"))
    pair = {"source": "Axe", "target": "Axe"}
    as_agent(project, "save_alignment", source="finds", target="flat", pairs=[pair])
    (alignment,) = AlignmentStore(project.alignments_dir).all()

    code, output = typed(
        project, "alignment", "parts", "finds", "objects", "--alignment", alignment.id
    )

    assert code == 1
    assert "is between 'finds' and 'flat', not between 'finds' and 'objects'" in output


# ----- who has the tool, and the debug log --------------------------------------------------


def test_the_tool_only_reads_and_the_assistant_has_it_and_the_small_matcher_does_not() -> None:
    tool = default_registry().find("find_parts")
    assert tool is not None

    assert (tool.effect, tool.command) == ("read", "alignment parts")
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    assert "find_parts" in AGENTS["assistant"].tools
    assert "find_parts" not in AGENTS["matcher"].tools


def test_the_small_matcher_is_shown_nothing_of_the_numbers_and_the_assistant_is(
    project: Workspace,
) -> None:
    def find_candidates_of(agent: str) -> Tool:
        given = tools_given_to(AGENTS[agent], default_registry(), switches_of(project))
        tool = given.find("find_candidates")
        assert tool is not None
        return tool

    small, assistant = find_candidates_of("matcher"), find_candidates_of("assistant")

    by_number = {"source_part", "target_part"}
    assert by_number <= set(assistant.schema()["properties"])
    assert not by_number & set(small.schema()["properties"])
    # It has the other four, as before, and nothing it reads names a number.
    assert {"source_root", "source_block", "target_root", "target_block"} <= set(
        small.schema()["properties"]
    )
    assert "_part" not in small.description


def test_an_agent_without_the_list_is_refused_if_it_sends_a_number(project: Workspace) -> None:
    given = tools_given_to(AGENTS["matcher"], default_registry(), switches_of(project))

    result = given.run(
        ToolContext(workspace=project, caller="run 1"),
        "find_candidates",
        {"source": "finds", "target": "objects", "source_part": 1},
    )

    assert not result.ok
    assert "'source_part' of 'find_candidates' takes what another tool gives" in result.text


def test_the_debug_log_says_which_ontology_was_cut_and_why(project: Workspace) -> None:
    runner.invoke(
        app, ["--debug", "alignment", "parts", "objects", "finds", "--project", str(project.root)]
    )

    assert (
        "cut 'finds' into 4 part(s), since it is not the larger of the two (12 things, "
        "'objects' has 16): the smallest has 2, the largest 4"
    ) in log_of(project)


def test_the_debug_log_says_that_there_is_no_part_of_a_number(project: Workspace) -> None:
    words = ["alignment", "candidates", "finds", "objects", "--source-part", "9"]

    runner.invoke(app, ["--debug", *words, "--project", str(project.root)])

    assert "no part 9 of 'finds': it has 4 part(s)" in log_of(project)
