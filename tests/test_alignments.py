"""Tests for alignments: pairs between two ontologies of a project.

An alignment is a record (the ``alignments/`` folder): it is kept by
``save_alignment``, listed by ``list_alignments`` and shown by
``show_alignment``, each with a terminal command that does the same.

These tests go through: what is kept and what is refused; the files; the
three tools as a person and as a model call them; what the commands print;
what is said when an ontology has changed since; and what ``check``,
``remove`` and the debug log make of alignments.
"""

from pathlib import Path

import anyio
import pytest
from mcp import Client
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.agents.catalog import missing_tools
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.alignments import (
    BY_AN_AGENT,
    BY_HAND,
    Alignment,
    AlignmentError,
    AlignmentStore,
    NewPair,
    alignment_as_text,
    alignment_line,
    confidence_of,
    keep_alignment,
)
from semantic_agent.cli import app
from semantic_agent.mcp_server import build_server
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import ManifestError, Workspace, write_manifest

runner = CliRunner()

CMT = "http://example.org/cmt#"
CONFERENCE = "http://example.org/conference#"

CMT_TTL = """\
@prefix : <http://example.org/cmt#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Paper a owl:Class .
:Document a owl:Class .
:writes a owl:ObjectProperty .
"""

CONFERENCE_TTL = """\
@prefix : <http://example.org/conference#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person ; rdfs:label "Writer"@en .
:Contribution a owl:Class .
:Paper a owl:Class ; rdfs:subClassOf :Contribution .
:authorOf a owl:ObjectProperty .
"""

MANIFEST = (
    '[ontologies.cmt]\nsource = "cmt.ttl"\n\n[ontologies.conference]\nsource = "conference.ttl"\n'
)


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project with two small ontologies about conferences, ``cmt`` and ``conference``."""

    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    (tmp_path / "conference.ttl").write_text(CONFERENCE_TTL, encoding="utf-8")
    write_manifest(tmp_path, MANIFEST)
    return Workspace.load(tmp_path)


def authors() -> NewPair:
    """The pair that says an Author of ``cmt`` is an Author of ``conference``."""

    return NewPair(source=CMT + "Author", target=CONFERENCE + "Author")


def by_hand(workspace: Workspace, *pairs: NewPair) -> Alignment:
    """Keep an alignment of the two ontologies, as a person called ann makes one."""

    return keep_alignment(
        workspace, "cmt", "conference", list(pairs), method=BY_HAND, created_by="ann"
    )


def the_alignments(workspace: Workspace) -> list[Alignment]:
    return AlignmentStore(workspace.alignments_dir).all()


def typed(workspace: Workspace, *words: str) -> tuple[int, str]:
    """Run ``semantic-agent <words>`` in the project; return the exit code and what was printed."""

    result = runner.invoke(app, [*words, "--project", str(workspace.root)])
    return result.exit_code, result.output


# ----- keeping an alignment ---------------------------------------------------------


def test_an_alignment_holds_its_pairs_and_where_each_came_from(project: Workspace) -> None:
    narrower = NewPair(
        source=CMT + "Paper",
        target=CONFERENCE + "Contribution",
        relation="narrower",
        reason="A paper is one kind of contribution.",
    )

    alignment = by_hand(project, authors(), narrower)

    assert alignment.id.startswith("a-")
    assert (alignment.source, alignment.target) == ("cmt", "conference")
    assert (alignment.method, alignment.created_by) == ("by hand", "ann")
    first, second = alignment.pairs
    assert (first.source, first.target, first.relation) == (
        CMT + "Author",
        CONFERENCE + "Author",
        "same",
    )
    # Every pair waits for a person, and says how it was found.
    assert (first.status, first.found_by, first.based_on) == ("proposed", "by hand", "")
    assert (second.relation, second.reason) == ("narrower", "A paper is one kind of contribution.")
    # It is kept as a file of the project, and can be read back as it was.
    assert the_alignments(project) == [alignment]
    assert (project.alignments_dir / f"{alignment.id}.json").is_file()


def test_the_confidence_of_a_pair_is_set_by_how_it_was_found_not_by_a_model(
    project: Workspace,
) -> None:
    said_by_an_agent = NewPair(
        source=CMT + "Paper",
        target=CONFERENCE + "Paper",
        found_by=BY_AN_AGENT,
        model_confidence=0.97,
    )

    alignment = by_hand(project, authors(), said_by_an_agent)

    first, second = alignment.pairs
    assert first.confidence == confidence_of(BY_HAND) == 1.0
    # The agent's own number is kept beside the pair, and is not its confidence.
    assert second.confidence == confidence_of(BY_AN_AGENT) == 0.5
    assert second.model_confidence == 0.97
    assert first.model_confidence is None


def test_an_alignment_records_the_fingerprint_each_ontology_had(project: Workspace) -> None:
    alignment = by_hand(project, authors())

    assert alignment.source_fingerprint == project.load_snapshot("cmt").content_hash
    assert alignment.target_fingerprint == project.load_snapshot("conference").content_hash


def test_keeping_an_alignment_changes_neither_ontology(project: Workspace) -> None:
    before = (
        project.load_snapshot("cmt").content_hash,
        project.load_snapshot("conference").content_hash,
    )

    by_hand(project, authors())

    after = (
        project.load_snapshot("cmt").content_hash,
        project.load_snapshot("conference").content_hash,
    )
    assert after == before


def test_two_alignments_with_the_same_pairs_are_two_records(project: Workspace) -> None:
    first = by_hand(project, authors())
    second = by_hand(project, authors())

    assert first.id != second.id
    assert len(the_alignments(project)) == 2


# ----- what is refused --------------------------------------------------------------


def test_an_alignment_is_between_two_ontologies_of_the_project(project: Workspace) -> None:
    with pytest.raises(AlignmentError) as twice:
        keep_alignment(project, "cmt", "cmt", [authors()], method=BY_HAND, created_by="ann")
    with pytest.raises(ManifestError):
        keep_alignment(project, "cmt", "ekaw", [authors()], method=BY_HAND, created_by="ann")

    assert str(twice.value) == "an alignment is between two ontologies; 'cmt' was named twice"


def test_an_alignment_needs_a_pair(project: Workspace) -> None:
    with pytest.raises(AlignmentError) as refused:
        by_hand(project)

    assert str(refused.value) == "an alignment needs at least one pair"


@pytest.mark.parametrize(
    ("pair", "message"),
    [
        (
            NewPair(source=CMT + "Reviewer", target=CONFERENCE + "Author"),
            "Reviewer = Author: 'cmt' has nothing with the IRI http://example.org/cmt#Reviewer",
        ),
        (
            NewPair(source=CMT + "Author", target=CMT + "Author"),
            "Author = Author: 'conference' has nothing with the IRI http://example.org/cmt#Author",
        ),
        (
            NewPair(source=CMT + "Author", target=CONFERENCE + "authorOf"),
            "Author = authorOf: Author is a class and authorOf is a property; a pair is "
            "between two things of the same sort",
        ),
    ],
)
def test_a_pair_that_is_not_good_is_refused_in_words_that_name_it(
    project: Workspace, pair: NewPair, message: str
) -> None:
    with pytest.raises(AlignmentError) as refused:
        by_hand(project, pair)

    assert str(refused.value) == message


def test_a_pair_given_twice_is_refused(project: Workspace) -> None:
    with pytest.raises(AlignmentError) as refused:
        by_hand(project, authors(), authors())

    assert str(refused.value) == "Author = Author: this pair is given twice"


def test_nothing_is_kept_unless_every_pair_is_good(project: Workspace) -> None:
    bad = NewPair(source=CMT + "Author", target=CONFERENCE + "authorOf")

    with pytest.raises(AlignmentError):
        by_hand(project, authors(), bad)

    # Not the good pair either: an alignment that lacked a pair it was
    # given would be worse than a refusal.
    assert the_alignments(project) == []
    assert not project.alignments_dir.exists()


# ----- the files --------------------------------------------------------------------


def test_an_alignment_is_found_by_its_id_and_nothing_else(project: Workspace) -> None:
    alignment = by_hand(project, authors())
    store = AlignmentStore(project.alignments_dir)

    assert store.get(alignment.id) == alignment
    for wrong in ("a-0000000000", "a-1", "../config", "p-3f9a1c0b72", ""):
        with pytest.raises(AlignmentError) as refused:
            store.get(wrong)
        assert str(refused.value) == f"no alignment '{wrong}' in {project.alignments_dir}"


def test_a_file_that_holds_another_alignment_than_its_name_says_is_refused(
    project: Workspace,
) -> None:
    alignment = by_hand(project, authors())
    copy = project.alignments_dir / "a-0123456789.json"
    copy.write_text(
        (project.alignments_dir / f"{alignment.id}.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(AlignmentError) as refused:
        AlignmentStore(project.alignments_dir).get("a-0123456789")

    assert f"holds the alignment '{alignment.id}', not the alignment it is named after" in str(
        refused.value
    )


def test_a_copy_left_by_a_sync_program_is_not_a_second_alignment(project: Workspace) -> None:
    alignment = by_hand(project, authors())
    original = project.alignments_dir / f"{alignment.id}.json"
    copy = project.alignments_dir / f"{alignment.id}.sync-conflict-20261210-140211-ABCDEFG.json"
    copy.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")

    assert the_alignments(project) == [alignment]


def test_a_file_that_is_no_alignment_is_explained(project: Workspace) -> None:
    project.alignments_dir.mkdir()
    (project.alignments_dir / "a-0123456789.json").write_text('{"id": "a-0123456789"}', "utf-8")

    with pytest.raises(AlignmentError) as refused:
        the_alignments(project)

    assert "a-0123456789.json is not a valid alignment file:" in str(refused.value)


# ----- the three tools --------------------------------------------------------------

# What a person types, or a model gives, for three pairs.
THREE_PAIRS: list[dict[str, object]] = [
    {"source": "Author", "target": "Writer"},  # the second by its label
    {"source": "Paper", "target": "Contribution", "relation": "narrower"},
    {"source": CMT + "Document", "target": "Paper", "relation": "broader"},  # the first by its IRI
]


def as_a_person(workspace: Workspace, name: str, **arguments: object) -> ToolResult:
    """Run a tool as its terminal command does, for a person called ann."""

    context = ToolContext(workspace=workspace, person="ann")
    return default_registry().run_for_a_person(context, name, arguments)


def as_a_model(workspace: Workspace, name: str, **arguments: object) -> ToolResult:
    """Run a tool as the assistant of a chat calls it."""

    context = ToolContext(workspace=workspace, caller="assistant, chat r-0000000000", mode="manual")
    return default_registry().run(context, name, arguments)


def test_a_person_keeps_an_alignment_by_naming_things_as_they_would_anywhere(
    project: Workspace,
) -> None:
    result = as_a_person(
        project, "save_alignment", source="cmt", target="conference", pairs=THREE_PAIRS
    )

    (alignment,) = the_alignments(project)
    assert result == ToolResult(
        ok=True,
        text=(
            f"Kept alignment {alignment.id}: cmt -> conference, 3 pairs, each proposed. "
            f"See it with 'semantic-agent alignment show {alignment.id}'"
        ),
    )
    assert [(pair.source, pair.target, pair.relation) for pair in alignment.pairs] == [
        (CMT + "Author", CONFERENCE + "Author", "same"),
        (CMT + "Paper", CONFERENCE + "Contribution", "narrower"),
        (CMT + "Document", CONFERENCE + "Paper", "broader"),
    ]
    # Made by hand, by the person who ran the command.
    assert (alignment.method, alignment.created_by) == ("by hand", "ann")
    assert {pair.found_by for pair in alignment.pairs} == {"by hand"}


def test_an_assistant_keeps_one_without_a_question_and_it_says_who_made_it(
    project: Workspace,
) -> None:
    pairs = [{"source": "Author", "target": "Author", "reason": "Same name.", "confidence": 0.9}]

    result = as_a_model(project, "save_alignment", source="cmt", target="conference", pairs=pairs)

    (alignment,) = the_alignments(project)
    # A model is told a tool to call, not a command to type.
    assert result.text == (
        f"Kept alignment {alignment.id}: cmt -> conference, 1 pair, proposed. "
        f"See it with show_alignment and the id {alignment.id}"
    )
    assert (alignment.method, alignment.created_by) == (
        "by an agent",
        "assistant, chat r-0000000000",
    )
    (pair,) = alignment.pairs
    assert (pair.found_by, pair.reason, pair.status) == ("by an agent", "Same name.", "proposed")
    # Its own number is kept, and is not the pair's confidence.
    assert (pair.confidence, pair.model_confidence) == (0.5, 0.9)


def test_a_name_that_is_no_thing_is_answered_with_the_pair_it_stands_in(
    project: Workspace,
) -> None:
    pairs = [{"source": "Author", "target": "Author"}, {"source": "Authr", "target": "Author"}]

    to_a_person = as_a_person(
        project, "save_alignment", source="cmt", target="conference", pairs=pairs
    )
    to_a_model = as_a_model(
        project, "save_alignment", source="cmt", target="conference", pairs=pairs
    )

    assert to_a_person == ToolResult(
        ok=False,
        text=(
            "in the pair Authr = Author: nothing is called 'Authr' in ontology 'cmt'; "
            "try 'inspect cmt'"
        ),
    )
    assert to_a_model.text == (
        "in the pair Authr = Author: nothing is called 'Authr' in ontology 'cmt'. "
        "Use search_entities to find the right name"
    )
    assert the_alignments(project) == []


def test_the_alignments_are_listed_one_line_each(project: Workspace) -> None:
    assert as_a_model(project, "list_alignments").text == "No alignments."

    alignment = by_hand(project, authors())
    day = alignment.created_at.strftime("%Y-%m-%d")

    listed = as_a_model(project, "list_alignments")

    assert listed.text == f"{alignment.id}  cmt -> conference  1 pair: 1 proposed  by hand  {day}"
    assert alignment_line(alignment) == listed.text
    # Only those that an ontology is one side of.
    assert as_a_model(project, "list_alignments", ontology="conference").text == listed.text
    assert as_a_model(project, "list_alignments", ontology="ekaw").text == "No alignments."


def test_an_alignment_is_shown_with_its_pairs_in_columns(project: Workspace) -> None:
    as_a_person(project, "save_alignment", source="cmt", target="conference", pairs=THREE_PAIRS)
    (alignment,) = the_alignments(project)
    made = alignment.created_at.strftime("%Y-%m-%d %H:%M")
    cmt = alignment.source_fingerprint[:12]
    conference = alignment.target_fingerprint[:12]

    shown = as_a_model(project, "show_alignment", alignment=alignment.id)

    assert shown.text == (
        f"Alignment {alignment.id}: cmt -> conference\n"
        f"  made by hand by ann, {made}\n"
        f"  cmt at fingerprint {cmt}; conference at {conference}\n"
        "\n"
        # (The second ontology labels its Author "Writer": a name and a
        # label that share no word, so the label stands beside the name.)
        '  1  Author   = Author "Writer"  1.00  proposed  by hand\n'
        "  2  Paper    < Contribution     1.00  proposed  by hand\n"
        "  3  Document > Paper            1.00  proposed  by hand"
    )
    assert alignment_as_text(project, alignment) == shown.text


def test_shown_in_full_a_pair_has_its_iris_its_reason_and_the_models_number(
    project: Workspace,
) -> None:
    pairs = [{"source": "Author", "target": "Author", "reason": "Same name.", "confidence": 0.9}]
    as_a_model(project, "save_alignment", source="cmt", target="conference", pairs=pairs)
    (alignment,) = the_alignments(project)

    shown = as_a_model(project, "show_alignment", alignment=alignment.id, full=True)

    assert shown.text.endswith(
        '  1  Author = Author "Writer"  0.50  proposed  by an agent\n'
        "     source: http://example.org/cmt#Author\n"
        "     target: http://example.org/conference#Author\n"
        "     reason: Same name.\n"
        "     the model's own number: 0.90"
    )


def test_an_alignment_that_is_not_there_is_said_so(project: Workspace) -> None:
    result = as_a_model(project, "show_alignment", alignment="a-0000000000")

    assert not result.ok
    assert result.text.startswith("no alignment 'a-0000000000' in ")


# ----- an ontology that has changed since ---------------------------------------------


def test_an_ontology_that_has_changed_since_is_said_and_a_thing_that_is_gone_is_marked(
    project: Workspace,
) -> None:
    alignment = by_hand(
        project, authors(), NewPair(source=CMT + "Paper", target=CONFERENCE + "Paper")
    )
    # Somebody takes Author out of cmt.
    (project.root / "cmt.ttl").write_text(
        CMT_TTL.replace(":Author a owl:Class ; rdfs:subClassOf :Person .\n", ""), encoding="utf-8"
    )

    shown = alignment_as_text(project, alignment)

    assert "\n  cmt has changed since this alignment was made\n" in shown
    assert "conference has changed" not in shown
    assert (
        '  1  Author = Author "Writer"  1.00  proposed  by hand  (Author is no longer in cmt)'
    ) in shown
    assert shown.endswith("  2  Paper  = Paper            1.00  proposed  by hand")
    # The alignment itself is as it was.
    assert the_alignments(project) == [alignment]


def test_an_ontology_that_left_the_project_is_said_and_the_alignment_is_still_shown(
    project: Workspace,
) -> None:
    alignment = by_hand(project, authors())
    write_manifest(project.root, '[ontologies.cmt]\nsource = "cmt.ttl"\n')

    shown = alignment_as_text(Workspace.load(project.root), alignment)

    assert "\n  conference is no longer an ontology of the project\n" in shown
    assert shown.endswith("  1  Author = Author  1.00  proposed  by hand")


# ----- the commands -----------------------------------------------------------------


def test_the_command_reads_each_pair_as_it_is_typed(project: Workspace) -> None:
    code, output = typed(
        project,
        "alignment",
        "save",
        "cmt",
        "conference",
        "Author=Writer",
        "Paper=Contribution:narrower",
        "Document=Paper:broader",
        "writes=authorOf",
        "--by",
        "ann",
        "--note",
        "a first try",
    )

    (alignment,) = the_alignments(project)
    assert code == 0
    assert output == (
        f"Kept alignment {alignment.id}: cmt -> conference, 4 pairs, each proposed. "
        f"See it with 'semantic-agent alignment show {alignment.id}'\n"
    )
    assert [pair.relation for pair in alignment.pairs] == ["same", "narrower", "broader", "same"]
    assert (alignment.created_by, alignment.note) == ("ann", "a first try")


def test_a_thing_may_be_typed_by_its_whole_iri_also_with_a_word_after_the_pair(
    project: Workspace,
) -> None:
    # An IRI has colons of its own; only the word at the end is the relation.
    pair = f"{CMT}Paper={CONFERENCE}Contribution:narrower"

    code, _output = typed(project, "alignment", "save", "cmt", "conference", pair)

    (alignment,) = the_alignments(project)
    assert code == 0
    assert alignment.pairs[0].relation == "narrower"
    assert alignment.pairs[0].target == CONFERENCE + "Contribution"


@pytest.mark.parametrize("wrong", ["AuthorAuthor", "=Author", "Author=", "Author:narrower"])
def test_what_is_not_a_pair_is_answered_with_how_to_write_one(
    project: Workspace, wrong: str
) -> None:
    code, output = typed(project, "alignment", "save", "cmt", "conference", wrong)

    assert code == 1
    assert output == (
        f"Error: '{wrong}' is not a pair; write a pair as SOURCE=TARGET, and "
        "SOURCE=TARGET:narrower or SOURCE=TARGET:broader for a pair that is not the same\n"
    )
    assert the_alignments(project) == []


def test_list_and_show_print_what_their_tools_give(project: Workspace) -> None:
    alignment = by_hand(project, authors())

    listed = typed(project, "alignment", "list")
    shown = typed(project, "alignment", "show", alignment.id)
    in_full = typed(project, "alignment", "show", alignment.id, "--full")

    assert listed == (0, alignment_line(alignment) + "\n")
    assert shown == (0, alignment_as_text(project, alignment) + "\n")
    assert in_full == (0, alignment_as_text(project, alignment, full=True) + "\n")


def test_without_a_name_the_alignment_is_made_by_user(project: Workspace) -> None:
    typed(project, "alignment", "save", "cmt", "conference", "Author=Author")

    assert the_alignments(project)[0].created_by == "User"


# ----- the three tools among the others ---------------------------------------------


def test_keeping_an_alignment_proposes_and_the_other_two_only_look() -> None:
    registry = default_registry()
    by_name = {tool.name: tool for tool in registry.all() if tool.group == "alignments"}
    # A fourth tool of the group writes an alignment as a file: it reaches
    # outside the project, and has tests of its own (test_alignment_export.py).
    assert by_name.pop("export_alignment").effect == "outside"
    # Two more find pairs: candidates by words, and matching. They have
    # tests of their own (test_candidates.py).
    assert by_name.pop("find_candidates").effect == "read"
    assert by_name.pop("match_ontologies").effect == "propose"
    # One lists the parts of a large ontology (test_parts.py).
    assert by_name.pop("find_parts").effect == "read"
    # And one says what an alignment is missing (test_missing.py).
    assert by_name.pop("find_missing").effect == "read"
    # And two ask a model and keep its answers: about the candidates of
    # every thing, and about the pairs a caller names (test_judging.py).
    assert by_name.pop("judge_candidates").effect == "write"
    assert by_name.pop("judge_pairs").effect == "write"
    # Adding pairs to an alignment has tests of its own (test_add_pairs.py).
    assert by_name.pop("add_pairs").effect == "propose"
    # So has removing them (test_remove_pairs.py).
    assert by_name.pop("remove_pairs").effect == "propose"

    assert sorted(by_name) == ["list_alignments", "save_alignment", "show_alignment"]
    assert by_name["save_alignment"].effect == "propose"
    assert by_name["list_alignments"].effect == by_name["show_alignment"].effect == "read"
    # All three are free in every mode, and each has its command.
    for tool in by_name.values():
        assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    assert [by_name[name].command for name in sorted(by_name)] == [
        "alignment list",
        "alignment save",
        "alignment show",
    ]


def test_the_assistant_has_the_three_and_the_matcher_keeps_its_pairs_with_one() -> None:
    registry = default_registry()

    assert {"save_alignment", "list_alignments", "show_alignment"} <= set(AGENTS["assistant"].tools)
    # The matcher keeps what it finds with `save_alignment`, and every
    # tool it names is built (see test_matcher.py).
    assert "save_alignment" in AGENTS["matcher"].tools
    assert missing_tools(AGENTS["matcher"], registry) == []


def test_a_chat_program_is_offered_the_three(project: Workspace) -> None:
    alignment = by_hand(project, authors())

    async def scenario() -> tuple[list[str], str]:
        async with Client(build_server(project)) as client:
            listed = await client.list_tools()
            shown = await client.call_tool("list_alignments", {})
            text = "\n".join(part.text for part in shown.content)  # type: ignore[union-attr]
            return [tool.name for tool in listed.tools], text

    names, text = anyio.run(scenario)

    assert {"save_alignment", "list_alignments", "show_alignment"} <= set(names)
    assert text == alignment_line(alignment)


def test_in_a_chat_the_assistant_keeps_an_alignment_and_nobody_is_asked(
    project: Workspace,
) -> None:
    pairs = [{"source": "Author", "target": "Author"}]
    model = ScriptedProvider(
        [
            calls(("save_alignment", {"source": "cmt", "target": "conference", "pairs": pairs})),
            says("I kept one pair."),
        ]
    )
    questions: list[str] = []

    def ask(question: str) -> str:
        questions.append(question)
        return ""

    chat = ChatSession(
        project,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=lambda _text: None, ask=ask),
        person="ann",
        make_provider=lambda _config: model,
    )

    chat.handle("Keep that Author is the same in both.")

    (alignment,) = the_alignments(project)
    assert questions == []
    assert alignment.pairs[0].found_by == "by an agent"
    assert alignment.pairs[0].status == "proposed"
    assert alignment.created_by == chat.record.caller


# ----- check, remove and the debug log ----------------------------------------------


def test_check_says_nothing_of_alignments_that_can_be_read(project: Workspace) -> None:
    by_hand(project, authors())

    code, output = typed(project, "check")

    assert code == 0
    assert "alignments" not in output
    assert output.endswith("Everything is as recorded.\n")


def test_check_reports_an_alignment_that_cannot_be_read(project: Workspace) -> None:
    project.alignments_dir.mkdir()
    broken = project.alignments_dir / "a-0123456789.json"
    broken.write_text("{ not json", encoding="utf-8")

    code, output = typed(project, "check")

    assert code == 1
    assert f"alignments\n  PROBLEM  {broken} is not a valid alignment file:" in output
    assert "1 problem(s) found; nothing was changed" in output


def test_remove_counts_the_alignments_that_name_the_ontology_and_leaves_them(
    project: Workspace,
) -> None:
    alignment = by_hand(project, authors())

    code, output = typed(project, "remove", "conference")

    assert code == 0
    assert (
        "  0 block(s), 0 proposal(s) and 1 alignment(s) that name 'conference' stay in the "
        "project, as records.\n"
    ) in output
    assert the_alignments(Workspace.load(project.root)) == [alignment]


def test_remove_of_an_ontology_without_alignments_prints_what_it_printed(
    tmp_path: Path,
) -> None:
    (tmp_path / "cmt.ttl").write_text(CMT_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.cmt]\nsource = "cmt.ttl"\n')

    result = runner.invoke(app, ["remove", "cmt", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "alignment" not in result.output


def log_of(workspace: Workspace, level: str, *words: str) -> str:
    """Run a command in debug mode and return the text of its log."""

    runner.invoke(app, [level, *words, "--project", str(workspace.root)])
    logs = sorted(workspace.cache_dir.joinpath("logs").glob("*.log"))
    return logs[-1].read_text(encoding="utf-8")


def test_an_alignment_that_is_kept_and_a_pair_that_is_refused_are_in_the_log(
    project: Workspace,
) -> None:
    kept = log_of(
        project, "--debug", "alignment", "save", "cmt", "conference", "Author=Author", "--by", "ann"
    )
    refused = log_of(
        project, "--debug", "alignment", "save", "cmt", "conference", "Author=authorOf"
    )

    (alignment,) = the_alignments(project)
    assert (
        f"alignments  kept the alignment {alignment.id} of 'cmt' and 'conference': "
        "1 pair(s), made by hand by ann"
    ) in kept
    assert (
        "alignments  refused a pair: Author = authorOf: Author is a class and authorOf is a "
        "property"
    ) in refused


def test_reading_an_alignment_is_a_detail_of_the_log(project: Workspace) -> None:
    alignment = by_hand(project, authors())

    less = log_of(project, "--debug", "alignment", "show", alignment.id)
    detailed = log_of(project, "--debug-all", "alignment", "show", alignment.id)

    line = f"alignments  read the alignment {alignment.id}: 'cmt' and 'conference', 1 pair(s)"
    assert line in detailed
    assert line not in less
