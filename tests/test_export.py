"""Tests for exporting an ontology, with its accepted changes, as one file.

The test ontology consists of an original file and an overlay. An export
must contain both, must leave both untouched, and must read back as the same
ontology.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.cli import app
from semantic_agent.ontology import OntologyError, export_ontology, load_graph, load_ontology
from semantic_agent.ontology.formulas import say_the_same
from semantic_agent.tools import Question, ToolContext, ToolResult, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

# The original ontology. Book has a restriction, so that the export also has
# to carry a nameless formula, not just plain statements.
LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://example.org/lib> a owl:Ontology .
:Person a owl:Class ; rdfs:label "Person"@en, "人"@zh .
:Book a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :writtenBy ; owl:someValuesFrom :Person ] .
:writtenBy a owl:ObjectProperty ; rdfs:domain :Book ; rdfs:range :Person .
"""

# An accepted change: one new class.
OVERLAY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` containing ``text`` and return the path."""

    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def library(tmp_path: Path) -> tuple[Path, Path]:
    """The original file and the overlay of the library ontology."""

    source = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = write(tmp_path / "library.accepted.ttl", OVERLAY_TTL)
    return source, overlay


# `parametrize` runs the test once for each file ending.
@pytest.mark.parametrize("ending", [".ttl", ".owl", ".rdf", ".nt", ".jsonld"])
def test_export_reads_back_as_the_same_ontology(
    library: tuple[Path, Path], tmp_path: Path, ending: str
) -> None:
    source, overlay = library
    target = tmp_path / f"exported{ending}"

    statements = export_ontology(source, overlay, target)

    expected = load_ontology(source, overlay)
    exported = load_ontology(target)  # the export alone, with no overlay
    assert exported.classes == expected.classes
    assert exported.properties == expected.properties
    assert exported.iri == "http://example.org/lib"
    assert NS + "Novel" in exported.classes  # the accepted change is included
    assert statements == 14  # 12 in the original file, 2 in the overlay


def test_export_keeps_formulas_and_labels_in_every_language(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library
    target = tmp_path / "exported.owl"

    export_ontology(source, overlay, target)
    exported = load_ontology(target)

    book = exported.classes[NS + "Book"]
    assert [expression.text() for expression in book.superclass_expressions] == [
        "writtenBy some Person"
    ]
    assert exported.classes[NS + "Person"].label("zh") == "人"


def test_export_leaves_the_original_and_the_overlay_untouched(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library

    export_ontology(source, overlay, tmp_path / "exported.ttl")

    assert source.read_text(encoding="utf-8") == LIBRARY_TTL
    assert overlay.read_text(encoding="utf-8") == OVERLAY_TTL


def test_export_refuses_to_write_over_the_ontology_s_own_files(
    library: tuple[Path, Path],
) -> None:
    source, overlay = library

    with pytest.raises(OntologyError, match="own files"):
        export_ontology(source, overlay, source, overwrite=True)
    with pytest.raises(OntologyError, match="own files"):
        export_ontology(source, overlay, overlay, overwrite=True)

    assert source.read_text(encoding="utf-8") == LIBRARY_TTL


def test_export_replaces_an_existing_file_only_when_told_to(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library
    target = write(tmp_path / "exported.ttl", "# something else\n")

    with pytest.raises(OntologyError, match="already exists"):
        export_ontology(source, overlay, target)
    assert target.read_text(encoding="utf-8") == "# something else\n"

    export_ontology(source, overlay, target, overwrite=True)
    assert NS + "Novel" in load_ontology(target).classes


def test_export_rejects_a_file_ending_that_is_not_an_rdf_format(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library

    with pytest.raises(OntologyError, match="not an RDF file ending"):
        export_ontology(source, overlay, tmp_path / "exported.docx")


def test_export_to_rdf_xml_explains_when_a_property_name_does_not_fit(tmp_path: Path) -> None:
    # RDF/XML writes each property as an XML element name, and "123" is not a
    # legal name. The same ontology can be exported as Turtle.
    source = write(
        tmp_path / "numbers.ttl",
        "<http://example.org/a> <http://example.org/property/123> <http://example.org/b> .\n",
    )

    with pytest.raises(OntologyError, match=r"try a \.ttl file"):
        export_ontology(source, None, tmp_path / "exported.owl")
    assert not (tmp_path / "exported.owl").exists()  # nothing half-written is left

    assert export_ontology(source, None, tmp_path / "exported.ttl") == 1


# ----- an export that would not be the ontology ----------------------------------

PREFIXES = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

# A text with a "form feed" character in it (written \u000C in Turtle). XML
# has no way to write that character, so the RDF/XML file cannot be read back.
FORM_FEED_TTL = PREFIXES + ':Book a owl:Class ; rdfs:comment "page\\u000Cbreak" .\n'

# A class, and a nameless thing of that class that refers to itself. Written
# as JSON-LD, only the first of the three statements comes back.
SELF_REFERENCE_TTL = PREFIXES + ":Book a owl:Class .\n_:it a :Book ; :cites _:it .\n"

# A list of two whose second cell has a name of its own. Written as Turtle,
# the cell comes back without its name: five statements, as before.
NAMED_CELL_TTL = PREFIXES + (
    ":shelf :holds _:first .\n"
    "_:first rdf:first :Novel ; rdf:rest :secondCell .\n"
    ":secondCell rdf:first :Poem ; rdf:rest rdf:nil .\n"
)


@pytest.mark.parametrize(
    ("text", "ending"),
    [
        pytest.param(FORM_FEED_TTL, ".owl", id="cannot-be-read-back"),
        pytest.param(SELF_REFERENCE_TTL, ".jsonld", id="statements-are-lost"),
        pytest.param(NAMED_CELL_TTL, ".ttl", id="says-something-else"),
    ],
)
def test_an_export_that_is_not_the_ontology_leaves_the_target_as_it_was(
    tmp_path: Path, text: str, ending: str
) -> None:
    source = write(tmp_path / "library.ttl", text)
    new_target = tmp_path / "out" / f"new{ending}"
    old_target = write(tmp_path / f"old{ending}", "an earlier, good export\n")

    with pytest.raises(OntologyError):
        export_ontology(source, None, new_target)
    with pytest.raises(OntologyError) as refused:
        export_ontology(source, None, old_target, overwrite=True)

    # No new file, the earlier export is what it was, and nothing else is
    # left behind in its folder.
    assert not new_target.exists()
    assert old_target.read_text(encoding="utf-8") == "an earlier, good export\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["library.ttl", f"old{ending}"]
    # The message names the file that was asked for, and a way out.
    assert f"the export to {old_target} was not kept" in str(refused.value)
    assert ".nt" in str(refused.value)


@pytest.mark.parametrize("text", [FORM_FEED_TTL, SELF_REFERENCE_TTL, NAMED_CELL_TTL])
def test_n_triples_holds_what_the_other_formats_do_not(tmp_path: Path, text: str) -> None:
    source = write(tmp_path / "library.ttl", text)
    target = tmp_path / "exported.nt"

    statements = export_ontology(source, None, target)

    assert say_the_same(load_graph(target)[0], load_graph(source)[0])
    assert statements == len(load_graph(source)[0])


# ----- the export command -------------------------------------------------------


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` with the library ontology and its overlay."""

    write(root / "library.ttl", LIBRARY_TTL)
    write_manifest(root, '[ontologies.library]\nsource = "library.ttl"\n')
    # The overlay is kept in the workspace, in a folder named after the ontology.
    overlay = Workspace.load(root).ontology_overlay("library")
    overlay.parent.mkdir(parents=True)
    write(overlay, OVERLAY_TTL)


def test_export_command_writes_one_file(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    target = tmp_path / "out" / "library-full.owl"  # the folder does not exist yet

    result = runner.invoke(
        app, ["export", "library", "--to", str(target), "--project", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert f"Exported library: 14 statements to {target}" in result.output
    assert NS + "Novel" in load_ontology(target).classes


def test_export_command_reports_problems_without_a_traceback(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    arguments = ["--project", str(tmp_path)]

    unknown = runner.invoke(app, ["export", "papers", "--to", "x.ttl", *arguments])
    assert unknown.exit_code == 1
    assert "no ontology named 'papers'" in unknown.output

    over_original = runner.invoke(
        app, ["export", "library", "--to", str(tmp_path / "library.ttl"), "--force", *arguments]
    )
    assert over_original.exit_code == 1
    assert "is your own file of 'library'" in over_original.output
    assert "Traceback" not in over_original.output


def test_an_export_to_a_link_writes_the_file_the_link_leads_to(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    shared = tmp_path / "shared" / "library-full.ttl"  # a file in a folder for others
    shared.parent.mkdir()
    write(shared, "# an earlier export\n")
    link = tmp_path / "latest.ttl"
    link.symlink_to(shared)

    result = runner.invoke(
        app, ["export", "library", "--to", str(link), "--force", "--project", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert link.is_symlink()
    assert NS + "Novel" in load_ontology(shared).classes


def test_a_link_to_your_own_file_of_an_ontology_is_not_exported_over(tmp_path: Path) -> None:
    # The file a link leads to is the one that is written. So a link to your
    # own file is refused as that file is, also with --force.
    make_workspace(tmp_path)
    link = tmp_path / "latest.ttl"
    link.symlink_to(tmp_path / "library.ttl")

    result = runner.invoke(
        app, ["export", "library", "--to", str(link), "--force", "--project", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "is your own file of 'library'" in result.output
    assert (tmp_path / "library.ttl").read_text(encoding="utf-8") == LIBRARY_TTL
    assert link.is_symlink()


PAPERS_TTL = """\
@prefix : <http://example.org/papers#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Paper a owl:Class .
"""


@pytest.mark.parametrize("which_file", ["your own file", "the copy", "the overlay"])
def test_export_command_never_writes_over_a_file_of_another_ontology(
    tmp_path: Path, which_file: str
) -> None:
    # A project with two ontologies. The second one, papers, has all its
    # files: yours, the tool's own copy of it, and an overlay.
    make_workspace(tmp_path)
    write(tmp_path / "papers.ttl", PAPERS_TTL)
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n'
        '[ontologies.papers]\nsource = "papers.ttl"\n',
    )
    workspace = Workspace.load(tmp_path)
    workspace.ontology_dir("papers").mkdir(parents=True)
    files = {
        "your own file": workspace.ontology_origin("papers"),
        "the copy": write(workspace.ontology_base("papers"), PAPERS_TTL),
        "the overlay": write(workspace.ontology_overlay("papers"), "# nothing added yet\n"),
    }
    target = files[which_file]
    before = target.read_text(encoding="utf-8")

    # Exporting the first ontology onto a file of the second, with --force.
    result = runner.invoke(
        app, ["export", "library", "--to", str(target), "--force", "--project", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "of 'papers'" in result.output
    assert "export to another file" in result.output
    assert target.read_text(encoding="utf-8") == before


# ----- the tool: the assistant asks to export, and is run only after the user's yes --------
#
# ``export_ontology`` does what the command does. It writes a file, which
# reaches outside the project, so for a model it is run only after a yes.


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def in_a_chat(folder: Path, user: User) -> ToolContext:
    """The context of a tool that the assistant calls in a chat with this user."""

    return ToolContext(workspace=Workspace.load(folder), mode="manual", ask=user.ask)


def test_the_command_prints_what_the_tool_gives(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    target = tmp_path / "out.ttl"
    context = ToolContext(workspace=Workspace.load(tmp_path))

    by_the_tool = default_registry().run_for_a_person(
        context, "export_ontology", {"ontology": "library", "to": str(target)}
    )
    target.unlink()
    typed = runner.invoke(
        app, ["export", "library", "--to", str(target), "--project", str(tmp_path)]
    )

    assert by_the_tool.ok
    assert typed.output == f"{by_the_tool.text}\n"
    assert typed.output == f"Exported library: 14 statements to {target}\n"


def test_the_assistant_exports_only_after_the_users_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    make_workspace(project)
    # The program runs in another folder than the project's.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    user = User("yes")

    result = default_registry().run(
        in_a_chat(project, user), "export_ontology", {"ontology": "library", "to": "out.ttl"}
    )

    # A path without a folder in front is counted from the project folder,
    # and the user is shown the file with its full path, and nothing above.
    (question,) = user.asked
    assert question.shown == ""
    assert question.line == f"The assistant asks to export 'library' to {project / 'out.ttl'}."
    # After the yes the assistant reads the command's line.
    assert result == ToolResult(ok=True, text="Exported library: 14 statements to out.ttl")
    assert NS + "Novel" in load_ontology(project / "out.ttl").classes
    assert not (elsewhere / "out.ttl").exists()


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: 'library' was not exported."),
        ("", "The user did not decide: 'library' was not exported."),
        (
            "as N-Triples please",
            'The user did not say yes, and wrote: "as N-Triples please". '
            "'library' was not exported.",
        ),
    ],
)
def test_without_a_yes_nothing_is_exported_and_the_assistant_is_told(
    tmp_path: Path, answer: str, told: str
) -> None:
    make_workspace(tmp_path)

    result = default_registry().run(
        in_a_chat(tmp_path, User(answer)),
        "export_ontology",
        {"ontology": "library", "to": "out.ttl"},
    )

    assert result == ToolResult(ok=False, text=told)
    assert not (tmp_path / "out.ttl").exists()


def test_a_file_that_exists_is_replaced_only_with_force_and_the_question_says_so(
    tmp_path: Path,
) -> None:
    make_workspace(tmp_path)
    target = write(tmp_path / "out.ttl", "# an earlier export\n")
    user = User("yes")
    context = in_a_chat(tmp_path, user)
    arguments = {"ontology": "library", "to": "out.ttl"}

    # Without force the assistant reads at once that the file is there.
    # The user is not asked, and the file is as it was.
    without = default_registry().run(context, "export_ontology", arguments)
    assert without == ToolResult(
        ok=False,
        text="out.ttl already exists; set force to true to ask the user to replace it",
    )
    assert user.asked == []
    assert target.read_text(encoding="utf-8") == "# an earlier export\n"

    # With force the user is asked, and told that a file is replaced.
    replaced = default_registry().run(context, "export_ontology", {**arguments, "force": True})
    (question,) = user.asked
    assert question.line == (
        f"The assistant asks to export 'library' to {target}, replacing the file that is there."
    )
    assert replaced.ok
    assert NS + "Novel" in load_ontology(target).classes


@pytest.mark.parametrize(
    ("to", "why"),
    [
        ("library.ttl", "library.ttl is your own file of 'library'; export to another file"),
        ("out.pdf", "out.pdf: not an RDF file ending"),
    ],
)
def test_an_export_that_cannot_be_made_is_refused_before_the_user_is_asked(
    tmp_path: Path, to: str, why: str
) -> None:
    make_workspace(tmp_path)
    user = User()  # any question would find no answer, and fail the test
    before = (tmp_path / "library.ttl").read_text(encoding="utf-8")

    result = default_registry().run(
        in_a_chat(tmp_path, user),
        "export_ontology",
        {"ontology": "library", "to": to, "force": True},
    )

    assert not result.ok
    assert result.text.startswith(why)
    assert user.asked == []
    assert (tmp_path / "library.ttl").read_text(encoding="utf-8") == before


def test_an_export_is_never_written_into_the_tools_own_records(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    space = tmp_path / ".semantic-space"
    # A link in the project folder that leads into the workspace.
    (tmp_path / "out").symlink_to(space / "blocks", target_is_directory=True)
    (space / "blocks").mkdir(exist_ok=True)
    before = sorted(path.name for path in space.rglob("*"))
    user = User()  # any question would find no answer, and fail the test

    for to in (".semantic-space/blocks/x.ttl", "out/x.ttl", str(space / "x.ttl")):
        # For the assistant: refused before the user is asked.
        result = default_registry().run(
            in_a_chat(tmp_path, user), "export_ontology", {"ontology": "library", "to": to}
        )
        assert not result.ok, to
        assert "where the tool keeps its own records; export to another place" in result.text
        # And for a person at the terminal, who names a file from the folder
        # they are in: the place is the tool's, not a place for files.
        typed = runner.invoke(
            app, ["export", "library", "--to", str(tmp_path / to), "--project", str(tmp_path)]
        )
        assert typed.exit_code == 1, to
        assert "where the tool keeps its own records" in typed.output

    assert user.asked == []
    assert sorted(path.name for path in space.rglob("*")) == before


def test_the_debug_log_says_which_rule_refused_an_export(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    target = tmp_path / ".semantic-space" / "x.ttl"

    runner.invoke(
        app, ["--debug", "export", "library", "--to", str(target), "--project", str(tmp_path)]
    )

    (log,) = (tmp_path / ".semantic-space" / "cache" / "logs").glob("*.log")
    assert f"not exported to {target}: it is in a project's .semantic-space" in log.read_text(
        encoding="utf-8"
    )


def test_an_export_is_never_written_among_the_tools_settings(
    tmp_path: Path, system_home: Path
) -> None:
    make_workspace(tmp_path)

    typed = runner.invoke(
        app,
        ["export", "library", "--to", str(system_home / "x.ttl"), "--project", str(tmp_path)],
    )

    assert typed.exit_code == 1
    assert "is among this program's own files; export to another place" in typed.output
    assert not (system_home / "x.ttl").exists()


def test_a_path_as_a_tool_writes_it_for_a_model_is_read_back(tmp_path: Path) -> None:
    # What a model reads never holds the full path of the project: a tool
    # writes it as <workspace>. A model may hand such a path back.
    make_workspace(tmp_path)
    user = User("no")

    default_registry().run(
        in_a_chat(tmp_path, user),
        "export_ontology",
        {"ontology": "library", "to": "<workspace>/exports/out.ttl"},
    )

    (question,) = user.asked
    assert question.line == (
        f"The assistant asks to export 'library' to {tmp_path / 'exports' / 'out.ttl'}."
    )


def test_where_nobody_can_be_asked_nothing_is_exported_for_a_model(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    context = ToolContext(workspace=Workspace.load(tmp_path), mode="-p")

    result = default_registry().run(
        context, "export_ontology", {"ontology": "library", "to": "out.ttl"}
    )

    assert result.text == (
        "export_ontology is not run in -p mode: nobody is there to ask. "
        "A person can do it with 'semantic-agent export'"
    )
    assert not (tmp_path / "out.ttl").exists()


def test_only_the_assistant_has_export_ontology() -> None:
    assert [agent.name for agent in AGENTS.values() if "export_ontology" in agent.tools] == [
        "assistant"
    ]
