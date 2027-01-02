"""Tests for the tool with which an assistant writes a new file: ``write_file``.

A new file may be written anywhere in the project folder. A file that is
there is never written again whole: that is ``edit_file``'s work, piece by
piece and after the user's yes (``test_edit_file.py``). Nothing is written
in the hidden workspace, outside the project folder, or under a name on
the list. A text must have the form its file's ending claims.

Every test runs with a home folder and a system workspace of its own (the
fixtures in ``conftest.py``).
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.cli import app
from semantic_agent.files import MOST_CHARACTERS
from semantic_agent.mcp_server import NOT_OFFERED
from semantic_agent.tools import Question, ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
"""
MANIFEST = '[ontologies.library]\nsource = "library.ttl"\n'

# What stands in the user's own notes, which no test may find changed.
NOTES = "A loan lasts three weeks.\n"

REPORT = "# Report\n\nThe library has one class.\n"

# What follows the rule in a refusal of a place that is not in the project folder.
ONLY_THERE = (
    ". You write and change files only inside the project folder, and never in its hidden workspace"
)


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project in the folder ``project``, with an ontology and a file of the user's notes.

    The project is one folder below the test's own, so that a test can
    name places beside it: places outside the project.
    """

    root = tmp_path / "project"
    root.mkdir()
    (root / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    (root / "notes.md").write_text(NOTES, encoding="utf-8")
    write_manifest(root, MANIFEST)
    return Workspace.load(root)


def write(project: Workspace, file: str | Path, content: str = REPORT) -> ToolResult:
    """Call ``write_file`` as the assistant does."""

    context = ToolContext(workspace=project, caller="assistant")
    return default_registry().run(context, "write_file", {"file": str(file), "content": content})


def everything_there_was(project: Workspace) -> dict[str, bytes]:
    """Every file of the project, with what it holds, but for the logs of the workspace."""

    found = {}
    for path in project.root.rglob("*"):
        relative = path.relative_to(project.root)
        if path.is_file() and relative.parts[:2] != (".semantic-space", "cache"):
            found[str(relative)] = path.read_bytes()
    return found


# ----- writing a new file ----------------------------------------------------------------


@pytest.mark.parametrize(
    "file", ["assistant/report.md", "report.md", "reports/2026/december/report.md"]
)
def test_a_new_file_is_written_anywhere_in_the_project_folder(
    project: Workspace, file: str
) -> None:
    before = everything_there_was(project)

    result = write(project, file)

    # The folders that were missing are made, and the file holds the text as given.
    assert result == ToolResult(ok=True, text=f"Wrote {file}: 3 lines, 37 bytes.")
    written = project.root / file
    assert written.read_text(encoding="utf-8") == REPORT
    # Nothing is left of the temporary name it was written under.
    assert [path.name for path in written.parent.iterdir() if path.name.endswith(".part")] == []
    # And nothing that was there is touched.
    after = everything_there_was(project)
    assert {name: content for name, content in after.items() if name != file} == before


@pytest.mark.parametrize(
    "written_as",
    ["assistant/report.md", "<workspace>/assistant/report.md", "assistant/tables/../report.md"],
)
def test_the_answer_names_the_file_as_it_is_counted_from_the_project_folder(
    project: Workspace, written_as: str
) -> None:
    result = write(project, written_as)

    assert result.text == "Wrote assistant/report.md: 3 lines, 37 bytes."
    assert (project.root / "assistant" / "report.md").is_file()


def test_a_full_path_into_the_project_is_taken_too(project: Workspace) -> None:
    result = write(project, project.root / "assistant" / "report.md")

    assert result.ok
    assert (project.root / "assistant" / "report.md").read_text(encoding="utf-8") == REPORT


def test_a_large_file_says_its_size_in_kilobytes(project: Workspace) -> None:
    result = write(project, "assistant/long.txt", "a line of text\n" * 2000)

    assert result.text == "Wrote assistant/long.txt: 2,000 lines, 29 KB."


def test_the_model_is_told_where_a_new_file_belongs_if_the_user_names_no_place() -> None:
    tool = default_registry().find("write_file")

    assert tool is not None
    assert (
        "Where the user names no place, write into the folder assistant/, such as "
        "assistant/report.md."
    ) in tool.description


# ----- a file that is there --------------------------------------------------------------


@pytest.mark.parametrize("file", ["notes.md", "assistant/report.md"])
def test_a_file_that_is_there_is_never_written_again_whole(project: Workspace, file: str) -> None:
    # A file of the user's, and one the assistant wrote itself a moment ago.
    write(project, "assistant/report.md")
    before = everything_there_was(project)

    result = write(project, file, "replaced by the assistant\n")

    assert result == ToolResult(
        ok=False,
        text=(
            f"{file} is there already, and a file that is there is never written again "
            "whole. To change it, give the pieces to edit_file, which asks the user; or write "
            "a new file under another name"
        ),
    )
    assert everything_there_was(project) == before


def test_the_same_content_again_writes_nothing_and_is_no_refusal(project: Workspace) -> None:
    write(project, "assistant/report.md")

    result = write(project, "assistant/report.md")

    assert result == ToolResult(
        ok=True, text="assistant/report.md holds exactly this already: nothing was written."
    )


def test_a_folder_is_no_file_to_write(project: Workspace) -> None:
    write(project, "assistant/notes/report.md")

    result = write(project, "assistant/notes")

    assert result == ToolResult(ok=False, text="assistant/notes is a folder; name a file")


# ----- where it may not write ------------------------------------------------------------


@pytest.mark.parametrize(
    ("file", "rule"),
    [
        pytest.param("../beside.md", "it is not inside the project folder", id="outside"),
        pytest.param("assistant/../../beside.md", "it is not inside the project folder", id=".."),
        pytest.param(
            ".semantic-space/config.toml", "it is in a project's .semantic-space", id="manifest"
        ),
        pytest.param(
            ".semantic-space/proposals/p-0000000000.json",
            "it is in a project's .semantic-space",
            id="a record",
        ),
        pytest.param(
            ".semantic-space/blocks/new.json", "it is in a project's .semantic-space", id="new"
        ),
    ],
)
def test_nothing_is_written_outside_the_project_or_in_the_hidden_workspace(
    project: Workspace, file: str, rule: str
) -> None:
    before = everything_there_was(project)

    result = write(project, file, "written by the assistant\n")

    assert result == ToolResult(ok=False, text=f"{file} was not written: {rule}{ONLY_THERE}")
    assert everything_there_was(project) == before
    assert not (project.root.parent / "beside.md").exists()


def test_the_tools_settings_are_never_written(project: Workspace, system_home: Path) -> None:
    result = write(project, system_home / "config.toml", "[agents]\n")

    assert not result.ok
    assert "it is one of this program's own files" in result.text
    assert not (system_home / "config.toml").exists()


def test_a_place_is_judged_by_where_the_file_would_really_be(
    project: Workspace, tmp_path: Path
) -> None:
    # Two links in the project folder: to the hidden workspace, and to a
    # folder outside the project.
    (tmp_path / "elsewhere").mkdir()
    (project.root / "records").symlink_to(project.space, target_is_directory=True)
    (project.root / "away").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    before = everything_there_was(project)

    into_the_workspace = write(project, "records/blocks/x.json", "{}")
    out_of_the_project = write(project, "away/report.md")

    assert not into_the_workspace.ok
    assert "it is in a project's .semantic-space" in into_the_workspace.text
    assert not out_of_the_project.ok
    assert "it is not inside the project folder" in out_of_the_project.text
    assert everything_there_was(project) == before
    assert list((tmp_path / "elsewhere").iterdir()) == []


def test_a_link_to_a_file_that_is_not_there_yet_gets_that_file(project: Workspace) -> None:
    # A second name in the project folder for a report that is not written yet.
    link = project.root / "latest.md"
    link.symlink_to(Path("reports") / "december.md")

    result = write(project, "latest.md")

    # The file the link leads to is written, and named in the answer. The
    # link stays a link.
    assert result == ToolResult(ok=True, text="Wrote reports/december.md: 3 lines, 37 bytes.")
    assert (project.root / "reports" / "december.md").read_text(encoding="utf-8") == REPORT
    assert link.is_symlink()


@pytest.mark.parametrize(
    ("leads_to", "rule"),
    [
        ("../elsewhere/report.md", "it is not inside the project folder"),
        (".semantic-space/blocks/x.json", "it is in a project's .semantic-space"),
        (".env", "it could not be read back, since its name is .env"),
        ("keys/server.pem", "it could not be read back, since its name ends in .pem"),
        ("CLAUDE.md", "a file named CLAUDE.md gives instructions to models"),
    ],
)
def test_a_link_does_not_lead_to_a_place_that_may_not_be_written(
    project: Workspace, tmp_path: Path, leads_to: str, rule: str
) -> None:
    # The file a link leads to is the one that is written, so the rules
    # hold for that file. Nothing is there yet where these links lead.
    (tmp_path / "elsewhere").mkdir()
    link = project.root / "notes-of-mine.md"
    link.symlink_to(leads_to)
    before = everything_there_was(project)

    result = write(project, "notes-of-mine.md")

    assert not result.ok
    assert rule in result.text
    assert link.is_symlink()
    assert not (project.root / leads_to).exists()
    assert everything_there_was(project) == before
    assert list((tmp_path / "elsewhere").iterdir()) == []


@pytest.mark.parametrize(
    ("file", "rule"),
    [
        (".env", "it could not be read back, since its name is .env"),
        ("keys/server.pem", "it could not be read back, since its name ends in .pem"),
        (
            ".gitignore",
            "the name .gitignore begins with a dot, and such files and folders steer programs",
        ),
        (
            "tools/.hidden/notes.md",
            "the name .hidden begins with a dot, and such files and folders steer programs",
        ),
        ("CLAUDE.md", "a file named CLAUDE.md gives instructions to models"),
        ("assistant/agents.md", "a file named agents.md gives instructions to models"),
        ("GEMINI.md", "a file named GEMINI.md gives instructions to models"),
    ],
)
def test_some_names_are_never_written(project: Workspace, file: str, rule: str) -> None:
    result = write(project, file, "x\n")

    assert result == ToolResult(
        ok=False, text=f"{file} was not written: {rule}. Give the file another name"
    )
    assert not (project.root / file).exists()


def test_a_file_of_an_ontology_is_never_written(project: Workspace) -> None:
    # The user's own file of it is there. The project's own copy of it lies
    # in the hidden workspace, which is refused before any name is looked at.
    result = write(project, "library.ttl", LIBRARY_TTL + ":Loan a owl:Class .\n")

    assert result == ToolResult(
        ok=False,
        text=(
            "library.ttl was not written: it is a file of the ontology 'library', and an "
            "ontology is changed by a proposal. Give the file another name"
        ),
    )
    assert (project.root / "library.ttl").read_text(encoding="utf-8") == LIBRARY_TTL


# ----- what is written -------------------------------------------------------------------


def test_a_text_that_is_too_long_is_not_written(project: Workspace) -> None:
    result = write(project, "assistant/long.txt", "a" * (MOST_CHARACTERS + 1))

    assert result == ToolResult(
        ok=False,
        text=(
            "assistant/long.txt would have 200,001 characters; at most 200,000 can be written. "
            "Write a shorter file, or several"
        ),
    )
    assert not (project.root / "assistant").exists()


TURTLE = "@prefix : <http://example.org/lib#> .\n:Loan a :Thing .\n"


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("data.json", '{"classes": ["Book"]}\n'),
        ("draft.ttl", TURTLE),
        ("draft.nt", "<http://example.org/a> <http://example.org/b> <http://example.org/c> .\n"),
        ("classes.csv", "class,label\nBook,Book\nLoan,Loan\n"),
        ("classes.tsv", "class\tlabel\nBook\tBook\n"),
        # A line that begins with # is no row: an SSSOM table has such lines.
        ("pairs.sssom.tsv", "# license: none\nsubject_id\tobject_id\nBook\tVolume\n"),
        # Empty lines at the very end of a table are no rows.
        ("ending.csv", "class,label\nBook,Book\n\n\n"),
        # A text that begins with a byte order mark is JSON all the same.
        ("marked.json", "﻿{}\n"),
        # An ending that claims no form: the text is taken as it is.
        ("notes-2.md", "{ not json, not a table\n"),
        ("NOTES", "no ending at all\n"),
    ],
)
def test_a_text_that_has_the_form_its_ending_claims_is_written(
    project: Workspace, name: str, content: str
) -> None:
    result = write(project, f"assistant/{name}", content)

    assert result.ok, result.text
    assert (project.root / "assistant" / name).read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    ("name", "content", "what_is_wrong"),
    [
        ("data.json", '{"classes": ["Book",]}', "it is not JSON: "),
        (
            "draft.ttl",
            ":Loan a :Thing .\n",
            'it cannot be read as RDF in the form of .ttl: at line 1: Bad syntax (Prefix ":" '
            "not bound)",
        ),
        ("draft.rdf", "<rdf:RDF", "it cannot be read as RDF in the form of .rdf: "),
        (
            "classes.csv",
            "class,label\nBook,Book\nLoan\n",
            "row 3 has 1 cell and the first row has 2 cells: every row of a .csv table has as "
            "many cells as the first",
        ),
        (
            "classes.tsv",
            "class\tlabel\nBook\tBook\textra\n",
            "row 2 has 3 cells and the first row has 2 cells: every row of a .tsv table has as "
            "many cells as the first",
        ),
        (
            "gap.csv",
            "class,label\n\nBook,Book\n",
            "row 2 has 0 cells and the first row has 2 cells",
        ),
    ],
)
def test_a_text_that_has_not_the_form_its_ending_claims_is_not_written(
    project: Workspace, name: str, content: str, what_is_wrong: str
) -> None:
    result = write(project, f"assistant/{name}", content)

    assert not result.ok
    assert result.text.startswith(f"assistant/{name} was not written: {what_is_wrong}")
    assert result.text.endswith(". Put it right and give it again")
    assert not (project.root / "assistant" / name).exists()


def test_a_text_that_cannot_be_written_as_utf_8_is_refused(project: Workspace) -> None:
    # Half of a pair of characters, which no text in UTF-8 can hold.
    result = write(project, "assistant/report.md", "broken \ud800 text")

    assert not result.ok
    assert result.text.startswith("assistant/report.md cannot be written as UTF-8: ")
    assert not (project.root / "assistant").exists()


# ----- the tool's place ------------------------------------------------------------------


def test_the_tool_has_its_place_and_no_command() -> None:
    tool = default_registry().find("write_file")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == ("files", "write", "")
    assert list(tool.schema()["properties"]) == ["file", "content"]
    # Free in every mode: a new file loses nothing of the user's.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it, and no specialist.
    assert [name for name, agent in AGENTS.items() if "write_file" in agent.tools] == ["assistant"]
    # Another chat program is not offered it.
    assert "write_file" in NOT_OFFERED


def test_a_new_file_is_written_where_nobody_can_be_asked_too(project: Workspace) -> None:
    context = ToolContext(workspace=project, caller="assistant", mode="-p")

    result = default_registry().run(
        context, "write_file", {"file": "assistant/report.md", "content": REPORT}
    )

    assert result.ok
    assert (project.root / "assistant" / "report.md").is_file()


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def test_a_project_can_have_itself_asked_before_a_file_is_written(tmp_path: Path) -> None:
    root = tmp_path / "project"
    write_manifest(root, '[levels]\nwrite_file = "ask"\n')
    workspace = Workspace.load(root)
    user = User("no", "yes")
    context = ToolContext(workspace=workspace, caller="assistant", mode="manual", ask=user.ask)
    arguments = {"file": "assistant/report.md", "content": REPORT}

    refused = default_registry().run(context, "write_file", arguments)
    written = default_registry().run(context, "write_file", arguments)

    # The general question of a tool that a project makes "ask": the user
    # is shown the path and the whole content, line by line.
    shown = user.asked[0].shown.splitlines()
    assert shown[:3] == ["write_file", "  file: assistant/report.md", "  content: # Report"]
    assert "      The library has one class." in shown
    assert refused.text == "The user said no: write_file was not run."
    assert written.text == "Wrote assistant/report.md: 3 lines, 37 bytes."


# ----- what the tool writes into the debug log -------------------------------------------


def log_of(project: Workspace, level: str, *words: str) -> str:
    """Run ``semantic-agent tool run write_file ...`` in debug mode; return the text of its log."""

    runner.invoke(app, [level, "tool", "run", "write_file", *words, "--project", str(project.root)])
    logs = sorted(project.cache_dir.joinpath("logs").glob("*.log"))
    return logs[-1].read_text(encoding="utf-8")


def test_the_debug_log_says_what_was_written_and_what_was_refused(project: Workspace) -> None:
    root = project.root.resolve()

    new = log_of(project, "--debug", "file=assistant/report.md", "content=the secret text")
    there = log_of(project, "--debug", "file=notes.md", "content=the secret text")
    refused = log_of(project, "--debug", "file=.gitignore", "content=the secret text")

    assert f"wrote {root / 'assistant' / 'report.md'}, a new file: 15 bytes" in new
    # A refusal says which rule refused, and where the file would really be.
    assert f"not written for a model: {root / 'notes.md'} (a file is there already)" in there
    assert (
        f"not written for a model: {root / '.gitignore'} (the name .gitignore begins with a "
        "dot, and such files and folders steer programs)"
    ) in refused
    # The lines of the tool itself hold no word of what a file holds. (The
    # line of the call, which the registry writes for every tool, has the
    # beginning of its arguments; and at the terminal the first line has
    # the words that were typed.)
    its_own = [line for line in new.splitlines() if "wrote " in line]
    its_own += [line for line in (there + refused).splitlines() if "not written for a" in line]
    assert len(its_own) == 3
    assert "the secret text" not in "\n".join(its_own)


def test_the_detailed_log_says_how_the_form_was_checked(project: Workspace) -> None:
    checked = log_of(project, "--debug-all", "file=assistant/data.json", "content={}")
    not_checked = log_of(project, "--debug-all", "file=assistant/notes.md", "content=text")

    assert "the form of data.json, by its ending .json: in order" in checked
    assert "the form of notes.md is not checked: its ending claims none" in not_checked
