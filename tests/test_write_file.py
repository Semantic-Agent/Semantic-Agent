"""Tests for the tool with which an assistant writes a file: ``write_file``.

The assistant writes only in one folder of the project, ``assistant/``,
which is its own. Nothing else in the project folder is ever written or
changed by it, and nothing in the hidden workspace. A file that is there
is replaced, and its earlier content is kept. A text must have the form
its file's ending claims.

Every test runs with a home folder and a system workspace of its own (the
fixtures in ``conftest.py``).
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.assistant_files import ASSISTANT_FOLDER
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

# What follows the rule in a refusal of a place outside the assistant's folder.
ONLY_THERE = (
    ". You write only in the folder assistant/ of the project, such as assistant/report.md; "
    "nothing else in the project folder is yours to write"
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


def everything_of_the_users(project: Workspace) -> dict[str, bytes]:
    """Every file of the project that is not in the assistant's folder, with what it holds.

    The files of the hidden workspace are among them, but for its logs and
    the kept content of replaced files, which the program itself writes.
    """

    found = {}
    for path in project.root.rglob("*"):
        relative = path.relative_to(project.root)
        if not path.is_file() or relative.parts[0] == ASSISTANT_FOLDER:
            continue
        if relative.parts[:2] in ((".semantic-space", "cache"), (".semantic-space", "replaced")):
            continue
        found[str(relative)] = path.read_bytes()
    return found


# ----- writing a file --------------------------------------------------------------------


def test_a_file_is_written_into_the_assistants_folder(project: Workspace) -> None:
    before = everything_of_the_users(project)

    result = write(project, "assistant/notes/report.md")

    # The folders that were missing are made, and the file holds the text as given.
    assert result == ToolResult(ok=True, text="Wrote assistant/notes/report.md: 3 lines, 37 bytes.")
    written = project.root / "assistant" / "notes" / "report.md"
    assert written.read_text(encoding="utf-8") == REPORT
    # Nothing is left of the temporary name it was written under.
    assert [path.name for path in written.parent.iterdir()] == ["report.md"]
    # And nothing of the user's is touched.
    assert everything_of_the_users(project) == before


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


def test_a_full_path_into_the_folder_is_taken_too(project: Workspace) -> None:
    result = write(project, project.root / "assistant" / "report.md")

    assert result.ok
    assert (project.root / "assistant" / "report.md").read_text(encoding="utf-8") == REPORT


def test_a_large_file_says_its_size_in_kilobytes(project: Workspace) -> None:
    result = write(project, "assistant/long.txt", "a line of text\n" * 2000)

    assert result.text == "Wrote assistant/long.txt: 2,000 lines, 29 KB."


# ----- a file that is there --------------------------------------------------------------


def test_a_file_that_is_there_is_replaced_and_its_earlier_content_is_kept(
    project: Workspace,
) -> None:
    write(project, "assistant/report.md")
    # The user corrects the file by hand ...
    corrected = REPORT + "Checked by Ann.\n"
    (project.root / "assistant" / "report.md").write_text(corrected, encoding="utf-8")

    # ... and the assistant writes it again.
    result = write(project, "assistant/report.md", "# Report\n\nTwo classes now.\n")

    (kept,) = (project.replaced_dir / "assistant").iterdir()
    assert result.ok
    assert result.text == (
        "Wrote assistant/report.md again: 3 lines, 27 bytes. The earlier content is kept as "
        f"<workspace>/.semantic-space/replaced/assistant/{kept.name}."
    )
    assert kept.name.startswith("report.md.20")
    # What the user wrote is not lost.
    assert kept.read_text(encoding="utf-8") == corrected
    assert (project.root / "assistant" / "report.md").read_text(encoding="utf-8") == (
        "# Report\n\nTwo classes now.\n"
    )


def test_each_earlier_content_is_kept_also_two_within_a_second(project: Workspace) -> None:
    for number in range(4):
        write(project, "assistant/report.md", f"version {number}\n")

    kept = sorted(path.read_text() for path in (project.replaced_dir / "assistant").iterdir())
    assert kept == ["version 0\n", "version 1\n", "version 2\n"]


def test_the_same_content_again_writes_nothing(project: Workspace) -> None:
    write(project, "assistant/report.md")

    result = write(project, "assistant/report.md")

    assert result == ToolResult(
        ok=True, text="assistant/report.md holds exactly this already: nothing was written."
    )
    assert not project.replaced_dir.exists()


# ----- where it may not write ------------------------------------------------------------


@pytest.mark.parametrize(
    ("file", "rule"),
    [
        pytest.param(
            "notes.md", "it is not inside the folder assistant/ of the project", id="a file"
        ),
        pytest.param(
            "report.md", "it is not inside the folder assistant/ of the project", id="new"
        ),
        pytest.param(
            "assistant/../notes.md",
            "it is not inside the folder assistant/ of the project",
            id="out of the folder by ..",
        ),
        pytest.param(
            "../beside.md", "it is not inside the folder assistant/ of the project", id="outside"
        ),
        pytest.param(
            "library.ttl", "it is not inside the folder assistant/ of the project", id="ontology"
        ),
        pytest.param(
            ".semantic-space/config.toml", "it is in a project's .semantic-space", id="manifest"
        ),
        pytest.param(
            ".semantic-space/proposals/p-0000000000.json",
            "it is in a project's .semantic-space",
            id="a record",
        ),
        pytest.param(
            "assistant", "it is the assistant's folder itself, not a file in it", id="the folder"
        ),
    ],
)
def test_nothing_is_written_outside_the_assistants_folder(
    project: Workspace, file: str, rule: str
) -> None:
    before = everything_of_the_users(project)

    result = write(project, file, "changed by the assistant\n")

    assert result == ToolResult(ok=False, text=f"{file} was not written: {rule}{ONLY_THERE}")
    assert everything_of_the_users(project) == before
    assert not (project.root.parent / "beside.md").exists()
    assert not (project.root / "report.md").exists()


def test_a_place_is_judged_by_where_the_file_would_really_be(
    project: Workspace, tmp_path: Path
) -> None:
    folder = project.root / "assistant"
    folder.mkdir()
    # Three links in the assistant's folder: to the project folder, to the
    # hidden workspace, and to a folder outside the project.
    (tmp_path / "elsewhere").mkdir()
    (folder / "up").symlink_to(project.root, target_is_directory=True)
    (folder / "records").symlink_to(project.space, target_is_directory=True)
    (folder / "away").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    (folder / "notes.md").symlink_to(project.root / "notes.md")
    before = everything_of_the_users(project)

    through_links = [
        write(project, "assistant/up/notes.md", "changed\n"),
        write(project, "assistant/notes.md", "changed\n"),
        write(project, "assistant/records/blocks/x.json", "{}"),
        write(project, "assistant/away/report.md"),
    ]

    assert [result.ok for result in through_links] == [False] * 4
    assert "it is not inside the folder assistant/" in through_links[0].text
    assert "it is not inside the folder assistant/" in through_links[1].text
    assert "it is in a project's .semantic-space" in through_links[2].text
    assert "it is not inside the folder assistant/" in through_links[3].text
    assert everything_of_the_users(project) == before
    assert list((tmp_path / "elsewhere").iterdir()) == []


def test_a_folder_of_that_name_that_is_a_link_is_not_the_assistants(
    project: Workspace, tmp_path: Path
) -> None:
    (tmp_path / "elsewhere").mkdir()
    (project.root / "assistant").symlink_to(tmp_path / "elsewhere", target_is_directory=True)

    result = write(project, "assistant/report.md")

    assert not result.ok
    assert "it is not inside the folder assistant/ of the project" in result.text
    assert list((tmp_path / "elsewhere").iterdir()) == []


def test_the_tools_settings_are_never_written(project: Workspace, system_home: Path) -> None:
    result = write(project, system_home / "config.toml", "[agents]\n")

    assert not result.ok
    assert "it is one of this program's own files" in result.text
    assert not (system_home / "config.toml").exists()


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        (".env", "it could not be read back, since its name is .env"),
        ("server.pem", "it could not be read back, since its name ends in .pem"),
        ("CLAUDE.md", "a file named CLAUDE.md gives instructions to other programs"),
        ("agents.md", "a file named agents.md gives instructions to other programs"),
    ],
)
def test_some_names_are_refused_in_the_assistants_folder_too(
    project: Workspace, name: str, rule: str
) -> None:
    result = write(project, f"assistant/{name}", "x\n")

    assert result == ToolResult(
        ok=False,
        text=f"assistant/{name} was not written: {rule}. Give the file another name",
    )
    assert not (project.root / "assistant" / name).exists()


def test_a_file_of_an_ontology_is_never_written_wherever_it_lies(tmp_path: Path) -> None:
    # A user may keep an ontology's file in any folder, also in this one.
    root = tmp_path / "project"
    (root / "assistant").mkdir(parents=True)
    (root / "assistant" / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(root, '[ontologies.library]\nsource = "assistant/library.ttl"\n')

    result = write(
        Workspace.load(root), "assistant/library.ttl", LIBRARY_TTL + ":Loan a owl:Class .\n"
    )

    assert result == ToolResult(
        ok=False,
        text=(
            "assistant/library.ttl was not written: it is a file of the ontology 'library', "
            "and an ontology is changed by a proposal. Give the file another name"
        ),
    )
    assert (root / "assistant" / "library.ttl").read_text(encoding="utf-8") == LIBRARY_TTL


def test_a_folder_is_no_file_to_write(project: Workspace) -> None:
    write(project, "assistant/notes/report.md")

    result = write(project, "assistant/notes")

    assert result == ToolResult(ok=False, text="assistant/notes is a folder; name a file to write")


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
        # An ending that claims no form: the text is taken as it is.
        ("notes.md", "{ not json, not a table\n"),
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
    ],
)
def test_a_text_that_has_not_the_form_its_ending_claims_is_not_written(
    project: Workspace, name: str, content: str, what_is_wrong: str
) -> None:
    result = write(project, f"assistant/{name}", content)

    assert not result.ok
    assert result.text.startswith(f"assistant/{name} was not written: {what_is_wrong}")
    assert result.text.endswith(". Put it right and write it again")
    assert not (project.root / "assistant" / name).exists()


def test_a_text_of_the_wrong_form_does_not_replace_a_file_that_is_there(
    project: Workspace,
) -> None:
    write(project, "assistant/data.json", '{"version": 1}\n')

    result = write(project, "assistant/data.json", '{"version": 2')

    assert not result.ok
    assert (project.root / "assistant" / "data.json").read_text() == '{"version": 1}\n'
    assert not project.replaced_dir.exists()


# ----- the tool's place ------------------------------------------------------------------


def test_the_tool_has_its_place_and_no_command() -> None:
    tool = default_registry().find("write_file")

    assert tool is not None
    assert (tool.group, tool.effect, tool.command) == ("files", "write", "")
    assert list(tool.schema()["properties"]) == ["file", "content"]
    # Free in every mode: it reaches nothing of the user's.
    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]
    # The assistant has it, and no specialist.
    assert [name for name, agent in AGENTS.items() if "write_file" in agent.tools] == ["assistant"]
    # Another chat program is not offered it.
    assert "write_file" in NOT_OFFERED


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
    report = project.root.resolve() / "assistant" / "report.md"

    new = log_of(project, "--debug", "file=assistant/report.md", "content=the secret text")
    again = log_of(project, "--debug", "file=assistant/report.md", "content=another text")
    refused = log_of(project, "--debug", "file=notes.md", "content=the secret text")

    (kept,) = (project.replaced_dir / "assistant").iterdir()
    assert f"wrote {report}, a new file: 15 bytes" in new
    assert (f"wrote {report} again: 12 bytes; the earlier content is kept as {kept}") in again
    # A refusal says which rule refused, and where the file would really be.
    assert (
        f"not written for a model: {project.root.resolve() / 'notes.md'} "
        "(it is not inside the folder assistant/ of the project)"
    ) in refused
    # The lines of the tool itself hold no word of what a file holds. (The
    # line of the call, which the registry writes for every tool, has the
    # beginning of its arguments; and at the terminal the first line has
    # the words that were typed.)
    its_own = [line for line in (new + refused).splitlines() if "wrote " in line]
    its_own += [line for line in refused.splitlines() if "not written for a model" in line]
    assert len(its_own) == 2
    assert "the secret text" not in "\n".join(its_own)


def test_the_detailed_log_says_how_the_form_was_checked(project: Workspace) -> None:
    checked = log_of(project, "--debug-all", "file=assistant/data.json", "content={}")
    not_checked = log_of(project, "--debug-all", "file=assistant/notes.md", "content=text")

    assert "the form of data.json, by its ending .json: in order" in checked
    assert "the form of notes.md is not checked: its ending claims none" in not_checked
