"""Tests for the tool with which an assistant changes pieces of a file: ``edit_file``.

It changes a file that is there in the project folder, by exact
replacement: each piece names the text that stands there and the text that
is to stand there. Every old text must stand in the file exactly once, no
two may overlap, all are looked for in the file as it was, and all are made
or none. The earlier content is kept.

A file that is there is the user's to change. So for a model the tool runs
only after the user's yes in a chat, where they are shown what would
change; and where nobody can be asked it is not run at all.
"""

import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import AGENTS
from semantic_agent.assistant_files import (
    MOST_PIECES,
    EditError,
    Piece,
    difference_as_lines,
    with_the_edits,
)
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

# A file of the user's own.
REPORT = """\
# Report

The library has one class.
It was read on Monday.

Checked by nobody yet.
"""


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project with an ontology, and a report of the user's in a folder of notes."""

    root = tmp_path / "project"
    (root / "notes").mkdir(parents=True)
    (root / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    (root / "notes" / "report.md").write_text(REPORT, encoding="utf-8")
    write_manifest(root, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(root)


def edit(
    project: Workspace,
    *pieces: tuple[str, str],
    file: str = "notes/report.md",
    shown: list[str] | None = None,
) -> ToolResult:
    """Run ``edit_file`` as a person does who tries the tool by hand: nobody is asked.

    Each piece is its old and its new text. ``shown`` collects the lines
    that are shown meanwhile. (A model's call, which asks the user first,
    is ``edit_in_a_chat``.)
    """

    context = ToolContext(
        workspace=project, caller="assistant", show=shown.append if shown is not None else None
    )
    edits = [{"old": old, "new": new} for old, new in pieces]
    return default_registry().run(context, "edit_file", {"file": file, "edits": edits})


def the_report(project: Workspace) -> str:
    return (project.root / "notes" / "report.md").read_text(encoding="utf-8")


def what_is_kept(project: Workspace) -> list[str]:
    """What the workspace keeps of earlier content of the report, the oldest first."""

    folder = project.replaced_dir / "notes"
    if not folder.exists():
        return []
    return [path.read_text(encoding="utf-8") for path in sorted(folder.iterdir())]


# ----- asking the user -------------------------------------------------------------------


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def edit_in_a_chat(
    project: Workspace, user: User | None, *pieces: tuple[str, str], file: str = "notes/report.md"
) -> ToolResult:
    """Call ``edit_file`` as the assistant of a chat does, in manual mode."""

    context = ToolContext(
        workspace=project,
        caller="assistant",
        mode="manual",
        ask=user.ask if user is not None else None,
    )
    edits = [{"old": old, "new": new} for old, new in pieces]
    return default_registry().run(context, "edit_file", {"file": file, "edits": edits})


def test_a_file_is_changed_only_after_the_users_yes_who_is_shown_what_changes(
    project: Workspace,
) -> None:
    user = User("yes")

    result = edit_in_a_chat(
        project, user, ("one class", "two classes"), ("Checked by nobody yet.", "Checked by Ann.")
    )

    # The user is shown the lines taken out and put in, with their numbers,
    # and the file with its full path.
    (question,) = user.asked
    assert question.shown.splitlines() == [
        "line 3:",
        "- The library has one class.",
        "+ The library has two classes.",
        "line 6:",
        "- Checked by nobody yet.",
        "+ Checked by Ann.",
    ]
    assert question.line == (
        "The assistant asks to change 2 pieces of the file "
        f"{project.root.resolve() / 'notes' / 'report.md'}."
    )
    # After the yes the file is changed, and the file as it was is kept.
    (kept,) = (project.replaced_dir / "notes").iterdir()
    assert result == ToolResult(
        ok=True,
        text=(
            "Changed 2 pieces of notes/report.md: 6 lines, 79 bytes. The earlier content is "
            f"kept as <workspace>/.semantic-space/replaced/notes/{kept.name}."
        ),
    )
    assert "The library has two classes." in the_report(project)
    assert what_is_kept(project) == [REPORT]


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: the file notes/report.md was not changed."),
        ("", "The user did not decide: the file notes/report.md was not changed."),
        (
            "only the second",
            'The user did not say yes, and wrote: "only the second". The file notes/report.md '
            "was not changed.",
        ),
    ],
)
def test_without_a_yes_nothing_is_changed_and_the_assistant_is_told(
    project: Workspace, answer: str, told: str
) -> None:
    result = edit_in_a_chat(project, User(answer), ("one class", "two classes"))

    assert result == ToolResult(ok=False, text=told)
    assert the_report(project) == REPORT
    assert what_is_kept(project) == []


def test_a_change_that_cannot_be_made_is_refused_before_the_user_is_asked(
    project: Workspace,
) -> None:
    user = User()  # any question would find no answer, and fail the test

    not_found = edit_in_a_chat(project, user, ("three classes", "x"))
    no_place = edit_in_a_chat(project, user, ("Book", "Volume"), file="library.ttl")

    assert not_found.text.startswith("the old text of piece 1 was not found in notes/report.md")
    assert no_place.text.startswith("library.ttl was not changed: it is a file of the ontology")
    assert user.asked == []


def test_where_nobody_can_be_asked_no_file_is_changed(project: Workspace) -> None:
    pieces = {"file": "notes/report.md", "edits": [{"old": "one class", "new": "two classes"}]}
    registry = default_registry()

    in_p_mode = registry.run(
        ToolContext(workspace=project, caller="assistant", mode="-p"), "edit_file", pieces
    )
    nobody_there = edit_in_a_chat(project, None, ("one class", "two classes"))

    # No command does what the tool does, so the model is told what it can do.
    assert in_p_mode == ToolResult(
        ok=False,
        text=(
            "edit_file is not run in -p mode: nobody is there to ask. Write what you would "
            "have changed into a new file with write_file, under another name, and say so in "
            "your result."
        ),
    )
    assert nobody_there.text.startswith(
        "edit_file needs the user's yes, and the user cannot be asked here."
    )
    assert the_report(project) == REPORT


def test_the_tool_has_its_place_its_level_and_no_command() -> None:
    tool = default_registry().find("edit_file")

    assert tool is not None
    # It reaches outside the workspace, into the user's own files.
    assert (tool.group, tool.effect, tool.command) == ("files", "outside", "")
    assert list(tool.schema()["properties"]) == ["file", "edits"]
    # Asked in a chat; the assistant's own judgement in auto mode; not run
    # where nobody can be asked.
    assert [level_of(tool, mode) for mode in MODES] == ["ask", "judge", "never"]
    # The assistant has it, and no specialist.
    assert [name for name, agent in AGENTS.items() if "edit_file" in agent.tools] == ["assistant"]
    # Another chat program is not offered it.
    assert "edit_file" in NOT_OFFERED
    # The model is told which of the two tools is for what.
    write = default_registry().find("write_file")
    assert write is not None
    assert "to change one, use edit_file" in write.description
    assert "To make a new file, use write_file." in tool.description


# ----- changing pieces -------------------------------------------------------------------


def test_a_person_who_tries_the_tool_by_hand_is_shown_what_changed(project: Workspace) -> None:
    shown: list[str] = []

    result = edit(
        project,
        ("one class", "two classes"),
        ("Checked by nobody yet.", "Checked by Ann.\nAnd read again on Tuesday."),
        shown=shown,
    )

    assert result.ok
    assert the_report(project) == (
        "# Report\n\nThe library has two classes.\nIt was read on Monday.\n\n"
        "Checked by Ann.\nAnd read again on Tuesday.\n"
    )
    assert shown == [
        "  line 3:",
        "  - The library has one class.",
        "  + The library has two classes.",
        "  line 6:",
        "  - Checked by nobody yet.",
        "  + Checked by Ann.",
        "  + And read again on Tuesday.",
    ]


def test_every_piece_is_looked_for_in_the_file_as_it_was(project: Workspace) -> None:
    # The second piece's old text comes to stand in the file through the
    # first: it is not found there, since the file as it was has it once.
    result = edit(project, ("Monday", "Tuesday"), ("nobody yet", "Monday's reader"))

    assert result.ok
    assert "It was read on Tuesday." in the_report(project)
    assert "Checked by Monday's reader." in the_report(project)


def test_a_piece_can_take_text_out_and_the_order_of_the_pieces_does_not_matter(
    project: Workspace,
) -> None:
    result = edit(project, ("\nChecked by nobody yet.\n", ""), ("# Report", "# A report"))

    assert result.ok
    assert the_report(project) == (
        "# A report\n\nThe library has one class.\nIt was read on Monday.\n"
    )


def test_two_pieces_that_touch_do_not_overlap(project: Workspace) -> None:
    result = edit(project, ("one ", "two "), ("class.", "classes."))

    assert result.ok
    assert "The library has two classes." in the_report(project)


# ----- a piece that cannot be made: nothing is changed -----------------------------------


@pytest.mark.parametrize(
    ("pieces", "what_is_wrong"),
    [
        pytest.param(
            [("three classes", "x")],
            "the old text of piece 1 was not found in notes/report.md: it must stand "
            "there exactly as you give it, with its spaces and line breaks. Read the file "
            "again, and give the text as it stands",
            id="not found",
        ),
        pytest.param(
            [("The library has one class. It was read", "x")],
            "the old text of piece 1 was not found in notes/report.md: ",
            id="a space where the file has a line break",
        ),
        pytest.param(
            # (" on" stands in "has one class" and in "read on Monday".)
            [("Checked", "Read"), (" on", " at")],
            "the old text of piece 2 stands 2 times in notes/report.md: it must stand "
            "there exactly once. Give more of the text around it",
            id="twice",
        ),
        pytest.param(
            [("has one class", "x"), ("Monday", "Friday"), ("one class.", "y")],
            "pieces 1 and 3 overlap in notes/report.md: give them as one piece, or "
            "choose texts that lie apart",
            id="overlap",
        ),
        pytest.param(
            [("Monday", "Friday"), ("", "x")],
            "piece 2 has no old text: give the text to replace, exactly as it stands in "
            "notes/report.md",
            id="no old text",
        ),
        pytest.param(
            [("Monday", "Monday")],
            "piece 1 would change nothing: its old text and its new text are the same",
            id="nothing would change",
        ),
        pytest.param([], "one call changes 1 to 20 pieces, and this one has 0", id="no piece"),
    ],
)
def test_if_one_piece_cannot_be_made_none_is(
    project: Workspace, pieces: list[tuple[str, str]], what_is_wrong: str
) -> None:
    shown: list[str] = []

    result = edit(project, *pieces, shown=shown)

    assert not result.ok
    assert result.text.startswith(what_is_wrong)
    # The file is as it was, nothing was kept, and nothing was shown.
    assert the_report(project) == REPORT
    assert what_is_kept(project) == []
    assert shown == []


def test_at_most_twenty_pieces_are_changed_in_a_call(project: Workspace) -> None:
    pieces = [(f"word{number} ", "x") for number in range(MOST_PIECES + 1)]

    result = edit(project, *pieces)

    assert result == ToolResult(
        ok=False, text="one call changes 1 to 20 pieces, and this one has 21"
    )


def test_a_text_that_stands_twice_where_the_two_overlap_is_not_once() -> None:
    # "aa" stands twice in "aaa", at its first and at its second letter.
    with pytest.raises(EditError, match="stands 2 times in the file"):
        with_the_edits("aaa", [Piece(old="aa", new="b")], "the file")


# ----- the file as it would be afterwards ------------------------------------------------


def test_the_file_must_still_have_the_form_its_ending_claims(project: Workspace) -> None:
    data = project.root / "notes" / "data.json"
    data.write_text('{"classes": 1}\n', encoding="utf-8")

    broken = edit(project, ("1}", "1"), file="notes/data.json")
    in_order = edit(project, ("1}", "2}"), file="notes/data.json")

    assert not broken.ok
    assert broken.text.startswith("notes/data.json was not changed: it is not JSON: ")
    assert broken.text.endswith(". Put it right and give it again")
    assert in_order.ok
    assert data.read_text(encoding="utf-8") == '{"classes": 2}\n'


def test_the_file_must_not_become_too_long(project: Workspace) -> None:
    result = edit(project, ("Monday", "a" * MOST_CHARACTERS))

    assert not result.ok
    assert result.text.startswith("notes/report.md would have 200,")
    assert "at most 200,000 can be written" in result.text
    assert the_report(project) == REPORT


def test_a_new_text_that_cannot_be_written_as_utf_8_changes_nothing(
    project: Workspace,
) -> None:
    # Half of a pair of characters, which no text in UTF-8 can hold.
    result = edit(project, ("Monday", "\ud800"))

    assert not result.ok
    assert result.text.startswith("notes/report.md cannot be written as UTF-8: ")
    # The file is as it was, and no copy of it was kept for nothing.
    assert the_report(project) == REPORT
    assert what_is_kept(project) == []


def test_line_endings_are_kept_as_they_were(project: Workspace) -> None:
    # A file as Windows writes it: every line ends in a carriage return and
    # a line feed. A model was shown it with single line feeds.
    windows = project.root / "notes" / "windows.txt"
    windows.write_bytes(b"first line\r\nsecond line\r\nthird line\r\n")

    result = edit(
        project, ("first line\nsecond line", "one line\nanother line"), file="notes/windows.txt"
    )

    assert result.ok
    assert windows.read_bytes() == b"one line\r\nanother line\r\nthird line\r\n"


# ----- which files -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("file", "rule", "advice"),
    [
        pytest.param(
            ".semantic-space/config.toml",
            "it is in a project's .semantic-space",
            "You write and change files only inside the project folder, and never in its "
            "hidden workspace",
            id="the manifest",
        ),
        pytest.param(
            "../beside.md",
            "it is not inside the project folder",
            "You write and change files only inside the project folder, and never in its "
            "hidden workspace",
            id="outside the project",
        ),
        pytest.param(
            "library.ttl",
            "it is a file of the ontology 'library', and an ontology is changed by a proposal",
            "It is not yours to change",
            id="a file of an ontology",
        ),
        pytest.param(
            ".gitignore",
            "the name .gitignore begins with a dot, and such files and folders steer programs",
            "It is not yours to change",
            id="a dot file",
        ),
        pytest.param(
            "AGENTS.md",
            "a file named AGENTS.md gives instructions to models",
            "It is not yours to change",
            id="the user's notes for the agents",
        ),
    ],
)
def test_some_files_are_never_changed_whatever_the_user_would_answer(
    project: Workspace, tmp_path: Path, file: str, rule: str, advice: str
) -> None:
    (project.root / ".gitignore").write_text("cache/\n", encoding="utf-8")
    (project.root / "AGENTS.md").write_text("Use British spelling.\n", encoding="utf-8")
    (tmp_path / "beside.md").write_text("beside the project\n", encoding="utf-8")
    target = project.root / file
    before = target.read_bytes()
    user = User()  # any question would find no answer, and fail the test

    result = edit_in_a_chat(project, user, ("a", "b"), file=file)

    assert result == ToolResult(ok=False, text=f"{file} was not changed: {rule}. {advice}")
    assert target.read_bytes() == before
    assert user.asked == []


def test_a_link_does_not_lead_out_of_the_project(project: Workspace, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("a file of the user's, elsewhere\n", encoding="utf-8")
    (project.root / "notes" / "linked.md").symlink_to(outside)

    result = edit(project, ("elsewhere", "here"), file="notes/linked.md")

    assert not result.ok
    assert "it is not inside the project folder" in result.text
    assert outside.read_text(encoding="utf-8") == "a file of the user's, elsewhere\n"


def test_a_change_through_a_link_changes_the_file_the_user_is_asked_about(
    project: Workspace,
) -> None:
    # A second name for the report, in the project folder itself.
    link = project.root / "report.md"
    link.symlink_to(Path("notes") / "report.md")
    user = User("yes")

    result = edit_in_a_chat(project, user, ("one class", "two classes"), file="report.md")

    # The user is asked about the file the link leads to, and is told that
    # it was changed ...
    (question,) = user.asked
    assert question.line == (
        "The assistant asks to change 1 piece of the file "
        f"{(project.root / 'notes' / 'report.md').resolve()}."
    )
    assert result.ok
    assert result.text.startswith("Changed 1 piece of notes/report.md: ")
    # ... and so it was. (Before, the link was replaced by a changed copy,
    # and the report itself stayed as it was.)
    assert the_report(project) == REPORT.replace("one class", "two classes")
    assert link.is_symlink()
    assert what_is_kept(project) == [REPORT]


def test_a_script_that_is_changed_may_still_be_run(project: Workspace) -> None:
    script = project.root / "notes" / "count.sh"
    script.write_text("#!/bin/sh\necho one class\n", encoding="utf-8")
    script.chmod(0o700)  # its owner may read, write and run it; nobody else anything

    result = edit(project, ("one class", "two classes"), file="notes/count.sh")

    assert result.ok
    assert script.read_text(encoding="utf-8") == "#!/bin/sh\necho two classes\n"
    assert stat.S_IMODE(script.stat().st_mode) == 0o700


def test_a_file_that_is_not_there_or_is_no_text_cannot_be_changed(project: Workspace) -> None:
    (project.root / "notes" / "picture.png").write_bytes(b"\x89PNG\xff\xfe")

    missing = edit(project, ("a", "b"), file="notes/missing.md")
    no_text = edit(project, ("a", "b"), file="notes/picture.png")
    a_folder = edit(project, ("a", "b"), file="notes")

    assert missing == ToolResult(
        ok=False,
        text="there is no file notes/missing.md to change; write a new file with write_file",
    )
    assert no_text == ToolResult(
        ok=False,
        text="notes/picture.png is not text in UTF-8, so no piece of it can be changed",
    )
    assert a_folder == ToolResult(ok=False, text="notes is a folder; name a file")
    assert not (project.root / "notes" / "missing.md").exists()


# ----- what changed, line by line --------------------------------------------------------


def test_the_difference_names_lines_taken_out_put_in_and_added() -> None:
    before = "one\ntwo\nthree\nfour\n"

    changed = difference_as_lines(before, "one\nTWO\nTHREE\nfour\n")
    added = difference_as_lines(before, "zero\none\ntwo\nthree\nfour\nfive\n")
    taken_out = difference_as_lines(before, "one\nfour\n")

    assert changed == ["lines 2 to 3:", "- two", "- three", "+ TWO", "+ THREE"]
    assert added == ["at the beginning:", "+ zero", "after line 4:", "+ five"]
    assert taken_out == ["lines 2 to 3:", "- two", "- three"]


# ----- what the tool writes into the debug log -------------------------------------------


def log_of(project: Workspace, *words: str) -> str:
    """Run ``semantic-agent --debug tool run edit_file ...``; return the text of its log."""

    runner.invoke(
        app, ["--debug", "tool", "run", "edit_file", *words, "--project", str(project.root)]
    )
    logs = sorted(project.cache_dir.joinpath("logs").glob("*.log"))
    return logs[-1].read_text(encoding="utf-8")


def test_the_debug_log_says_what_was_changed_and_what_was_refused(project: Workspace) -> None:
    root = project.root.resolve()

    changed = log_of(
        project,
        "--args",
        '{"file": "notes/report.md", "edits": [{"old": "Monday", "new": "Friday"}]}',
    )
    refused = log_of(
        project,
        "--args",
        '{"file": ".semantic-space/config.toml", "edits": [{"old": "a", "new": "b"}]}',
    )
    not_found = log_of(
        project,
        "--args",
        '{"file": "notes/report.md", "edits": [{"old": "Sunday", "new": "Friday"}]}',
    )

    (kept,) = (project.replaced_dir / "notes").iterdir()
    assert (
        f"changed 1 piece of {root / 'notes' / 'report.md'}: 84 bytes; the earlier content is "
        f"kept as {kept}"
    ) in changed
    # A refusal says which rule refused, and where the file would really be.
    assert (
        f"not changed for a model: {root / '.semantic-space' / 'config.toml'} "
        "(it is in a project's .semantic-space)"
    ) in refused
    assert "could not: the old text of piece 1 was not found in notes/report.md" in not_found
