"""Tests for reading a file for a model: the two tools, and the files that are never read.

``read_file`` reads a file inside the project folder and asks nobody.
``read_outside_file`` reads a file anywhere else, and for a model only
after the user's yes. Some files are read by neither, whatever the user
would answer: those that may hold a key or a password, and the program's
own files (``files.py``).

Every test runs with a home folder of its own (the fixtures in
``conftest.py``): the files "in the home folder" here are made by the
tests, and no file of the developer's is opened.
"""

import os
from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from mcp import Client
from typer.testing import CliRunner

from semantic_agent import files
from semantic_agent.agents import AGENTS
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.scripted import ScriptedProvider, calls, says
from semantic_agent.chatgpt_auth import sign_in_folder
from semantic_agent.cli import app
from semantic_agent.files import (
    MOST_BYTES,
    MOST_CHARACTERS,
    MOST_LINES,
    FileError,
    holds_a_private_key,
    never_read_for_a_model,
    page_of,
    text_of,
    why_never_read,
)
from semantic_agent.mcp_server import build_server
from semantic_agent.system import system_dir
from semantic_agent.tools import Question, ToolContext, ToolResult, default_registry
from semantic_agent.tools.levels import MODES, level_of
from semantic_agent.workspace import Workspace, write_manifest

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
"""

# What stands in the notes of the test project.
NOTES = "A loan lasts three weeks.\nA reader may hold five books.\n"
# The same as a tool gives it: the lines as they are, without the line
# break after the last one.
NOTES_AS_READ = "A loan lasts three weeks.\nA reader may hold five books."

# What the two tools say of a file that is on the list of files never read.
ON_THE_LIST = (
    " is never read: it is on the list of files that may hold a key or a password. "
    "The user can attach it with /file."
)


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project in the folder ``project``, with the library ontology and a file of notes.

    The project is one folder below the test's own, so that the test can
    make files beside it: files outside the project.
    """

    root = tmp_path / "project"
    (root / "notes").mkdir(parents=True)
    (root / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    (root / "notes" / "loans.md").write_text(NOTES, encoding="utf-8")
    write_manifest(root, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(root)


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def in_a_chat(workspace: Workspace, user: User | None = None) -> ToolContext:
    """The context of a tool that the assistant of a chat calls, in manual mode."""

    return ToolContext(
        workspace=workspace,
        caller="assistant",
        mode="manual",
        ask=user.ask if user is not None else None,
    )


def read(context: ToolContext, file: str | Path) -> ToolResult:
    """Call ``read_file`` as a model does."""

    return default_registry().run(context, "read_file", {"file": str(file)})


def read_outside(context: ToolContext, file: str | Path) -> ToolResult:
    """Call ``read_outside_file`` as a model does."""

    return default_registry().run(context, "read_outside_file", {"file": str(file)})


def a_file(path: Path, text: str = "nothing of interest\n") -> Path:
    """Write a file, with the folders above it, and return its path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ----- reading a text file (what /file and the tools share) ------------------------------


def test_the_text_of_a_file_is_returned_as_it_is(tmp_path: Path) -> None:
    file = a_file(tmp_path / "table.tsv", "name\tyear\t\n")

    assert text_of(file, done="read") == "name\tyear\t\n"


def test_a_file_that_is_not_text_is_refused(tmp_path: Path) -> None:
    picture = tmp_path / "picture.bin"
    picture.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(FileError) as refused:
        text_of(picture, done="read")

    assert str(refused.value) == f"{picture} is not a text file."


def test_a_file_that_is_not_there_is_explained(tmp_path: Path) -> None:
    with pytest.raises(FileError) as refused:
        text_of(tmp_path / "nothing.txt", done="read")

    assert (
        str(refused.value) == f"cannot read {tmp_path / 'nothing.txt'}: No such file or directory"
    )


def test_a_file_of_the_largest_length_is_read_and_one_character_more_is_not(
    tmp_path: Path,
) -> None:
    fits = a_file(tmp_path / "fits.txt", "a" * MOST_CHARACTERS)
    too_long = a_file(tmp_path / "big.txt", "a" * (MOST_CHARACTERS + 1))

    assert len(text_of(fits, done="read")) == MOST_CHARACTERS
    with pytest.raises(FileError) as refused:
        text_of(too_long, done="read")
    assert str(refused.value) == "big.txt has 200001 characters; at most 200000 can be read."


def test_the_message_names_what_was_being_done_and_the_file_as_it_was_called(
    tmp_path: Path,
) -> None:
    too_long = a_file(tmp_path / "big.txt", "a" * (MOST_CHARACTERS + 1))

    with pytest.raises(FileError) as attached:
        text_of(too_long, done="attached")
    with pytest.raises(FileError) as called:
        text_of(too_long, done="read", called="papers/long.txt")

    assert str(attached.value).endswith("at most 200000 can be attached.")
    assert str(called.value).startswith("long.txt has 200001 characters;")


def test_a_character_of_several_bytes_may_lie_across_two_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The file is read piece by piece. With pieces of three bytes, the two
    # bytes of "é" are cut apart; the text must come out whole all the same.
    monkeypatch.setattr(files, "_CHUNK", 3)
    file = a_file(tmp_path / "words.txt", "abéd café\n")

    assert text_of(file, done="read") == "abéd café\n"


def test_half_a_character_at_the_end_is_not_text(tmp_path: Path) -> None:
    cut = tmp_path / "cut.txt"
    cut.write_bytes("café".encode()[:-1])  # the last byte of "é" is missing

    with pytest.raises(FileError) as refused:
        text_of(cut, done="read")

    assert str(refused.value) == f"{cut} is not a text file."


# ----- one page of a file (what the two tools read with) ---------------------------------


def numbered(count: int, *, width: int = 0) -> str:
    """The text of a file with ``count`` lines: "line 1", "line 2", ... each ``width`` wide."""

    return "".join(f"line {number}".ljust(width, ".") + "\n" for number in range(1, count + 1))


def test_a_small_file_is_one_page_and_its_lines_are_counted_as_an_editor_counts_them(
    tmp_path: Path,
) -> None:
    with_break = a_file(tmp_path / "a.txt", "one\ntwo\nthree\n")
    without = a_file(tmp_path / "b.txt", "one\ntwo\nthree")
    empty = a_file(tmp_path / "c.txt", "")

    first = page_of(with_break, offset=1, limit=None)
    second = page_of(without, offset=1, limit=None)
    third = page_of(empty, offset=1, limit=None)

    # A line break after the last line does not make one more line.
    assert (first.text, first.first, first.last, first.lines) == ("one\ntwo\nthree", 1, 3, 3)
    assert (second.text, second.lines, second.ended_by) == ("one\ntwo\nthree", 3, "")
    assert (third.text, third.last, third.lines) == ("", 0, 0)


def test_a_page_begins_at_the_line_asked_for_and_holds_at_most_the_lines_asked_for(
    tmp_path: Path,
) -> None:
    file = a_file(tmp_path / "ten.txt", numbered(10))

    page = page_of(file, offset=4, limit=3)
    to_the_end = page_of(file, offset=9, limit=5)

    assert (page.text, page.first, page.last) == ("line 4\nline 5\nline 6", 4, 6)
    assert page.ended_by == "limit"  # the file goes on
    assert page.lines == 10  # the whole file is counted all the same
    # A page that reaches the end of the file was not ended by anything.
    assert (to_the_end.text, to_the_end.last, to_the_end.ended_by) == ("line 9\nline 10", 10, "")


def test_a_page_holds_at_most_two_thousand_lines(tmp_path: Path) -> None:
    file = a_file(tmp_path / "long.txt", numbered(MOST_LINES + 500))

    page = page_of(file, offset=1, limit=None)
    asked_for_more = page_of(file, offset=1, limit=5000)
    exactly = page_of(a_file(tmp_path / "fits.txt", numbered(MOST_LINES)), offset=1, limit=None)

    assert (page.first, page.last, page.lines, page.ended_by) == (1, 2000, 2500, "lines")
    assert (asked_for_more.last, asked_for_more.ended_by) == (2000, "lines")
    # A file of exactly two thousand lines is one page, and ends with the file.
    assert (exactly.last, exactly.ended_by) == (2000, "")


def test_a_page_holds_at_most_fifty_kilobytes_and_only_whole_lines(tmp_path: Path) -> None:
    # A thousand lines of 100 bytes each, with their line breaks: 100,000 bytes.
    file = a_file(tmp_path / "wide.txt", numbered(1000, width=99))

    page = page_of(file, offset=1, limit=None)

    assert page.ended_by == "bytes"
    assert page.last == 512  # 512 lines of 99 bytes and 511 line breaks: 51,199 bytes
    assert len(page.text.encode()) <= MOST_BYTES
    assert page.text.endswith("line 512".ljust(99, "."))  # the last line is whole


def test_a_line_that_is_longer_than_a_page_is_not_given_and_not_cut(tmp_path: Path) -> None:
    long_line = "x" * (MOST_BYTES + 1000)
    file = a_file(tmp_path / "data.json", f"short\n{long_line}\nafter\n")

    from_the_start = page_of(file, offset=1, limit=None)
    at_the_line = page_of(file, offset=2, limit=None)
    after_it = page_of(file, offset=3, limit=None)

    # The page ends before the line that does not fit.
    assert (from_the_start.text, from_the_start.last) == ("short", 1)
    assert from_the_start.ended_by == "bytes"
    # Asked for by itself, the line gives no text, and its length is said.
    assert (at_the_line.text, at_the_line.line_too_long) == ("", MOST_BYTES + 1000)
    # What follows it can be read.
    assert after_it.text == "after"
    assert from_the_start.lines == at_the_line.lines == after_it.lines == 3


def test_a_character_of_several_bytes_may_lie_across_two_pieces_of_a_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files, "_CHUNK", 3)  # the file is read three bytes at a time
    file = a_file(tmp_path / "words.txt", "abéd café\nnaïve\n")

    page = page_of(file, offset=1, limit=None)

    assert (page.text, page.lines) == ("abéd café\nnaïve", 2)
    assert page.size == len("abéd café\nnaïve\n".encode())


def test_a_private_key_is_found_on_whichever_page_it_stands(tmp_path: Path) -> None:
    key = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n"
    file = a_file(tmp_path / "notes.txt", numbered(MOST_LINES + 10) + key)

    first_page = page_of(file, offset=1, limit=10)

    # The key is far beyond the ten lines asked for.
    assert first_page.last == 10
    assert first_page.holds_a_private_key
    assert not page_of(
        a_file(tmp_path / "plain.txt", numbered(5)), offset=1, limit=None
    ).holds_a_private_key


def test_a_page_of_a_file_that_is_not_text_is_refused(tmp_path: Path) -> None:
    picture = tmp_path / "picture.bin"
    picture.write_bytes(b"plain at first\n\xff\xfe\x00\x01")

    with pytest.raises(FileError) as refused:
        page_of(picture, offset=1, limit=1, called="pictures/picture.bin")

    # Also when the page asked for is text: the whole file is read through.
    assert str(refused.value) == "pictures/picture.bin is not a text file."


def test_why_a_file_is_never_read_names_the_rule(tmp_path: Path, project: Workspace) -> None:
    assert why_never_read(tmp_path / "notes.md") == ""
    assert why_never_read(tmp_path / ".env") == "its name is .env"
    assert why_never_read(tmp_path / "server.pem") == "its name ends in .pem"
    assert why_never_read(tmp_path / ".git" / "config") == "it is in a folder named .git"
    assert why_never_read(Path.home() / ".ssh" / "config") == "it is in the home folder's .ssh"
    assert why_never_read(Path("/proc/self/environ")) == "it is in /proc"
    assert why_never_read(project.manifest) == "it is in a project's .semantic-space"
    assert why_never_read(system_dir() / "config.toml") == "it is one of this program's own files"


# ----- the files that are never read: the list -------------------------------------------


@pytest.mark.parametrize(
    "place",
    [
        ".ssh/id_ed25519",
        ".ssh/config",
        ".gnupg/pubring.kbx",
        ".aws/config",
        ".azure/azureProfile.json",
        ".kube/config",
        ".docker/config.json",
        ".config/gcloud/application_default_credentials.json",
        ".config/gh/hosts.yml",
        ".config/syncthing/config.xml",
        ".password-store/mail.gpg",
        ".local/share/keyrings/login.keyring",
        ".mozilla/firefox/profile/logins.json",
        ".config/google-chrome/Default/Cookies",
        ".config/chromium/Default/Cookies",
        ".claude/settings.json",
        ".claude.json",
        ".codex/config.toml",
        ".netrc",
        ".pgpass",
        ".git-credentials",
        ".npmrc",
        ".pypirc",
        ".bash_history",
        ".zsh_history",
        ".python_history",
    ],
)
def test_the_places_of_keys_and_sign_ins_in_the_home_folder_are_on_the_list(place: str) -> None:
    assert never_read_for_a_model(Path.home() / place)


@pytest.mark.parametrize(
    "place",
    [
        "/proc/self/environ",
        "/proc/1/cmdline",
        "/sys/class/net",
        "/dev/null",
        "/run/secrets/token",
        "/etc/shadow",
        "/etc/gshadow",
        "/etc/sudoers",
        "/etc/sudoers.d/admins",
        "/etc/ssh/ssh_host_ed25519_key",
    ],
)
def test_the_places_of_the_system_are_on_the_list(place: str) -> None:
    assert never_read_for_a_model(Path(place))


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        ".env.local",
        ".env.production",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "ID_RSA",  # names are compared in small letters
        "server.pem",
        "Server.PEM",
        "site.key",
        "store.p12",
        "store.pfx",
        "store.jks",
        "debug.keystore",
        "passwords.kdbx",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        "token.json",
        "accounts.json",
        ".htpasswd",
        ".netrc",
        ".git/config",
        "library/.git/HEAD",
        "backup/.ssh/known_hosts",
        "backup/.gnupg/trustdb.gpg",
        "backup/.aws/config",
    ],
)
def test_a_file_is_on_the_list_by_its_name_wherever_it_is(tmp_path: Path, name: str) -> None:
    assert never_read_for_a_model(tmp_path / "anywhere" / name)


@pytest.mark.parametrize(
    "name",
    [
        "notes.md",
        "library.ttl",
        "environment.md",
        "id_rsa.pub",  # the public half of a key
        "keys-of-the-city.txt",
        "token-ring.md",
        "my.environment",
        "git/notes.md",  # a folder called "git", not ".git"
    ],
)
def test_an_ordinary_file_is_not_on_the_list(tmp_path: Path, name: str) -> None:
    assert not never_read_for_a_model(tmp_path / "anywhere" / name)


def test_the_programs_own_files_are_on_the_list(project: Workspace) -> None:
    # The saved sign-in, and everything else in its folder "semantic-agent".
    assert never_read_for_a_model(sign_in_folder() / "accounts.json")
    assert never_read_for_a_model(sign_in_folder().parent / "anything.txt")
    # The system workspace.
    assert never_read_for_a_model(system_dir() / "config.toml")
    assert never_read_for_a_model(system_dir() / "notes" / "for-agents.md")
    # The hidden workspace of a project: any project.
    assert never_read_for_a_model(project.manifest)
    assert never_read_for_a_model(project.runs_dir / "r-0000000000.json")
    assert never_read_for_a_model(Path("/data/coins/.semantic-space/state.json"))


def test_a_link_to_a_file_on_the_list_is_on_the_list(tmp_path: Path) -> None:
    key = a_file(Path.home() / ".ssh" / "config")
    link = tmp_path / "notes.txt"
    link.symlink_to(key)

    # The link's own name says nothing; where it leads does.
    assert never_read_for_a_model(link)


def test_a_folder_on_the_list_that_is_itself_a_link_is_still_on_the_list(tmp_path: Path) -> None:
    # The folder .ssh of the home folder is a link to a folder elsewhere.
    a_file(tmp_path / "keys" / "config")
    (Path.home() / ".ssh").symlink_to(tmp_path / "keys")

    # As it really is, the file is /.../keys/config, which is on no list.
    # As it is written, it is in ~/.ssh, and that counts too.
    assert never_read_for_a_model(Path.home() / ".ssh" / "config")


def test_two_dots_in_a_path_do_not_lead_around_the_list() -> None:
    a_file(Path.home() / ".aws" / "config")

    assert never_read_for_a_model(Path.home() / "documents" / ".." / ".aws" / "config")


@pytest.mark.parametrize(
    "first_line",
    [
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----BEGIN EC PRIVATE KEY-----",
        "-----BEGIN PRIVATE KEY-----",
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----",
    ],
)
def test_a_private_key_is_known_by_its_first_line(first_line: str) -> None:
    assert holds_a_private_key(f"{first_line}\nb3BlbnNzaC1rZXk=\n")
    # Also when something stands above it in the file.
    assert holds_a_private_key(f"my key, do not share\n\n{first_line}\nb3BlbnNzaC1rZXk=\n")


@pytest.mark.parametrize(
    "text",
    [
        "-----BEGIN PUBLIC KEY-----\nMIIB\n",
        "-----BEGIN CERTIFICATE-----\nMIIB\n",
        "A key file begins with the line -----BEGIN RSA PRIVATE KEY-----, as you know.\n",
        NOTES,
        "",
    ],
)
def test_other_text_is_not_taken_for_a_private_key(text: str) -> None:
    assert not holds_a_private_key(text)


# ----- read_file: a file inside the project ----------------------------------------------


def test_a_file_of_the_project_is_read_without_a_question(project: Workspace) -> None:
    user = User()

    result = read(in_a_chat(project, user), "notes/loans.md")

    # The text as it stands in the file, and nothing around it.
    assert result == ToolResult(ok=True, text=NOTES_AS_READ)
    assert user.asked == []


def test_spaces_and_tabs_at_the_end_of_a_line_are_kept(project: Workspace) -> None:
    # The last column of a table's last row may be empty.
    a_file(project.root / "table.tsv", "name\tyear\t\nAnn\t\t\n")

    result = read(in_a_chat(project), "table.tsv")

    assert result.text == "name\tyear\t\nAnn\t\t"


def test_a_path_as_a_tool_writes_it_for_a_model_is_read_too(project: Workspace) -> None:
    result = read(in_a_chat(project), "<workspace>/notes/loans.md")

    assert result == ToolResult(ok=True, text=NOTES_AS_READ)


def test_a_file_of_the_project_is_read_where_nobody_can_be_asked(project: Workspace) -> None:
    in_p_mode = ToolContext(workspace=project, caller="assistant", mode="-p")
    in_a_run = replace(in_p_mode, caller="explorer", treated_like_p=True)

    assert read(in_p_mode, "notes/loans.md").ok
    assert read(in_a_run, "notes/loans.md").ok


def test_what_cannot_be_read_is_told_in_the_words_the_file_was_asked_for(
    project: Workspace,
) -> None:
    (project.root / "notes.pdf").write_bytes(b"%PDF-1.7\n\xff\xfe\x00")
    context = in_a_chat(project)

    assert read(context, "notes.pdf") == ToolResult(ok=False, text="notes.pdf is not a text file.")
    assert read(context, "notes/missing.md") == ToolResult(
        ok=False, text="there is no file notes/missing.md"
    )
    assert read(context, "notes") == ToolResult(
        ok=False, text="notes is a folder; name a file to read"
    )


def test_read_file_does_not_read_a_file_outside_the_project(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")

    in_chat = read(in_a_chat(project), outside)
    by_two_dots = read(in_a_chat(project), "../elsewhere/plan.md")
    in_p_mode = read(ToolContext(workspace=project, mode="-p"), outside)

    # In a chat the assistant is told which tool asks the user.
    assert in_chat == ToolResult(
        ok=False,
        text=f"{outside} is outside the project; ask the user with read_outside_file",
    )
    assert by_two_dots.text == (
        "../elsewhere/plan.md is outside the project; ask the user with read_outside_file"
    )
    # Where nobody can be asked, that tool is not run, and is not named.
    assert in_p_mode == ToolResult(
        ok=False,
        text=(
            f"{outside} is outside the project. A file outside it is read only after "
            "the user's yes, and nobody can be asked here."
        ),
    )
    assert "the plan" not in in_chat.text + by_two_dots.text + in_p_mode.text


def test_a_link_in_the_project_to_a_file_elsewhere_is_a_file_outside_the_project(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")
    (project.root / "plan.md").symlink_to(outside)

    result = read(in_a_chat(project), "plan.md")

    # Where the file really is decides, not where the link stands.
    assert result == ToolResult(
        ok=False, text="plan.md is outside the project; ask the user with read_outside_file"
    )


# ----- read_outside_file: a file anywhere else -------------------------------------------


def test_a_file_outside_the_project_is_read_after_the_users_yes(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")
    user = User("yes")

    result = read_outside(in_a_chat(project, user), outside)

    assert result == ToolResult(ok=True, text="the plan")
    # The user was asked once, with the full path and how many lines the file has.
    (question,) = user.asked
    assert question.shown == ""
    assert question.line == (
        f"The assistant asks to read the file {outside} (1 line). Its content goes to the model."
    )


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: the file 'plan.md' was not read."),
        ("", "The user did not decide: the file 'plan.md' was not read."),
        (
            "which plan?",
            'The user did not say yes, and wrote: "which plan?". '
            "The file 'plan.md' was not read.",
        ),
    ],
)
def test_without_a_yes_nothing_of_the_file_reaches_the_model(
    project: Workspace, tmp_path: Path, answer: str, told: str
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")

    result = read_outside(in_a_chat(project, User(answer)), outside)

    assert result == ToolResult(ok=False, text=told)


def test_where_nobody_can_be_asked_no_file_outside_the_project_is_read(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")

    in_p_mode = read_outside(ToolContext(workspace=project, mode="-p"), outside)
    in_a_run = read_outside(ToolContext(workspace=project, mode="-p", treated_like_p=True), outside)
    with_nobody = read_outside(in_a_chat(project), outside)

    assert in_p_mode.text == "read_outside_file is not run in -p mode: nobody is there to ask."
    assert in_a_run.text == (
        "read_outside_file is not run here: user is not in the loop to authorize."
    )
    assert with_nobody.text == (
        "read_outside_file needs the user's yes, and the user cannot be asked here."
    )


def test_the_question_names_the_file_a_link_leads_to(project: Workspace, tmp_path: Path) -> None:
    real = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")
    link = tmp_path / "shortcut.md"
    link.symlink_to(real)
    user = User("no")

    read_outside(in_a_chat(project, user), link)

    assert user.asked[0].line.startswith(f"The assistant asks to read the file {real} (")


def test_a_file_of_the_project_is_not_asked_about(project: Workspace) -> None:
    user = User("yes")

    result = read_outside(in_a_chat(project, user), "notes/loans.md")

    assert result == ToolResult(
        ok=False,
        text="notes/loans.md is inside the project: read it with read_file, which asks nobody",
    )
    assert user.asked == []


def test_what_cannot_be_read_is_found_before_the_user_is_asked(
    project: Workspace, tmp_path: Path
) -> None:
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "picture.bin").write_bytes(b"\xff\xfe\x00\x01")
    user = User()
    context = in_a_chat(project, user)

    not_text = read_outside(context, tmp_path / "elsewhere" / "picture.bin")
    missing = read_outside(context, tmp_path / "elsewhere" / "missing.md")
    folder = read_outside(context, tmp_path / "elsewhere")

    assert not_text.text == f"{tmp_path / 'elsewhere' / 'picture.bin'} is not a text file."
    assert missing.text == f"there is no file {tmp_path / 'elsewhere' / 'missing.md'}"
    assert folder.text == f"{tmp_path / 'elsewhere'} is a folder; name a file to read"
    assert user.asked == []


# ----- the files that are never read: neither tool reads one -----------------------------


def test_a_file_on_the_list_is_not_read_in_the_project_either(project: Workspace) -> None:
    a_file(project.root / ".env", "ANTHROPIC_API_KEY=sk-secret\n")
    a_file(project.root / ".git" / "config", "[remote]\nurl = https://ann:secret@example.org\n")
    context = in_a_chat(project)

    for written in (".env", ".git/config", ".semantic-space/config.toml"):
        result = read(context, written)
        assert result == ToolResult(ok=False, text=written + ON_THE_LIST)
        assert "secret" not in result.text


def test_a_file_on_the_list_is_refused_before_the_user_is_asked_and_whatever_they_would_say(
    project: Workspace,
) -> None:
    key = a_file(Path.home() / ".ssh" / "id_ed25519", "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n")
    user = User("yes")  # the user would say yes

    result = read_outside(in_a_chat(project, user), key)
    with_a_tilde = read_outside(in_a_chat(project, user), "~/.ssh/id_ed25519")

    # (What a model reads has the home folder written as "~".)
    assert result == ToolResult(ok=False, text="~/.ssh/id_ed25519" + ON_THE_LIST)
    assert with_a_tilde == ToolResult(ok=False, text="~/.ssh/id_ed25519" + ON_THE_LIST)
    assert user.asked == []
    assert user.answers == ["yes"]  # the yes was never taken


def test_a_file_on_the_list_is_refused_whether_or_not_it_is_there(project: Workspace) -> None:
    # Nothing is said about whether such a file exists.
    result = read_outside(in_a_chat(project, User("yes")), "~/.aws/credentials")

    assert result.text == "~/.aws/credentials" + ON_THE_LIST


def test_a_link_in_the_project_does_not_open_a_file_on_the_list(project: Workspace) -> None:
    a_file(Path.home() / ".ssh" / "config", "Host example\n  IdentityFile ~/.ssh/id_ed25519\n")
    (project.root / "notes.txt").symlink_to(Path.home() / ".ssh" / "config")
    user = User("yes")

    freely = read(in_a_chat(project, user), "notes.txt")
    with_a_yes = read_outside(in_a_chat(project, user), project.root / "notes.txt")

    assert freely == ToolResult(ok=False, text="notes.txt" + ON_THE_LIST)
    # (What a model reads has the project folder written as "<workspace>".)
    assert with_a_yes.text == "<workspace>/notes.txt" + ON_THE_LIST
    assert user.asked == []


def test_a_private_key_under_another_name_is_not_read(project: Workspace, tmp_path: Path) -> None:
    key = (
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        "b3BlbnNzaC1rZXktdjEA\n"
        "-----END OPENSSH PRIVATE KEY-----\n"
    )
    a_file(project.root / "notes" / "backup.txt", key)
    outside = a_file(tmp_path / "elsewhere" / "backup.txt", key)
    user = User("yes")

    in_the_project = read(in_a_chat(project, user), "notes/backup.txt")
    elsewhere = read_outside(in_a_chat(project, user), outside)

    assert in_the_project == ToolResult(ok=False, text="notes/backup.txt" + ON_THE_LIST)
    assert elsewhere == ToolResult(ok=False, text=str(outside) + ON_THE_LIST)
    assert "b3BlbnNzaC1rZXktdjEA" not in in_the_project.text + elsewhere.text
    assert user.asked == []


def test_what_is_not_an_ordinary_file_is_not_read_and_nothing_waits_for_it(
    project: Workspace,
) -> None:
    # A pipe: reading it would wait for somebody to write into it.
    os.mkfifo(project.root / "pipe")

    result = read(in_a_chat(project), "pipe")

    assert result == ToolResult(ok=False, text="pipe" + ON_THE_LIST)


def test_a_tool_run_by_hand_is_held_back_by_the_list_too(project: Workspace) -> None:
    # `tool run` runs a tool in no mode, as a model would get it. The list
    # is not a level: it holds in the tool itself.
    a_file(project.root / ".env", "KEY=secret\n")

    result = default_registry().run(ToolContext(workspace=project), "read_file", {"file": ".env"})

    assert result == ToolResult(ok=False, text=".env" + ON_THE_LIST)


# ----- reading a file a page at a time ---------------------------------------------------


def test_a_long_file_is_given_a_page_at_a_time_and_each_notice_says_how_to_go_on(
    project: Workspace,
) -> None:
    text = numbered(4500)
    a_file(project.root / "long.txt", text)
    context = in_a_chat(project)

    first = read(context, "long.txt")
    second = default_registry().run(context, "read_file", {"file": "long.txt", "offset": 2001})
    third = default_registry().run(context, "read_file", {"file": "long.txt", "offset": 4001})

    # The words of the notice are the pi agent's.
    assert first.text.endswith("\n\n[Showing lines 1-2000 of 4500. Use offset=2001 to continue.]")
    assert second.text.endswith(
        "\n\n[Showing lines 2001-4000 of 4500. Use offset=4001 to continue.]"
    )
    # The last page ends with the file, and has no notice.
    assert third.text.endswith("line 4500")
    # Read on to the end, the pages are the file, line for line.
    pages = [answer.text.split("\n\n[")[0] for answer in (first, second, third)]
    assert "\n".join(pages) + "\n" == text


def test_a_page_that_is_full_by_its_size_says_so(project: Workspace) -> None:
    a_file(project.root / "wide.txt", numbered(1000, width=99))

    result = read(in_a_chat(project), "wide.txt")

    assert result.text.endswith(
        "\n\n[Showing lines 1-512 of 1000 (50KB limit). Use offset=513 to continue.]"
    )


def test_fewer_lines_can_be_asked_for_and_the_notice_says_how_many_are_left(
    project: Workspace,
) -> None:
    a_file(project.root / "ten.txt", numbered(10))

    result = default_registry().run(
        in_a_chat(project), "read_file", {"file": "ten.txt", "offset": 4, "limit": 3}
    )

    assert result == ToolResult(
        ok=True,
        text="line 4\nline 5\nline 6\n\n[4 more lines in file. Use offset=7 to continue.]",
    )


def test_a_line_beyond_the_end_of_the_file_is_an_error(project: Workspace) -> None:
    a_file(project.root / "ten.txt", numbered(10))

    result = default_registry().run(
        in_a_chat(project), "read_file", {"file": "ten.txt", "offset": 11}
    )

    assert result == ToolResult(ok=False, text="Offset 11 is beyond end of file (10 lines total)")


def test_an_empty_file_is_given_as_nothing(project: Workspace) -> None:
    a_file(project.root / "empty.txt", "")

    assert read(in_a_chat(project), "empty.txt") == ToolResult(ok=True, text="")


def test_a_line_longer_than_a_page_gives_a_notice_and_no_text(project: Workspace) -> None:
    a_file(project.root / "data.json", "x" * (300 * 1024) + "\n")

    result = read(in_a_chat(project), "data.json")

    assert result == ToolResult(
        ok=True,
        text="[Line 1 is 300KB, exceeds 50KB limit. The user can attach the file with /file.]",
    )


def test_a_file_of_any_length_can_be_read_and_its_answer_is_not_cut_again(
    project: Workspace,
) -> None:
    # More than /file takes, and a page larger than the 40,000 characters
    # after which every other tool's answer is cut.
    a_file(project.root / "big.txt", numbered(5000, width=99))
    assert (project.root / "big.txt").stat().st_size > MOST_CHARACTERS

    result = read(in_a_chat(project), "big.txt")

    assert result.ok
    assert len(result.text) > 40_000
    assert "[Cut here" not in result.text
    assert result.text.endswith(
        "[Showing lines 1-512 of 5000 (50KB limit). Use offset=513 to continue.]"
    )


def test_the_two_arguments_must_be_whole_numbers_from_one_on(project: Workspace) -> None:
    for wrong in ({"offset": 0}, {"limit": 0}, {"offset": -5}, {"offset": "2"}):
        result = default_registry().run(
            in_a_chat(project), "read_file", {"file": "notes/loans.md", **wrong}
        )
        assert not result.ok, wrong
        assert result.text.startswith("the arguments of 'read_file' are not right:"), wrong


def test_a_file_with_a_private_key_further_down_is_not_read_from_its_first_line_either(
    project: Workspace,
) -> None:
    key = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n"
    a_file(project.root / "notes" / "long.txt", numbered(MOST_LINES + 10) + key)

    result = default_registry().run(
        in_a_chat(project), "read_file", {"file": "notes/long.txt", "limit": 5}
    )

    assert result == ToolResult(ok=False, text="notes/long.txt" + ON_THE_LIST)


def test_each_page_of_a_file_outside_the_project_is_asked_about(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "long.txt", numbered(4500))
    user = User("yes", "no")
    context = in_a_chat(project, user)

    first = read_outside(context, outside)
    second = default_registry().run(
        context, "read_outside_file", {"file": str(outside), "offset": 2001}
    )

    # A yes holds for one call: the second page is asked about again, and
    # its question names the line it begins at.
    assert first.text.endswith("[Showing lines 1-2000 of 4500. Use offset=2001 to continue.]")
    assert [question.line for question in user.asked] == [
        f"The assistant asks to read the file {outside} (4500 lines). "
        "Its content goes to the model.",
        f"The assistant asks to read the file {outside} from line 2001 (4500 lines). "
        "Its content goes to the model.",
    ]
    assert second == ToolResult(
        ok=False, text="The user said no: the file 'long.txt' was not read."
    )


# ----- what the two tools write into the debug log ---------------------------------------

runner = CliRunner()


def log_of(project: Workspace, level: str, *words: str) -> str:
    """Run ``semantic-agent tool run ...`` in debug mode and return the text of its log."""

    runner.invoke(app, [level, "tool", "run", *words, "--project", str(project.root)])
    logs = sorted(project.cache_dir.joinpath("logs").glob("*.log"))
    return logs[-1].read_text(encoding="utf-8")


def test_a_file_that_is_not_read_is_in_the_log_with_the_rule_that_held_it_back(
    project: Workspace,
) -> None:
    a_file(project.root / ".env", "KEY=the-secret-value\n")
    a_file(project.root / "backup.txt", "-----BEGIN OPENSSH PRIVATE KEY-----\nthe-secret-value\n")
    os.mkfifo(project.root / "pipe")

    by_name = log_of(project, "--debug", "read_file", "file=.env")
    by_content = log_of(project, "--debug", "read_file", "file=backup.txt")
    not_ordinary = log_of(project, "--debug", "read_file", "file=pipe")

    # The less detailed log says which rule, and where the file really is.
    assert f"tools      not read for a model: {project.root / '.env'} (its name is .env)" in by_name
    assert (
        f"tools      not read for a model: {project.root / 'backup.txt'} (it holds a private key)"
    ) in by_content
    assert (
        f"tools      not read for a model: {project.root / 'pipe'} (it is not an ordinary file)"
    ) in not_ordinary
    # Nothing of what a file holds is in it.
    assert "the-secret-value" not in by_name + by_content


def test_a_page_that_was_read_is_a_detail_of_the_log(project: Workspace) -> None:
    less = log_of(project, "--debug", "read_file", "file=notes/loans.md")
    detailed = log_of(project, "--debug-all", "read_file", "file=notes/loans.md")

    notes = project.root / "notes" / "loans.md"
    line = f"tools      read {notes}: lines 1 to 2 of 2, 55 of its 56 bytes ("
    assert line in detailed
    # The less detailed log has the call itself, and not this line, nor
    # anything the file holds.
    assert line not in less
    assert "tools      read_file " in less
    assert "A loan lasts three weeks." not in less


def test_a_file_outside_the_project_that_was_read_is_in_the_less_detailed_log(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")

    text = log_of(project, "--debug", "read_outside_file", f"file={outside}")

    assert f"tools      read {outside}, a file outside the project: lines 1 to 1 of 1" in text
    assert "the plan" not in text


# ----- the two tools among the others ----------------------------------------------------


def test_the_levels_of_the_two_tools_follow_from_what_each_touches() -> None:
    registry = default_registry()
    inside = registry.find("read_file")
    outside = registry.find("read_outside_file")
    assert inside is not None
    assert outside is not None

    assert inside.effect == "read"
    assert [level_of(inside, mode) for mode in MODES] == ["free", "free", "free"]
    assert outside.effect == "outside"
    # It takes a path outside the project, so it asks in auto mode too.
    assert [level_of(outside, mode) for mode in MODES] == ["ask", "ask", "never"]
    # Neither has a terminal command, and both give their answer whole.
    assert (inside.command, outside.command) == ("", "")
    assert inside.whole
    assert outside.whole


def test_the_assistant_has_both_tools_and_no_specialist_has_either() -> None:
    for name, agent in AGENTS.items():
        has = {"read_file", "read_outside_file"} & set(agent.tools)
        if name == "assistant":
            assert has == {"read_file", "read_outside_file"}
        else:
            assert has == set(), name


def test_a_chat_program_is_offered_the_tool_for_the_project_only(project: Workspace) -> None:
    async def scenario() -> tuple[list[str], str, str]:
        async with Client(build_server(project)) as client:
            listed = await client.list_tools()
            notes = await client.call_tool("read_file", {"file": "notes/loans.md"})
            secret = await client.call_tool("read_file", {"file": ".semantic-space/config.toml"})
            return (
                [tool.name for tool in listed.tools],
                "\n".join(part.text for part in notes.content),  # type: ignore[union-attr]
                "\n".join(part.text for part in secret.content),  # type: ignore[union-attr]
            )

    names, notes, secret = anyio.run(scenario)

    assert "read_file" in names
    assert "read_outside_file" not in names
    assert notes == NOTES_AS_READ
    # The list holds through MCP as well.
    assert secret == ".semantic-space/config.toml" + ON_THE_LIST


def test_a_project_can_have_itself_asked_for_its_own_files(tmp_path: Path) -> None:
    root = tmp_path / "project"
    a_file(root / "notes.md", NOTES)
    write_manifest(root, '[levels]\nread_file = "ask"\n')
    user = User("no")

    result = read(in_a_chat(Workspace.load(root), user), "notes.md")

    # The general question of a tool that a project makes "ask".
    assert user.asked[0].shown == "read_file\n  file: notes.md"
    assert result.text == "The user said no: read_file was not run."


# ----- in a chat -------------------------------------------------------------------------


class Person:
    """Stands in for the terminal: keeps what is shown, answers questions from a list."""

    def __init__(self, answers: list[str] = ()) -> None:  # type: ignore[assignment]
        self.answers = list(answers)
        self.shown: list[str] = []
        self.questions: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, question: str) -> str:
        self.questions.append(question)
        return self.answers.pop(0) if self.answers else ""


def start_chat(workspace: Workspace, model: ScriptedProvider, person: Person) -> ChatSession:
    return ChatSession(
        workspace,
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
        make_provider=lambda _config: model,  # every model is the scripted one
    )


def test_in_a_chat_the_assistant_reads_a_project_file_freely_and_another_after_a_yes(
    project: Workspace, tmp_path: Path
) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")
    model = ScriptedProvider(
        [
            calls(("read_file", {"file": "notes/loans.md"})),
            calls(("read_outside_file", {"file": str(outside)})),
            says("I have read both."),
        ]
    )
    person = Person(answers=["yes"])
    chat = start_chat(project, model, person)

    chat.handle("Read the notes on loans, and my plan.")

    # One question, for the file outside the project.
    assert person.questions == [
        f"The assistant asks to read the file {outside} (1 line). "
        "Its content goes to the model. [y]es / [n]o, or type what you want instead: "
    ]
    # Both files reached the model, each as the answer to its call.
    (notes,) = model.sent[1].answers
    (plan,) = model.sent[2].answers
    assert notes.text == NOTES_AS_READ
    assert plan.text == "the plan"


def test_in_a_chat_a_no_keeps_the_file_from_the_model(project: Workspace, tmp_path: Path) -> None:
    outside = a_file(tmp_path / "elsewhere" / "plan.md", "the plan\n")
    model = ScriptedProvider(
        [calls(("read_outside_file", {"file": str(outside)})), says("Then I leave it.")]
    )
    chat = start_chat(project, model, Person(answers=["no"]))

    chat.handle("Read my plan.")

    (answer,) = model.sent[1].answers
    assert answer.text == "The user said no: the file 'plan.md' was not read."


def test_the_person_can_still_attach_a_file_that_the_assistant_may_not_read(
    project: Workspace,
) -> None:
    # The list holds the assistant back, never the person: /file is theirs.
    a_file(project.root / ".env", "COLOUR=blue\n")
    person = Person()
    chat = start_chat(project, ScriptedProvider([says("I see it.")]), person)

    chat.handle(f"/file {project.root / '.env'}")
    chat.handle("What colour is set?")

    assert "Attached .env (12 characters). It goes with your next message." in person.shown
