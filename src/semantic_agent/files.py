"""Reading a text file of the user's, and the files that are never read for a model.

Three things are here, and they are kept apart on purpose.

**Reading a text file whole** (``text_of``). The user attaches a file in a
chat (``/file PATH``) or to a ``-p`` run (``--file``), and its text goes
with their message: text in UTF-8, of at most ``MOST_CHARACTERS``
characters.

**Reading a page of a text file** (``page_of``). The assistant reads a
file with a tool (``read_file``, ``read_outside_file``; see
``tools/file_tools.py``), and gets a page of it: whole lines, at most
``MOST_LINES`` lines or ``MOST_BYTES`` bytes, whichever comes first. A
file of any length can be read so, a page at a time. The file is read
through a piece at a time and only the page is kept, so a very large file
costs time and no memory. This is the way of the pi agent's reader.

**The files that are never read for a model** (``never_read_for_a_model``,
``holds_a_private_key``). An assistant that may read files could be led,
by what it reads or by a mistake, to ask for a file that holds a key or a
password; and a user who is asked may say yes in a hurry. So the program
itself holds such files back: the two tools refuse them before any
question is put, in every mode, whatever the user would answer. Nothing
here relies on the model not trying.

The list has five groups:

1. this program's own files: the saved ChatGPT sign-in, the system
   workspace, and the hidden workspace of any project;
2. places in the user's home folder where programs keep keys, sign-ins and
   histories (``.ssh/``, ``.aws/``, ``.bash_history``, ...);
3. places of the system (``/proc/``, ``/etc/shadow``, ...), and anything
   that is not an ordinary file;
4. files by their name, wherever they are (``.env``, ``id_rsa``, a name
   that ends in ``.pem``, anything inside a folder named ``.git``, ...);
5. files by what they hold: a private key, under whatever name.

A path is looked at twice: as it was written (made absolute, with ``..``
taken out), and as it really is, with every link followed. A link named
``notes.txt`` that points into ``~/.ssh/`` is caught by the second look; a
folder ``~/.ssh`` that is itself a link to another place is caught by the
first.

Whether a path is on the list, and why, is said by ``why_never_read``: the
reason goes into the debug log, so that a person can find out what held a
file back.

What the list cannot do: it does not know a password that stands in
ordinary notes. And a file that is on it by mistake (a public certificate
that ends in ``.pem``) is refused too; the user can attach such a file
themselves, because the list holds the assistant back and never them.
"""

from __future__ import annotations

import codecs
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from semantic_agent.errors import SemanticAgentError

# The largest file whose text is given to a model, in characters. A file
# that was read stays in the conversation and is sent again with every
# later message, so it has to stay modest.
MOST_CHARACTERS = 200_000

# The most a page of a file holds, for a tool that reads a file for a
# model: whole lines up to this many lines or this many bytes, whichever
# comes first. (The numbers are those of the pi agent's reader.)
MOST_LINES = 2000
MOST_BYTES = 50 * 1024

# How much of a file is read from the disk at a time, in bytes.
_CHUNK = 1 << 20

# How much of the beginning of every line is kept while a file is read
# through, in characters: enough to know the first line of a private key.
_BEGINNING = 64


class FileError(SemanticAgentError):
    """A file cannot be read as text for a model: it is missing, not text, or too long."""


# ---------------------------------------------------------------------------
# Reading a text file
# ---------------------------------------------------------------------------


def text_of(path: Path, *, done: str, called: str | None = None) -> str:
    """Return the text of the file ``path``, which must be UTF-8 of a modest length.

    ``done`` is the word for what is being done with the file, for the
    message about one that is too long: "attached" or "read".

    ``called`` is how the file is named in a message, if not by ``path``
    itself. A tool reads the file where it really is, and names it as the
    model wrote it.

    The file is read piece by piece, and nothing of it is kept once it is
    known to be too long: a file of many gigabytes is counted, not held.

    Raises:
        FileError: if the file cannot be opened, is not text in UTF-8, or
            has more than ``MOST_CHARACTERS`` characters. The message says
            which, and for a file that is too long how many it has.
    """

    # An "incremental decoder" turns bytes into text piece by piece. A
    # character of several bytes may be cut in two by the end of a piece;
    # the decoder keeps the first half until the next piece brings the rest.
    decoder = codecs.getincrementaldecoder("utf-8")()
    pieces: list[str] = []
    characters = 0
    try:
        with path.open("rb") as file:
            while chunk := file.read(_CHUNK):
                piece = decoder.decode(chunk)
                characters += len(piece)
                if characters <= MOST_CHARACTERS:
                    pieces.append(piece)
                else:
                    pieces.clear()  # too long: only the count goes on
            # `final=True` says that no more bytes follow: half a character
            # left over at the end is an error.
            characters += len(decoder.decode(b"", final=True))
    except OSError as error:
        msg = f"cannot read {called or path}: {error.strerror or error}"
        raise FileError(msg) from error
    except UnicodeDecodeError as error:
        msg = f"{called or path} is not a text file."
        raise FileError(msg) from error

    if characters > MOST_CHARACTERS:
        name = Path(called).name if called else path.name
        msg = f"{name} has {characters} characters; at most {MOST_CHARACTERS} can be {done}."
        raise FileError(msg)
    return "".join(pieces)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Page:
    """One page of a text file, and what is known of the whole file.

    Lines are counted from 1. A file that ends in a line break has as many
    lines as an editor shows, not one more.
    """

    text: str  # the lines of the page as they are in the file, joined by line breaks
    first: int  # the number of the first line that was asked for
    last: int  # the number of the last line given; ``first - 1`` if none was
    lines: int  # how many lines the whole file has
    # Why the page ended before the file did: "lines" (MOST_LINES were
    # given), "bytes" (the next line would not fit into MOST_BYTES), "limit"
    # (as many lines as the caller asked for were given), or "" (the page
    # ends with the file).
    ended_by: str
    # If the first line asked for is by itself longer than a page, so that
    # no text is given: how many bytes that line has. Otherwise 0.
    line_too_long: int
    holds_a_private_key: bool  # whether any line of the whole file begins a private key
    size: int  # how many bytes the whole file has


def page_of(path: Path, *, offset: int, limit: int | None, called: str | None = None) -> Page:
    """Return the page of the file ``path`` that begins at line ``offset``.

    ``limit`` is the most lines to give; None for as many as a page holds.
    ``called`` is how the file is named in a message, if not by ``path``.

    The whole file is read through, a piece at a time, whichever page is
    asked for: its lines are counted, and each line is looked at for the
    beginning of a private key. Only the lines of the page are kept, and of
    a line that cannot be part of the page only its beginning.

    A line is never cut. A page ends before a line that would not fit; if
    that is the very first line asked for, the page has no text and says
    how long the line is (``Page.line_too_long``).

    Raises:
        FileError: if the file cannot be opened or is not text in UTF-8.
    """

    most_lines = MOST_LINES if limit is None else min(limit, MOST_LINES)

    kept: list[str] = []  # the lines of the page
    kept_bytes = 0
    ended_by = ""
    line_too_long = 0
    private_key = False
    size = 0

    number = 0  # the number of the line being read; 0 before the first
    parts: list[str] = []  # the pieces of that line, as far as they are kept
    line_bytes = 0  # how many bytes of it have been read
    beginning = ""  # its first characters
    open_line = False  # whether a line has been begun and not yet ended

    def keeping() -> bool:
        """Say whether the line being read may still become part of the page."""

        return number >= offset and not ended_by and not line_too_long

    def add(piece: str) -> None:
        """Take a piece of the line being read."""

        nonlocal line_bytes, beginning
        line_bytes += len(piece.encode("utf-8"))
        if len(beginning) < _BEGINNING:
            beginning += piece[: _BEGINNING - len(beginning)]
        # A line that has grown beyond a page cannot be part of one: its
        # text is dropped, and only its length goes on being counted.
        if keeping() and line_bytes <= MOST_BYTES:
            parts.append(piece)
        else:
            parts.clear()

    def end_of_line() -> None:
        """The line being read is complete: decide whether it belongs to the page."""

        nonlocal kept_bytes, ended_by, line_too_long, private_key
        if _PRIVATE_KEY.match(beginning):
            private_key = True
        if not keeping():
            return
        if len(kept) >= most_lines:
            # The page is full, and here is one more line.
            ended_by = "lines" if most_lines == MOST_LINES else "limit"
            return
        # A line break between two lines of the page counts as one byte.
        needed = line_bytes + (1 if kept else 0)
        if kept_bytes + needed > MOST_BYTES:
            if kept:
                ended_by = "bytes"
            else:
                line_too_long = line_bytes
            return
        kept.append("".join(parts))
        kept_bytes += needed

    # An "incremental decoder" turns bytes into text piece by piece (see
    # ``text_of``).
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with path.open("rb") as file:
            while chunk := file.read(_CHUNK):
                size += len(chunk)
                pieces = decoder.decode(chunk).split("\n")
                # Every piece but the last ends a line; the last is the
                # beginning of the next line, or empty.
                for index, piece in enumerate(pieces):
                    if piece or index < len(pieces) - 1:
                        if not open_line:
                            number += 1
                            parts, line_bytes, beginning = [], 0, ""
                            open_line = True
                        add(piece)
                    if index < len(pieces) - 1:
                        end_of_line()
                        open_line = False
            decoder.decode(b"", final=True)  # half a character at the end is an error
            if open_line:
                end_of_line()  # the last line has no line break after it
    except OSError as error:
        msg = f"cannot read {called or path}: {error.strerror or error}"
        raise FileError(msg) from error
    except UnicodeDecodeError as error:
        msg = f"{called or path} is not a text file."
        raise FileError(msg) from error

    return Page(
        text="\n".join(kept),
        first=offset,
        last=offset + len(kept) - 1,
        lines=number,
        ended_by=ended_by,
        line_too_long=line_too_long,
        holds_a_private_key=private_key,
        size=size,
    )


def is_an_ordinary_file(path: Path) -> bool:
    """Say whether ``path`` is an ordinary file: not a folder, a device, a pipe or a socket.

    Reading from a pipe waits for whoever writes to it, and a device such
    as ``/dev/zero`` never ends. Only an ordinary file is read for a model.
    A link is followed: what counts is what it points to.
    """

    try:
        return stat.S_ISREG(path.stat().st_mode)
    except OSError:
        return False  # it is not there, or cannot be looked at


# ---------------------------------------------------------------------------
# The files that are never read for a model
# ---------------------------------------------------------------------------

# Group 2: places in the user's home folder, each written from the home
# folder. A folder stands for everything in it.
_IN_THE_HOME_FOLDER = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".config/gcloud",
    ".config/gh",
    ".config/syncthing",
    ".password-store",
    ".local/share/keyrings",
    ".mozilla",
    ".config/google-chrome",
    ".config/chromium",
    # The sign-ins of the two programs through which a model can be reached.
    ".claude",
    ".claude.json",
    ".codex",
    ".netrc",
    ".pgpass",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    # What was typed at a prompt, keys among it.
    ".bash_history",
    ".zsh_history",
    ".python_history",
)

# Group 3: places of the system. `/proc/self/environ` holds the keys of
# the environment, such as ANTHROPIC_API_KEY.
_OF_THE_SYSTEM = (
    "/proc",
    "/sys",
    "/dev",
    "/run",
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/sudoers",
    "/etc/sudoers.d",
    "/etc/ssh",
)

# Group 4: by name, wherever the file is. All names are compared in small
# letters, so that `ID_RSA` and `Server.PEM` are caught as well.
#
# A file anywhere inside a folder of one of these names:
_FOLDER_NAMES = frozenset({".git", ".ssh", ".gnupg", ".aws"})
# A file of exactly one of these names:
_FILE_NAMES = frozenset(
    {
        ".env",
        ".netrc",
        ".pgpass",
        ".git-credentials",
        ".npmrc",
        ".pypirc",
        ".htpasswd",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        "token.json",
        "accounts.json",
    }
)
# A file whose name begins like this (`.env.local`, `.env.production`):
_NAME_BEGINNINGS = (".env.",)
# A file whose name ends like this:
_NAME_ENDINGS = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx")

# Group 5: the first line of a private key, in the form that OpenSSH,
# OpenSSL and PGP all write: "-----BEGIN OPENSSH PRIVATE KEY-----".
# (`re.MULTILINE` lets "^" match at the beginning of every line.)
_PRIVATE_KEY = re.compile(r"^-----BEGIN [A-Z0-9 ]*PRIVATE KEY", re.MULTILINE)


def never_read_for_a_model(path: Path) -> bool:
    """Say whether the file ``path`` is on the list of files that are never read for a model.

    See ``why_never_read``, which also says why.
    """

    return bool(why_never_read(path))


def why_never_read(path: Path) -> str:
    """Say why the file ``path`` is never read for a model; empty if it may be read.

    ``path`` is looked at as it is written and as it really is (see the
    top of this file). It need not exist: a path that is on the list is
    refused whether or not a file is there, so that a refusal does not
    tell whether it is.

    The reason is a few words for the debug log, such as "it is in the
    home folder's .ssh" or "its name is .env". It names the rule, and
    nothing of what the file holds.

    What a file holds is looked at apart, while it is read (``page_of``).
    """

    # The path as written, made absolute, with "." and ".." taken out but
    # no link followed; and the path as it really is. (`os.path.abspath`
    # does the first; `Path.resolve` the second.)
    as_written = Path(os.path.abspath(path))
    as_it_is = path.resolve()
    return _why_on_the_list(as_written) or _why_on_the_list(as_it_is)


def why_the_programs_own(path: Path) -> str:
    """Say why ``path`` is a place of this program's own files; empty if it is not.

    Its own files are its settings and saved sign-in, and the hidden
    workspace of any project, which holds the records: proposals, blocks,
    alignments, judgments, the manifest. They are group 1 of the list of
    files that are never read for a model. The same places are never
    written to by a tool that writes a file where it is told: a file a
    model chose would then lie among the records that the levels protect.

    ``path`` is looked at as it is written and as it really is, with every
    link followed, as ``why_never_read`` does. It need not exist.
    """

    as_written = Path(os.path.abspath(path))
    as_it_is = path.resolve()
    return _why_its_own(as_written) or _why_its_own(as_it_is)


def _why_its_own(path: Path) -> str:
    """Say why one full path is among this program's own files (group 1); empty if it is not."""

    if any(_is_in(path, place) for place in _own_places()):
        return "it is one of this program's own files"
    # Imported here, not at the top: `workspace.py` is a large module, and
    # this one is read by it.
    from semantic_agent.workspace import SPACE_DIR_NAME

    if SPACE_DIR_NAME in path.parts:
        return f"it is in a project's {SPACE_DIR_NAME}"
    return ""


def _why_on_the_list(path: Path) -> str:
    """Say why one full path is on the list (groups 1 to 4); empty if it is not."""

    # Group 1: this program's own files.
    its_own = _why_its_own(path)
    if its_own:
        return its_own

    # Group 2: places in the home folder. The home folder may itself be
    # reached through a link, so both of its paths count.
    home = Path.home()
    for home_folder in (home, home.resolve()):
        for place in _IN_THE_HOME_FOLDER:
            if _is_in(path, home_folder / place):
                return f"it is in the home folder's {place}"

    # Group 3: places of the system.
    for place in _OF_THE_SYSTEM:
        if _is_in(path, Path(place)):
            return f"it is in {place}"

    # Group 4: by name.
    name = path.name.lower()
    for folder in path.parts[:-1]:
        if folder.lower() in _FOLDER_NAMES:
            return f"it is in a folder named {folder}"
    if name in _FILE_NAMES or name.startswith(_NAME_BEGINNINGS):
        return f"its name is {path.name}"
    for ending in _NAME_ENDINGS:
        if name.endswith(ending):
            return f"its name ends in {ending}"
    return ""


def _own_places() -> list[Path]:
    """Return the folders in which this program keeps its own settings and sign-in."""

    # Imported here, not at the top: these modules read others that read
    # this one.
    from semantic_agent.chatgpt_auth import sign_in_folder
    from semantic_agent.system import system_dir

    places = []
    # The folder `semantic-agent/` of the user's settings folder: it holds
    # the saved ChatGPT sign-in, with its tokens.
    for place in (sign_in_folder().parent, system_dir()):
        places.extend([Path(os.path.abspath(place)), place.resolve()])
    return places


def _is_in(path: Path, place: Path) -> bool:
    """Say whether ``path`` is ``place`` itself, or lies somewhere inside it."""

    return path == place or place in path.parents


def holds_a_private_key(text: str) -> bool:
    """Say whether a file's text holds a private key: group 5 of the list.

    A key is recognised by the line it begins with, such as
    ``-----BEGIN OPENSSH PRIVATE KEY-----``. So a key that was saved under
    a name of no meaning is held back as well.
    """

    return _PRIVATE_KEY.search(text) is not None
