"""Reading a text file of the user's, and the files that are never read for a model.

Two things are here, and they are kept apart on purpose.

**Reading a text file** (``text_of``). A file's text can reach a model in
three ways: the user attaches it in a chat (``/file PATH``) or to a ``-p``
run (``--file``), or the assistant reads it with a tool (``read_file``,
``read_outside_file``; see ``tools/file_tools.py``). All three read the
file with the one function here, so they cannot come to differ in what
they take: text in UTF-8, of at most ``MOST_CHARACTERS`` characters.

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
from pathlib import Path

from semantic_agent.errors import SemanticAgentError

# The largest file whose text is given to a model, in characters. A file
# that was read stays in the conversation and is sent again with every
# later message, so it has to stay modest.
MOST_CHARACTERS = 200_000

# How much of a file is read from the disk at a time, in bytes.
_CHUNK = 1 << 20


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

    ``path`` is looked at as it is written and as it really is (see the
    top of this file). It need not exist: a path that is on the list is
    refused whether or not a file is there, so that a refusal does not
    tell whether it is.

    What a file holds is looked at apart, once it is read
    (``holds_a_private_key``).
    """

    # The path as written, made absolute, with "." and ".." taken out but
    # no link followed; and the path as it really is. (`os.path.abspath`
    # does the first; `Path.resolve` the second.)
    as_written = Path(os.path.abspath(path))
    as_it_is = path.resolve()
    return any(_on_the_list(look) for look in (as_written, as_it_is))


def _on_the_list(path: Path) -> bool:
    """Say whether one full path is on the list: groups 1 to 4."""

    # Group 1: this program's own files.
    if any(_is_in(path, place) for place in _own_places()):
        return True
    # Imported here, not at the top: `workspace.py` is a large module, and
    # this one is read by it.
    from semantic_agent.workspace import SPACE_DIR_NAME

    if SPACE_DIR_NAME in path.parts:
        return True

    # Group 2: places in the home folder. The home folder may itself be
    # reached through a link, so both of its paths count.
    home = Path.home()
    for home_folder in (home, home.resolve()):
        if any(_is_in(path, home_folder / place) for place in _IN_THE_HOME_FOLDER):
            return True

    # Group 3: places of the system.
    if any(_is_in(path, Path(place)) for place in _OF_THE_SYSTEM):
        return True

    # Group 4: by name.
    name = path.name.lower()
    folders = {part.lower() for part in path.parts[:-1]}
    return (
        bool(folders & _FOLDER_NAMES)
        or name in _FILE_NAMES
        or name.startswith(_NAME_BEGINNINGS)
        or name.endswith(_NAME_ENDINGS)
    )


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
