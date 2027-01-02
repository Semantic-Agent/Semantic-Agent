"""Debug mode: a command writes down what it does, step by step.

The mode is switched on for one command with an option before the command,
or for every command of a terminal with a variable. It has two levels::

    semantic-agent --debug ...        SEMANTIC_AGENT_DEBUG=1    the less detailed level
    semantic-agent --debug-all ...    SEMANTIC_AGENT_DEBUG=2    the detailed level

Switched on:

* every step is written as one line into a **log file**, one file per command;
* the same lines are shown **on the screen**, dimmed, on the error stream.
  In a chat they go to the file only, because they would tear its display;
* an error meant for the user still shows its one line, and below it **where
  in the code it came from**.

Switched off, nothing in this file does anything: no file is made, and a
command prints exactly what it printed before the mode existed.

A chat can also switch the mode on and off while it runs, with /debug on,
/debug all and /debug off (``agents/chat.py``).

The two levels
--------------
The **less detailed** level is a short account of what the command did. It
holds the steps that change or decide something (a proposal accepted, a file
of changes written, a graph added to the memory), whatever is out of the
ordinary (a wait for the lock, an ontology that is not as recorded, a server
that refuses), every step that took half a second or more, and errors.

The **detailed** level holds all of that and everything else: each file
read, each request to the endpoint, each query in full with its answer, the
lock taken and given back, the whole list of settings.

In the code, a line of the less detailed level is written with
``log.debug(...)``. A line that belongs to the detailed level only is
written with ``log.log(DETAIL, ...)``. A step that only reads is a detail
unless it was slow: ``log.log(level_for(seconds), ...)``.

A line looks like this: the time, the part of the tool that speaks, and a
plain sentence::

    04:41:58.120  command    semantic-agent 0.1.0 · Python 3.14.4 · check
    04:41:58.133  command    project: /home/ann/coins
    04:41:59.033  command    ended with exit status 0 after 0.91 s

Where the log file goes::

    a command in a project    .semantic-space/cache/logs/2026-11-19_04-41-58_check.log
    any other command         ~/.semantic-agent/logs/2026-11-19_04-41-58_chatgpt-login.log

The project's ``cache/`` folder belongs to one machine and can be deleted at
any time; so can a log. Only the newest 50 files of a folder are kept.

How the parts fit together
--------------------------
The lines are written with Python's own ``logging`` library. A file of the
tool that has something to say asks for a logger and uses it::

    log = logging.getLogger(__name__)
    log.debug("project: %s", workspace.root)

While the mode is off, such a line costs almost nothing and goes nowhere.
This file imports nothing else of the tool at its top, so that every other
file can import it.

``start`` switches the mode on: it gives the logger of the whole package two
receivers, one for the log file (``_LogFile``) and one for the screen
(``_Screen``). ``end`` writes the last line and takes them away again.

One difficulty: when a command starts, the program does not know yet which
project it works on, and so not where the log file belongs. ``_LogFile``
therefore keeps the lines until the place is known:

1. ``start``     the command begins; the first line is written (and kept).
2. ``log_into``  the command has found its project; the file is made in the
                 project's cache folder and receives the lines kept so far.
3. ``end``       the command is over. If no project was found, the file is
                 made now, in the system workspace.

``where_an_error_came_from`` is called by ``fail`` (``cli_common.py``), the
one function that prints an "Error: ..." line.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import typer

from semantic_agent import __version__
from semantic_agent.terminal import read_by_a_person, with_control_characters_as_codes

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

# The variable that switches the mode on for every command of a terminal:
# SEMANTIC_AGENT_DEBUG=1 for the less detailed level, =2 for the detailed one.
DEBUG_VARIABLE = "SEMANTIC_AGENT_DEBUG"

# The level of a line that belongs to the detailed level only. Python's
# logging gives every line a number: `log.debug` writes at 10 (DEBUG), and a
# logger shows the lines at or above the number it is set to. 5 is below 10,
# so such a line is shown only when the logger is set to 5.
DETAIL = 5

# A step that only reads something is a detail, unless it took this long (in
# seconds). Then it is part of the less detailed account as well: where the
# time of a command goes is always worth knowing.
SLOW_SECONDS = 0.5


def level_for(seconds: float) -> int:
    """Return the level for a step that only reads, and took ``seconds``.

    Used as ``log.log(level_for(seconds), "read %s ...", ...)``: the line is
    a detail if the step was quick, and belongs to the less detailed account
    if it was slow.
    """

    if seconds >= SLOW_SECONDS:
        return logging.DEBUG
    return DETAIL


def level_from_the_variable(value: str | None) -> int | None:
    """Read what SEMANTIC_AGENT_DEBUG says.

    ``value`` is the variable's value, or ``None`` if it is not set.

    Returns:
        0 for "off" (not set, empty, or 0), 1 for the less detailed level,
        2 for the detailed one; ``None`` if the value is none of these.
    """

    if value is None or value.strip() in ("", "0"):
        return 0
    if value.strip() == "1":
        return 1
    if value.strip() == "2":
        return 2
    return None


# Name of the folder that holds the log files, in a project's cache folder
# and in the system workspace.
LOGS_DIR_NAME = "logs"

# How many log files a folder keeps. When a new one is made, the oldest go.
KEPT_LOGS = 50

# The logger of this file, and the logger of the whole package. A logger's
# name is the name of its file ("semantic_agent.debug"); what is written to
# any logger of the package also reaches the package's logger.
log = logging.getLogger(__name__)
_PACKAGE_LOGGER = logging.getLogger("semantic_agent")

# How wide the first two columns of a line are: "04:41:58.120  command    ".
# The following lines of a text of several lines are indented by this much.
_PART_WIDTH = 9
_INDENT = " " * (len("04:41:58.120") + 2 + _PART_WIDTH + 2)


# ---------------------------------------------------------------------------
# How a line is written
# ---------------------------------------------------------------------------


class _Line(logging.Formatter):
    """Writes one step as a line: the time, the part of the tool, the sentence."""

    def format(self, record: logging.LogRecord) -> str:
        # `record.created` is the moment the step was written down, in
        # seconds; we show it as the time of day with milliseconds.
        moment = datetime.fromtimestamp(record.created)
        time = moment.strftime("%H:%M:%S") + f".{moment.microsecond // 1000:03d}"
        part = _part_of(record.name).ljust(_PART_WIDTH)

        # A text of several lines (a traceback) keeps its lines, indented so
        # that they stand below the sentence of the first one.
        first, *others = record.getMessage().splitlines() or [""]
        lines = [f"{time}  {part}  {first}"]
        lines.extend(_INDENT + other for other in others)
        return "\n".join(lines)


# The part of the tool that a file of the code speaks as, where that is not
# the file's own name. Both settings files are "settings"; the file that
# finds and loads a project speaks as "project"; the folder of the endpoint's
# code is called ``endpoints``, and speaks about the one endpoint in use.
# (The folder ``agents`` speaks as two parts; see ``_part_of``.)
_PART_OF_FILE = {
    "debug": "command",
    "terminal": "command",  # what the commands print with
    "system": "settings",
    "workspace": "project",
    "endpoints": "endpoint",
    "mcp_server": "mcp",
}


def _part_of(logger_name: str) -> str:
    """Return the part of the tool a logger belongs to, for the second column.

    The part follows the code's files and folders: the logger
    "semantic_agent.lock" belongs to "lock", and
    "semantic_agent.blocks.store" to "blocks". The files of the
    command line (``cli.py``, ``cli_block.py``, ...) all speak as "command";
    a few files have a part of another name (``_PART_OF_FILE``).
    """

    names = logger_name.split(".")
    # names[0] is "semantic_agent"; the name after it is the file or folder.
    name = names[1] if len(names) > 1 else names[0]
    if name.startswith("cli"):
        return "command"
    if name.startswith("chatgpt"):
        return "chatgpt"  # the two files of the ChatGPT sign-in
    if name == "agents":
        # The folder holds two things: the connections to the models (the
        # files whose names end in "provider" or "providers", and
        # "openai_responses", the second half of the OpenAI provider),
        # which speak as "model", and the loop and the chat, which speak
        # as "agent".
        file = names[2] if len(names) > 2 else ""
        if file.endswith(("provider", "providers")) or file == "openai_responses":
            return "model"
        return "agent"
    return _PART_OF_FILE.get(name, name)


# ---------------------------------------------------------------------------
# The two receivers of the lines
# ---------------------------------------------------------------------------


class _LogFile(logging.Handler):
    """Receives every line and writes it into the log file of this command.

    Until ``open_in`` has named the folder, the lines are kept in a list.
    """

    def __init__(self, command: str, started_at: datetime) -> None:
        super().__init__()
        self.setFormatter(_Line())
        self.command = command  # for the file's name, e.g. "block-verify"
        self.started_at = started_at
        self.path: Path | None = None  # the log file, once it exists
        self.waiting: list[str] = []  # the lines written before it exists
        # True if the file could not be made, or a line could not be written
        # into it: from then on the lines are dropped.
        self.given_up = False

    def emit(self, record: logging.LogRecord) -> None:
        """Called by ``logging`` for every step that is written down."""

        line = self.format(record)
        if self.path is None:
            if not self.given_up:
                self.waiting.append(line)
            return
        if self.given_up:
            return
        # The file is opened and closed for each line. A command writes few
        # lines, and so the file is complete at every moment: it can be
        # followed from a second terminal with `tail -f`.
        try:
            with open(self.path, "a", encoding="utf-8", opener=_owner_only) as file:
                file.write(line + "\n")
        except OSError:
            # The folder may have been deleted meanwhile (a cache folder can
            # be, at any time). The command itself must not fail because of
            # its log: the log is switched off, and the person told once.
            self.given_up = True
            _on_the_screen(
                f"The debug log {self.path} could not be written to: check that its folder "
                "still exists and that you may write there. The command goes on without it."
            )

    def open_in(self, folder: Path) -> Path | None:
        """Make the log file in ``folder`` and write the lines kept so far into it.

        Returns:
            The path of the file, or ``None`` if it could not be made (the
            folder cannot be written to). The lines are then dropped: the
            command itself must not fail because of its log.
        """

        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = _new_log_path(folder, self.started_at, self.command)
            with open(path, "w", encoding="utf-8", opener=_owner_only) as file:
                file.write("".join(line + "\n" for line in self.waiting))
            _delete_the_oldest(folder)
        except OSError:
            self.given_up = True
            self.waiting = []
            return None

        self.path = path
        self.waiting = []
        return path


class _Screen(logging.Handler):
    """Receives every line and shows it on the screen, dimmed."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(_Line())

    def emit(self, record: logging.LogRecord) -> None:
        _on_the_screen(self.format(record))


def _on_the_screen(text: str) -> None:
    """Show a line of the debug mode on the screen, dimmed.

    It goes to the error output, so that what a command prints as its
    result stays clean and can still be sent into a file.

    A line may quote what a model wrote or what a file holds: the detailed
    level has the answer of every tool in full. At a terminal, a control
    character in it is written out as a code, as in every line a command
    prints (see ``terminal.py``). The log is not told of that: a line
    about a line would call for the next one.
    """

    if read_by_a_person(sys.stderr):
        text, _how_many = with_control_characters_as_codes(text)
    # err=True: to the error output. `secho` leaves the dimming out when
    # that output is not a terminal.
    typer.secho(text, err=True, dim=True)


def _owner_only(path: str, flags: int) -> int:
    """Open a file for ``open(..., opener=_owner_only)``.

    A file made here is readable and writable by its owner only (mode
    0600): a log tells much about a person's work.
    """

    return os.open(path, flags, 0o600)


def _new_log_path(folder: Path, started_at: datetime, command: str) -> Path:
    """Return the path for a new log file: the moment the command began, then its name.

    Example: ``2026-11-19_04-41-58_check.log``. Two commands of the same
    name begun in the same second would get the same name; the second one
    is then called ``..._check_2.log``.
    """

    name = f"{started_at.strftime('%Y-%m-%d_%H-%M-%S')}_{command}"
    path = folder / f"{name}.log"
    number = 2
    while path.exists():
        path = folder / f"{name}_{number}.log"
        number += 1
    return path


def _delete_the_oldest(folder: Path) -> None:
    """Delete the oldest log files of ``folder``, so that ``KEPT_LOGS`` remain.

    A file's name starts with the moment its command began, so sorting the
    names puts the oldest first.
    """

    logs = sorted(folder.glob("*.log"))
    # With 50 files or fewer, `logs[:-50]` is an empty list.
    for old in logs[:-KEPT_LOGS]:
        old.unlink(missing_ok=True)  # another command may have deleted it just now


# ---------------------------------------------------------------------------
# Switching the mode on and off
# ---------------------------------------------------------------------------


@dataclass
class _Session:
    """The debug mode of the command that is running."""

    started: float  # when the command began, on the clock that measures durations
    file: _LogFile
    screen: _Screen | None  # None when the lines go to the file only


# The session of the running command, or None while the mode is off.
_session: _Session | None = None


def is_on() -> bool:
    """True while the debug mode is switched on."""

    return _session is not None


def start(words: Sequence[str], command: str, *, on_screen: bool, detailed: bool = False) -> None:
    """Switch the debug mode on for the command that begins now.

    ``words`` is what was typed after ``semantic-agent``, for the first line
    of the log. ``command`` names the command for the log file's name, such
    as "check" or "block-verify". With ``on_screen=False`` the lines go to
    the file only. With ``detailed=True`` the lines of the detailed level
    are written as well.
    """

    # `global` lets this function replace the variable defined above.
    global _session
    if _session is not None:
        end()  # a command before this one did not finish its session

    file = _LogFile(command, datetime.now())
    screen = _Screen() if on_screen else None
    _session = _Session(started=monotonic(), file=file, screen=screen)

    # From now on every `log.debug(...)` of the package reaches the two
    # receivers, and at the detailed level every `log.log(DETAIL, ...)` too.
    # `propagate = False`: and nobody else, in case the program that uses
    # this package has set up logging of its own.
    _PACKAGE_LOGGER.setLevel(DETAIL if detailed else logging.DEBUG)
    _PACKAGE_LOGGER.propagate = False
    _PACKAGE_LOGGER.addHandler(file)
    if screen is not None:
        _PACKAGE_LOGGER.addHandler(screen)

    # The first line also says when the log is the detailed one.
    log.debug(
        "semantic-agent %s · Python %s · %s%s",
        __version__,
        platform.python_version(),
        "every detail · " if detailed else "",
        " ".join(words),
    )


def in_one_line(text: str, limit: int = 300) -> str:
    """Write a text on one line for the log, cut short if it is long.

    A query, for instance, is often written over several lines. In the log
    it is one step, so its line breaks and indentation become single spaces.
    """

    line = " ".join(text.split())
    if len(line) > limit:
        return f"{line[:limit]} ... ({len(line)} characters in all)"
    return line


def as_json(value: object, *, packed: bool = False) -> str:
    """Write a request to a model, or its reply, as JSON text for the debug log.

    What a library hands us is not always plain data: a reply of Claude is
    an object of Anthropic's library. Such an object can write itself as a
    dictionary (``model_dump``), and is written that way; anything else
    that JSON does not know is written as its text.

    Normally every value stands on a line of its own, which is easy to
    read. With ``packed=True`` the text has no spaces or line breaks, the
    way it travels over the wire: its length is about the size of the
    request that is sent.
    """

    def plain(thing: object) -> object:
        dump = getattr(thing, "model_dump", None)
        if callable(dump):
            return dump()
        return str(thing)

    # ensure_ascii=False keeps letters such as "é" as they are.
    if packed:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=plain)
    return json.dumps(value, ensure_ascii=False, indent=2, default=plain)


def log_into(cache_dir: Path, *, announce: bool = True) -> None:
    """Say that the command works on a project: its log belongs in ``cache_dir``.

    Called once the project is found. Does nothing while the mode is off,
    or if the log file exists already. With ``announce=False`` nothing is
    printed about where the file is: the caller says it in its own way
    (``log_file`` gives the path).
    """

    if _session is None or _session.file.path is not None:
        return
    _open_the_file(_session.file, cache_dir / LOGS_DIR_NAME, announce=announce)


def log_file() -> Path | None:
    """Return the log file of the running command; None if there is none (yet)."""

    if _session is None:
        return None
    return _session.file.path


def is_detailed() -> bool:
    """True while the mode is on at the detailed level."""

    return _session is not None and _PACKAGE_LOGGER.level == DETAIL


def set_detailed(detailed: bool) -> None:
    """Change the level while the mode is on. Does nothing while it is off."""

    if _session is None:
        return
    _PACKAGE_LOGGER.setLevel(DETAIL if detailed else logging.DEBUG)
    if detailed:
        log.debug("from here on: every detail")
    else:
        log.debug("from here on: the less detailed level")


# Pydantic's report of a mistake in a file quotes the value it found there,
# as in "[type=extra_forbidden, input_value='sk-...', input_type=str]". A
# settings file or a manifest can hold a secret by mistake (a key pasted
# into it), so where an error's traceback is written down, that value is
# left out. pydantic writes each report on one line, and `.` does not go
# past the end of a line.
_QUOTED_VALUE = re.compile(r"input_value=.*, input_type=")

# The HTTP library refuses a line of a request's head that it cannot send,
# and its error quotes the line whole: "Illegal header value b'Bearer
# sk-...'". That can be the line that carries a key or a token, so whatever
# follows the three words is left out, to the end of the line.
_HEADER_VALUE = re.compile(r"Illegal header value .*")


def traceback_of(error: BaseException) -> str:
    """Return the traceback of ``error``, without the values in it that may hold a secret.

    Two kinds are left out: a value that pydantic quotes, and a line of a
    request's head that the HTTP library quotes.
    """

    text = "".join(traceback.format_exception(error))
    text = _QUOTED_VALUE.sub("input_value=(not written), input_type=", text)
    return _HEADER_VALUE.sub("Illegal header value (not written)", text)


def where_an_error_came_from(message: str) -> None:
    """Write down where in the code an error meant for the user came from.

    Called by ``fail`` just after it has printed "Error: ``message``". Does
    nothing while the mode is off.

    Usually ``fail`` is called while an error is being handled
    (``except ManifestError as error: fail(str(error))``); that error's
    traceback is the answer. When ``fail`` is called directly, the answer is
    the chain of calls in our own code that led to it.
    """

    if _session is None:
        return

    error = sys.exc_info()[1]  # the error being handled right now, if any
    if error is not None:
        origin = traceback_of(error)
    else:
        # The last two calls are `fail` and this function: left out.
        calls = traceback.extract_stack()[:-2]
        # Only the calls in the tool's own files: those of the libraries
        # that started the command say nothing about the error.
        own_files = str(Path(__file__).parent)
        ours = [call for call in calls if call.filename.startswith(own_files)]
        origin = "Reached by these calls (the last one stopped the command):\n"
        origin += "".join(traceback.format_list(ours))

    log.debug("Error: %s\n%s", message, origin.rstrip())


def end(because: str = "") -> None:
    """Write the last line of the command's log, and switch the mode off.

    Called when the command is over, however it ended. Does nothing while
    the mode is off.

    ``because`` is given when the mode is switched off while the command
    goes on (a chat's /debug off): the words for the last line, in place of
    how the command ended.
    """

    global _session
    if _session is None:
        return
    session = _session
    seconds = monotonic() - session.started

    # How did the command end? If it was stopped by an error, that error is
    # still in flight at this moment, and `sys.exc_info` shows it. (When the
    # mode is switched off on purpose, nothing has ended.)
    error = None if because else sys.exc_info()[1]
    # Two kinds of error carry an exit status: `typer.Exit`, with which a
    # command of ours stops on purpose (for instance after `fail` has
    # printed an error), and the errors Typer raises when the command line
    # itself is wrong (an unknown option, a missing argument).
    exit_status = getattr(error, "exit_code", None)
    if because:
        outcome = because
    elif error is None:
        outcome = "ended with exit status 0"
    elif isinstance(error, typer.Abort | KeyboardInterrupt):
        outcome = "stopped from the keyboard"
    elif isinstance(exit_status, int):
        outcome = f"ended with exit status {exit_status}"
    else:
        # Anything else is a bug. Python prints its traceback on the screen
        # by itself, so here it is written into the file only.
        if session.screen is not None:
            _PACKAGE_LOGGER.removeHandler(session.screen)
        origin = traceback_of(error)
        log.debug("stopped by an error that is a bug in the tool\n%s", origin.rstrip())
        outcome = "ended"
    log.debug("%s after %.2f s", outcome, seconds)

    # A command that found no project: its log goes to the system workspace.
    if session.file.path is None:
        # Imported here, not at the top: system.py imports other files of
        # the tool, and those import this one (see the top of this file).
        from semantic_agent.system import system_dir

        _open_the_file(session.file, system_dir() / LOGS_DIR_NAME)

    # Take our handlers off, and put the logger back to how Python makes
    # one: no level of its own, and its lines passed on to the loggers above.
    _PACKAGE_LOGGER.removeHandler(session.file)
    if session.screen is not None:
        _PACKAGE_LOGGER.removeHandler(session.screen)
    _PACKAGE_LOGGER.setLevel(logging.NOTSET)
    _PACKAGE_LOGGER.propagate = True
    _session = None


def _open_the_file(file: _LogFile, folder: Path, *, announce: bool = True) -> None:
    """Make the log file in ``folder`` and, unless told not to, say on the screen where it is."""

    path = file.open_in(folder)
    if not announce:
        return
    # This one line is shown in a chat as well: it is how the person learns
    # which file to follow from a second terminal.
    if path is None:
        _on_the_screen(
            f"The debug log could not be written into {folder}: check that you may "
            "write there. The command goes on without a log file."
        )
    else:
        _on_the_screen(f"debug log: {path}")
