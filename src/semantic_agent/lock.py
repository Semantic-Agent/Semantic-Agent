"""The lock of a project: one program changes its state at a time.

Two programs can work on the same project at once, for example a chat and a
command typed in another terminal. Reading is always safe. But a step that
changes the state (accepting a proposal, verifying a block, adding an
ontology, saving settings) reads some files, works out new ones and writes
them. If two such steps ran at the same moment, one could write over what
the other had just written.

So each such step holds the project's lock while it runs::

    with project_lock(workspace.space):
        ...read, work out, write...

A second program that wants the lock waits for the first to finish. If that
takes longer than a few seconds, it gives up with a message, and nothing has
been changed.

Bringing the endpoint up to date (``memory/sync.py``) holds the lock as
well, though it changes no file of the project: what it reads from the files
must still be true when it is uploaded.

The waiting itself is ``wait_for_lock``. The file that holds a ChatGPT
sign-in (``chatgpt_auth.py``) is locked with it too, so that both locks wait
equally long and give up in the same way.

How it works: the lock is a file in the workspace's cache, and we ask the
operating system for an "exclusive lock" on it (``flock``). The system gives
it to one program at a time, and takes it back by itself if that program
stops, even if it crashes. So a lock is never left behind. This works on
Linux and macOS.
"""

from __future__ import annotations

import fcntl
import logging
import threading
from contextlib import contextmanager
from time import monotonic, sleep
from typing import TYPE_CHECKING

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import IO

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# Where the lock file is, inside the project workspace. It is in the cache
# because it holds nothing: it only has to exist while a program runs.
LOCK_FILE = "cache/lock"

# How long a step waits for another program to finish, in seconds.
LOCK_WAIT_SECONDS = 10.0

# The locks this program holds right now: the lock file and the thread that
# holds it, and how many steps inside each other hold it. A step may call
# another step (the chat's /save reads the workspace again while it saves);
# the inner one must not wait for the outer one, which is the same program.
#
# The count is kept for each thread on its own. A program can do two things
# at once, each in its own "thread". A step in a second thread is not inside
# the step of the first: it waits for the lock, as a second program does.
# (A thread is known by a number, which `threading.get_ident()` gives.)
_held: dict[tuple[Path, int], int] = {}


class LockError(SemanticAgentError):
    """Another program is changing the project, and did not finish in time."""


def wait_for_lock(stream: IO[str], message: str) -> None:
    """Take the lock on the open file ``stream``, waiting at most LOCK_WAIT_SECONDS.

    The lock is given back when the file is closed, also if the program
    crashes.

    Raises:
        LockError: with ``message``, if another program still holds the lock
            when the time is up.
    """

    # Ask for the lock without waiting (LOCK_NB), again and again until
    # we get it or time is up. Asking without waiting lets us give up;
    # a plain request would wait forever.
    started = monotonic()
    give_up_at = started + LOCK_WAIT_SECONDS
    had_to_wait = False
    while True:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            had_to_wait = True
            if monotonic() >= give_up_at:
                log.debug(
                    "gave up on the lock %s after %.2f s: another program still holds it",
                    stream.name,
                    monotonic() - started,
                )
                raise LockError(message) from None
            sleep(0.05)
            continue  # ask again

        if had_to_wait:
            log.debug(
                "took the lock %s after waiting %.2f s for another program",
                stream.name,
                monotonic() - started,
            )
        else:
            log.log(DETAIL, "took the lock %s at once", stream.name)
        return


# `@contextmanager` turns a function with one `yield` into something usable
# with `with`: the part before `yield` runs on entering the block, the part
# after it on leaving, also when the block raised an error.
@contextmanager
def project_lock(space: Path) -> Iterator[None]:
    """Hold the lock of the project whose workspace is the folder ``space``.

    Raises:
        LockError: if another program holds the lock for longer than
            LOCK_WAIT_SECONDS.
    """

    lock_file = (space / LOCK_FILE).resolve()
    held_here = (lock_file, threading.get_ident())  # this lock, in the thread that runs now

    # This thread of the program holds the lock already: go on, and keep count.
    if _held.get(held_here, 0) > 0:
        log.log(DETAIL, "the lock %s is held by this program already: going on", lock_file)
        _held[held_here] += 1
        try:
            yield
        finally:
            _held[held_here] -= 1
        return

    # parents=True also creates missing parent folders;
    # exist_ok=True means "no error if the folder is already there".
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("w", encoding="ascii") as stream:
        wait_for_lock(
            stream,
            "another Semantic Agent program is changing this project and has not "
            "finished; nothing was changed here. Try again in a moment",
        )

        _held[held_here] = 1
        try:
            yield
        finally:
            del _held[held_here]
            fcntl.flock(stream, fcntl.LOCK_UN)  # give the lock back
            log.log(DETAIL, "gave the lock %s back", lock_file)
