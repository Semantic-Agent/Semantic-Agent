"""Tests for the lock of a project: one program changes its state at a time.

"Another program" is played by a second Python that takes the lock and holds
it until it is told to stop.
"""

import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from semantic_agent import lock
from semantic_agent.lock import LockError, project_lock
from semantic_agent.proposals import ProposalStore, accept_proposal, propose_add
from semantic_agent.workspace import Workspace, write_manifest

# What the other program runs: take the lock of the workspace named on its
# command line, say so, and hold it until its input is closed.
HOLD_THE_LOCK = """
import sys
from pathlib import Path
from semantic_agent.lock import project_lock

with project_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    sys.stdin.read()
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project with one small ontology."""

    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


@pytest.fixture
def other_program(workspace: Workspace) -> Iterator[subprocess.Popen[str]]:
    """Another program that holds the project's lock until the test lets go of it."""

    program = subprocess.Popen(
        [sys.executable, "-c", HOLD_THE_LOCK, str(workspace.space)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert program.stdout is not None
    assert program.stdout.readline().strip() == "locked"  # wait until it has the lock
    yield program
    # Whatever the test did: make sure the program has stopped.
    program.communicate()


def let_go(program: subprocess.Popen[str]) -> None:
    """Tell the other program to give the lock back, and wait until it has."""

    program.communicate()  # closes its input, which ends it


def test_the_lock_is_given_and_given_back(workspace: Workspace) -> None:
    with project_lock(workspace.space):
        assert (workspace.space / "cache" / "lock").is_file()

    # It can be taken again at once.
    with project_lock(workspace.space):
        pass


def test_a_step_inside_a_step_does_not_wait_for_itself(workspace: Workspace) -> None:
    with project_lock(workspace.space), project_lock(workspace.space):
        pass  # reaching this line means the inner one did not wait

    with project_lock(workspace.space):
        pass  # and the lock was given back in full


def test_a_second_thread_waits_like_a_second_program(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lock, "LOCK_WAIT_SECONDS", 0.2)  # do not make the test wait long
    has_the_lock = threading.Event()
    may_finish = threading.Event()

    def hold_the_lock() -> None:
        """What the first thread runs: a step that holds the lock until it is told to finish."""

        with project_lock(workspace.space):
            has_the_lock.set()
            may_finish.wait(timeout=10)

    first_thread = threading.Thread(target=hold_the_lock)
    first_thread.start()
    try:
        assert has_the_lock.wait(timeout=10)

        # A step in this thread is not a step inside the other thread's: it
        # waits for the lock, and gives up when the time is over.
        refused = pytest.raises(LockError, match="has not finished; nothing was changed here")
        with refused, project_lock(workspace.space):
            pass
    finally:
        may_finish.set()
        first_thread.join()

    # Once the first thread has finished, the lock is free.
    with project_lock(workspace.space):
        pass


def test_a_second_program_waits_and_then_gives_up(
    workspace: Workspace,
    other_program: subprocess.Popen[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lock, "LOCK_WAIT_SECONDS", 0.2)  # do not make the test wait long

    refused = pytest.raises(LockError, match="another Semantic Agent program is changing")
    with refused, project_lock(workspace.space):
        pass

    # Once the other program has finished, the lock is free.
    let_go(other_program)
    with project_lock(workspace.space):
        pass


def test_accepting_waits_for_the_lock_and_changes_nothing_without_it(
    workspace: Workspace,
    other_program: subprocess.Popen[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lock, "LOCK_WAIT_SECONDS", 0.2)
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")

    with pytest.raises(LockError):
        accept_proposal(workspace, proposal.id)

    # Nothing was changed: the proposal is still open, the ontology as it was.
    assert ProposalStore(workspace.proposals_dir).get(proposal.id).status == "proposed"
    assert not workspace.ontology_overlay("library").exists()

    let_go(other_program)
    assert accept_proposal(workspace, proposal.id).status == "accepted"


def test_a_program_that_stops_gives_the_lock_back(
    workspace: Workspace, other_program: subprocess.Popen[str]
) -> None:
    other_program.kill()  # it never gets to give the lock back itself
    other_program.wait()

    with project_lock(workspace.space):
        pass  # the operating system took the lock back for it
