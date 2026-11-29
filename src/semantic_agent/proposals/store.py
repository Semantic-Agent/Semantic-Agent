"""Keep proposals on disk, and write the change log.

Proposals are permanent records, like blocks. They live in the workspace::

    proposals/
        p-3f9a1c0b72.json      one proposal, with what became of it
    history/
        changes.jsonl          one line for every accepted or rejected proposal

A proposal file is written once when the proposal is made, and once more
when it is accepted or rejected. The change log only ever grows.
"""

import logging
import re
from pathlib import Path

from pydantic import ValidationError

from semantic_agent.debug import DETAIL
from semantic_agent.ontology import problem_with_removal
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.proposals.model import Decision, Proposal, ProposalError
from semantic_agent.settings import describe_problems

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The form of a proposal's id: "p-" and ten characters of a fingerprint (see
# `proposal_id` in model.py). An id that a person or a model gives becomes a
# file name, so the store looks up nothing that has another form: not a path,
# and not a character that no file name can hold.
_PROPOSAL_ID = re.compile(r"p-[0-9a-f]{10}")


class ProposalStore:
    """Reads and writes the proposal files in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path_of(self, proposal_id: str) -> Path:
        """Return the file a proposal is, or would be, stored in."""

        return self.folder / f"{proposal_id}.json"

    def get(self, proposal_id: str) -> Proposal:
        """Return the proposal with this id.

        Raises:
            ProposalError: if there is no such proposal, or its file cannot
                be read as one.
        """

        # Checked before any file is touched: see `_PROPOSAL_ID`.
        if not _PROPOSAL_ID.fullmatch(proposal_id):
            msg = f"no proposal '{proposal_id}' in {self.folder}"
            raise ProposalError(msg)

        proposal = self._read(proposal_id)
        log.log(
            DETAIL,
            "read the proposal %s: '%s' on the ontology '%s', %s",
            proposal.id,
            proposal.kind,
            proposal.ontology,
            proposal.status,
        )
        return proposal

    def _read(self, proposal_id: str) -> Proposal:
        """Read one proposal file.

        ``get`` reads one proposal and says so in the debug log; ``all``
        reads every proposal and says so once. Both read a file with this
        method.

        Raises:
            ProposalError: if there is no such proposal, or its file cannot
                be read as one, or holds another proposal than the one it
                is named after.
        """

        path = self.path_of(proposal_id)
        try:
            # A file that cannot be read, or is not UTF-8, is a ProposalError.
            text = read_text_file(path, ProposalError)
        except FileNotFoundError:
            msg = f"no proposal '{proposal_id}' in {self.folder}"
            raise ProposalError(msg) from None

        try:
            # pydantic reads the JSON and checks every field.
            proposal = Proposal.model_validate_json(text)
        except ValidationError as error:
            msg = f"{path} is not a valid proposal file:\n{describe_problems(error)}"
            raise ProposalError(msg) from error

        # What the proposal takes out is kept as entries of a removed list.
        # Each is checked as it is there (see `problem_with_removal`): an
        # entry that cannot be read would otherwise stop the program with
        # an error of the rdflib library when the change is shown, accepted
        # or checked. They are counted from 1.
        for number, removal in enumerate(proposal.removals, start=1):
            problem = problem_with_removal(removal)
            if problem is not None:
                msg = f"{path} is not a valid proposal file: removal {number}: {problem}"
                raise ProposalError(msg)

        # A proposal's file is named after the proposal's id. A file that
        # holds another proposal is a copy that somebody made or renamed;
        # reading it would give that proposal a second time.
        if proposal.id != proposal_id:
            msg = (
                f"{path} holds the proposal '{proposal.id}', not the proposal it is named "
                "after; if it is a copy of another file, take it out of the folder"
            )
            raise ProposalError(msg)
        return proposal

    def save(self, proposal: Proposal) -> None:
        """Write a proposal to its file, replacing the file if it exists."""

        # indent=2 makes the file readable for people and for `git diff`.
        text = proposal.model_dump_json(indent=2) + "\n"
        try:
            write_safely(self.path_of(proposal.id), text.encode("utf-8"))
        except OSError as error:
            msg = f"cannot write {self.path_of(proposal.id)}: {error.strerror or error}"
            raise ProposalError(msg) from error
        log.log(
            DETAIL,
            "wrote the proposal %s to %s: %s",
            proposal.id,
            self.path_of(proposal.id),
            proposal.status,
        )

    def all(self) -> list[Proposal]:
        """Return every stored proposal, oldest first."""

        if not self.folder.is_dir():
            log.log(DETAIL, "there is no folder %s yet: no proposal has been made", self.folder)
            return []  # no proposal has been made yet

        proposals = []
        # `glob` lists the files that match the pattern.
        for path in self.folder.glob("p-*.json"):
            # Only a file whose name is an id is a proposal's file. Anything
            # else is not read: for example the copy that a program which
            # keeps two machines the same leaves behind when a file was
            # changed on both, "p-3f9a1c0b72.sync-conflict-....json".
            if not _PROPOSAL_ID.fullmatch(path.stem):
                continue
            # `stem` is the file name without ".json", which is the proposal id.
            proposal = self._read(path.stem)
            log.log(DETAIL, "read %s: %s", path, proposal.status)
            proposals.append(proposal)
        proposals.sort(key=lambda proposal: proposal.created_at)
        log.log(DETAIL, "read all %d proposal file(s) in %s", len(proposals), self.folder)
        return proposals


def append_to_change_log(log_file: Path, decision: Decision) -> None:
    """Add one line to the change log.

    Raises:
        ProposalError: if the file cannot be written.
    """

    # One decision per line, as JSON (this layout is called "JSON Lines").
    line = decision.model_dump_json() + "\n"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        # Mode "a" (append) adds to the end and never touches earlier lines.
        with log_file.open("a", encoding="utf-8") as stream:
            stream.write(line)
    except OSError as error:
        msg = f"cannot write {log_file}: {error.strerror or error}"
        raise ProposalError(msg) from error
    log.log(
        DETAIL,
        "added a line to the change log %s: %s %s by %s",
        log_file,
        decision.proposal,
        decision.decision,
        decision.by,
    )


def read_change_log(log_file: Path) -> list[Decision]:
    """Return every line of the change log, oldest first. No file means no lines.

    Raises:
        ProposalError: if the file cannot be read or holds a line that is
            not a decision.
    """

    try:
        # A file that cannot be read, or is not UTF-8, is a ProposalError.
        text = read_text_file(log_file, ProposalError)
    except FileNotFoundError:
        log.log(DETAIL, "there is no change log %s yet: nothing has been decided", log_file)
        return []

    decisions = []
    # Cut at the line end "\n" only. `splitlines()` would also cut at other
    # characters, such as U+2028, which may stand inside a reason.
    for line in text.split("\n"):
        if not line.strip():
            continue  # an empty line
        try:
            decisions.append(Decision.model_validate_json(line))
        except ValidationError as error:
            # What was checked is one line, not the file.
            problems = describe_problems(error, whole="(whole line)")
            msg = f"{log_file} holds a line that is not a decision:\n{problems}"
            raise ProposalError(msg) from error
    log.log(DETAIL, "read the change log %s: %d decision(s)", log_file, len(decisions))
    return decisions
