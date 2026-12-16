"""Keep alignments on disk.

Alignments are permanent records, like blocks and proposals. They live in
the workspace::

    alignments/
        a-3f9a1c0b72.json      one alignment, with its pairs and what became of each

An alignment file is written when the alignment is made, and again whenever
pairs are added or removed, or one of its pairs is decided. It stays until a
person deletes the alignment (``remove.py``).
"""

import logging
import re
from pathlib import Path

from pydantic import ValidationError

from semantic_agent.alignments.model import Alignment, AlignmentError
from semantic_agent.debug import DETAIL
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import describe_problems

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The form of an alignment's id: "a-" and ten characters of a fingerprint
# (see `alignment_id` in model.py). An id that a person or a model gives
# becomes a file name, so the store looks up nothing that has another form:
# not a path, and not a character that no file name can hold.
_ALIGNMENT_ID = re.compile(r"a-[0-9a-f]{10}")


class AlignmentStore:
    """Reads and writes the alignment files in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path_of(self, alignment_id: str) -> Path:
        """Return the file an alignment is, or would be, stored in."""

        return self.folder / f"{alignment_id}.json"

    def get(self, alignment_id: str) -> Alignment:
        """Return the alignment with this id.

        Raises:
            AlignmentError: if there is no such alignment, or its file
                cannot be read as one.
        """

        # Checked before any file is touched: see `_ALIGNMENT_ID`.
        if not _ALIGNMENT_ID.fullmatch(alignment_id):
            msg = f"no alignment '{alignment_id}' in {self.folder}"
            raise AlignmentError(msg)

        alignment = self._read(alignment_id)
        log.log(
            DETAIL,
            "read the alignment %s: '%s' and '%s', %d pair(s)",
            alignment.id,
            alignment.source,
            alignment.target,
            len(alignment.pairs),
        )
        return alignment

    def _read(self, alignment_id: str) -> Alignment:
        """Read one alignment file.

        Raises:
            AlignmentError: if there is no such alignment, or its file
                cannot be read as one, or holds another alignment than the
                one it is named after.
        """

        path = self.path_of(alignment_id)
        try:
            # A file that cannot be read, or is not UTF-8, is an AlignmentError.
            text = read_text_file(path, AlignmentError)
        except FileNotFoundError:
            msg = f"no alignment '{alignment_id}' in {self.folder}"
            raise AlignmentError(msg) from None

        try:
            # pydantic reads the JSON and checks every field.
            alignment = Alignment.model_validate_json(text)
        except ValidationError as error:
            msg = f"{path} is not a valid alignment file:\n{describe_problems(error)}"
            raise AlignmentError(msg) from error

        # An alignment's file is named after the alignment's id. A file that
        # holds another alignment is a copy that somebody made or renamed;
        # reading it would give that alignment a second time.
        if alignment.id != alignment_id:
            msg = (
                f"{path} holds the alignment '{alignment.id}', not the alignment it is named "
                "after; if it is a copy of another file, take it out of the folder"
            )
            raise AlignmentError(msg)
        return alignment

    def save(self, alignment: Alignment) -> None:
        """Write an alignment to its file, replacing the file if it exists."""

        # indent=2 makes the file readable for people and for `git diff`.
        text = alignment.model_dump_json(indent=2) + "\n"
        try:
            write_safely(self.path_of(alignment.id), text.encode("utf-8"))
        except OSError as error:
            msg = f"cannot write {self.path_of(alignment.id)}: {error.strerror or error}"
            raise AlignmentError(msg) from error
        log.log(
            DETAIL,
            "wrote the alignment %s to %s: %d pair(s)",
            alignment.id,
            self.path_of(alignment.id),
            len(alignment.pairs),
        )

    def delete(self, alignment_id: str) -> None:
        """Delete the file of an alignment that was read before (``get`` checks the id)."""

        path = self.path_of(alignment_id)
        try:
            path.unlink()
        except OSError as error:
            msg = f"cannot delete {path}: {error.strerror or error}"
            raise AlignmentError(msg) from error
        log.log(DETAIL, "deleted the file %s", path)

    def all(self, *, skip_unreadable: bool = False) -> list[Alignment]:
        """Return every stored alignment, oldest first.

        With ``skip_unreadable``, a file that cannot be read as an alignment
        is passed over and named in the debug log: for a caller that looks
        for its own among them, and is not to fail for the sake of another.

        Raises:
            AlignmentError: if a file cannot be read, unless they are passed over.
        """

        if not self.folder.is_dir():
            log.log(DETAIL, "there is no folder %s yet: no alignment has been made", self.folder)
            return []  # no alignment has been made yet

        alignments = []
        # `glob` lists the files that match the pattern.
        for path in self.folder.glob("a-*.json"):
            # Only a file whose name is an id is an alignment's file.
            # Anything else is not read: for example the copy that a program
            # which keeps two machines the same leaves behind when a file
            # was changed on both, "a-3f9a1c0b72.sync-conflict-....json".
            if not _ALIGNMENT_ID.fullmatch(path.stem):
                continue
            # `stem` is the file name without ".json", which is the alignment's id.
            try:
                alignments.append(self._read(path.stem))
            except AlignmentError as error:
                if not skip_unreadable:
                    raise
                log.debug("an alignment file was passed over: %s", error)
        alignments.sort(key=lambda alignment: alignment.created_at)
        log.log(DETAIL, "read all %d alignment file(s) in %s", len(alignments), self.folder)
        return alignments
