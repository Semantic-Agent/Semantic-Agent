"""Keep blocks on disk: one JSON file per block.

Blocks are permanent records. Proposals and the change log refer to them by
id, and their stored versions are the proof of what a person or a model
actually saw. They live in the ``blocks/`` folder of the workspace::

    blocks/
        b-0d0162bffa.json     one block, with all its versions

No version is ever taken out of a block file. Saving a block that already
exists writes the file again, with one more version at the end or with a
version marked as verified. (One case is still open: content that returns
to an earlier state is kept twice under the same fingerprint, and a mark is
then written to both entries; see ``verify.py``.)

Whoever changes a block reads its file, works out the new one and writes it.
All of that is done while holding the project's lock (``BlockStore.lock``),
so that two programs cannot each write over what the other has just written.
"""

import logging
import re
from contextlib import AbstractContextManager
from pathlib import Path

from pydantic import ValidationError

from semantic_agent.blocks.model import Block, BlockError
from semantic_agent.debug import DETAIL
from semantic_agent.lock import project_lock
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import describe_problems

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The form of a block's id: "b-" and ten characters of a fingerprint (see
# `block_id` in model.py). An id that a person or a model gives becomes a file
# name, so the store looks up nothing that has another form: not a path, and
# not a character that no file name can hold.
_BLOCK_ID = re.compile(r"b-[0-9a-f]{10}")


class BlockStore:
    """Reads and writes the block files in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path_of(self, block_id: str) -> Path:
        """Return the file a block is, or would be, stored in."""

        return self.folder / f"{block_id}.json"

    def lock(self) -> AbstractContextManager[None]:
        """Hold the lock of the project these blocks belong to (see ``lock.py``).

        To be used with ``with``, around the reading of a block, the working
        out of what it becomes, and its saving::

            with store.lock():
                block = store.get(block_id)
                ...
                store.save(changed)

        The blocks folder lies in the project's workspace
        (``.semantic-space/blocks``), and the lock is that workspace's: the
        same one that accepting a proposal and verifying a block hold.

        Raises (on entering the ``with`` block):
            LockError: if another program holds the lock and does not finish
                in time.
        """

        return project_lock(self.folder.parent)

    def find(self, block_id: str) -> Block | None:
        """Return the block with this id, or ``None`` if there is no such block.

        Raises:
            BlockError: if the file exists but cannot be read as a block.
        """

        # Checked before any file is touched: see `_BLOCK_ID`.
        if not _BLOCK_ID.fullmatch(block_id):
            return None

        block = self._read(self.path_of(block_id))
        if block is not None:
            log.log(
                DETAIL,
                "read the block %s: %d version(s), the latest is %s",
                block.id,
                len(block.versions),
                block.latest.version,
            )
        return block

    def _read(self, path: Path) -> Block | None:
        """Read one block file. Returns ``None`` if the file is not there.

        ``find`` reads one block and says so in the debug log; ``all`` reads
        every block and says so once. Both read a file with this method.

        Raises:
            BlockError: if the file exists but cannot be read as a block, or
                holds another block than the one it is named after.
        """

        try:
            # A file that cannot be read, or is not UTF-8, is a BlockError.
            text = read_text_file(path, BlockError)
        except FileNotFoundError:
            return None

        try:
            # pydantic reads the JSON and checks every field.
            block = Block.model_validate_json(text)
        except ValidationError as error:
            msg = f"{path} is not a valid block file:\n{describe_problems(error)}"
            raise BlockError(msg) from error

        # A block has at least one version: the rest of the program asks
        # for the latest one without looking first (`Block.latest`).
        if not block.versions:
            msg = f"{path} is not a valid block file: it holds no version of the block"
            raise BlockError(msg)

        # A block's file is named after the block's id. A file that holds
        # another block is a copy that somebody made or renamed; reading it
        # would give that block a second time.
        # (`stem` is the file name without ".json".)
        if block.id != path.stem:
            msg = (
                f"{path} holds the block '{block.id}', not the block it is named after; "
                "if it is a copy of another file, take it out of the folder"
            )
            raise BlockError(msg)
        return block

    def get(self, block_id: str) -> Block:
        """Return the block with this id.

        Raises:
            BlockError: if there is no such block.
        """

        block = self.find(block_id)
        if block is None:
            msg = f"no block '{block_id}' in {self.folder}"
            raise BlockError(msg)
        return block

    def save(self, block: Block) -> None:
        """Write a block to its file, replacing the file if it exists."""

        # indent=2 makes the file readable for people and for `git diff`.
        text = block.model_dump_json(indent=2) + "\n"
        try:
            write_safely(self.path_of(block.id), text.encode("utf-8"))
        except OSError as error:
            msg = f"cannot write {self.path_of(block.id)}: {error.strerror or error}"
            raise BlockError(msg) from error
        log.log(
            DETAIL,
            "wrote the block %s to %s: %d version(s), the latest is %s",
            block.id,
            self.path_of(block.id),
            len(block.versions),
            block.latest.version,
        )

    def all(self) -> list[Block]:
        """Return every stored block, in order of id."""

        if not self.folder.is_dir():
            log.log(DETAIL, "there is no folder %s yet: no block has been taken", self.folder)
            return []  # no block has been taken yet

        blocks = []
        # `glob` lists the files that match the pattern; sorted for a fixed order.
        for path in sorted(self.folder.glob("b-*.json")):
            # Only a file whose name is an id is a block's file. Anything
            # else is not read: for example the copy that a program which
            # keeps two machines the same leaves behind when a file was
            # changed on both, "b-0d0162bffa.sync-conflict-....json".
            if not _BLOCK_ID.fullmatch(path.stem):
                continue
            block = self._read(path)
            if block is None:
                # The file was there a moment ago: another program took it away.
                # `stem` is the file name without ".json", which is the block id.
                msg = f"no block '{path.stem}' in {self.folder}"
                raise BlockError(msg)
            log.log(DETAIL, "read %s: %d version(s)", path, len(block.versions))
            blocks.append(block)
        log.log(DETAIL, "read all %d block file(s) in %s", len(blocks), self.folder)
        return blocks
