"""Keep blocks on disk: one JSON file per block.

Blocks are permanent records. Proposals and the change log refer to them by
id, and their stored versions are the proof of what a person or a model
actually saw. They live in the ``blocks/`` folder of the workspace::

    blocks/
        b-0d0162bffa.json     one block, with all its versions

Nothing in a block file is ever removed. Saving a block that already exists
writes the file again with one more version at the end.
"""

from pathlib import Path

from pydantic import ValidationError

from semantic_agent.blocks.model import Block, BlockError
from semantic_agent.ontology.formats import write_safely


class BlockStore:
    """Reads and writes the block files in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path_of(self, block_id: str) -> Path:
        """Return the file a block is, or would be, stored in."""

        return self.folder / f"{block_id}.json"

    def find(self, block_id: str) -> Block | None:
        """Return the block with this id, or ``None`` if there is no such block.

        Raises:
            BlockError: if the file exists but cannot be read as a block.
        """

        path = self.path_of(block_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as error:
            msg = f"cannot read {path}: {error.strerror or error}"
            raise BlockError(msg) from error

        try:
            # pydantic reads the JSON and checks every field.
            return Block.model_validate_json(text)
        except ValidationError as error:
            msg = f"{path} is not a valid block file: {error}"
            raise BlockError(msg) from error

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

    def all(self) -> list[Block]:
        """Return every stored block, in order of id."""

        if not self.folder.is_dir():
            return []  # no block has been taken yet

        blocks = []
        # `glob` lists the files that match the pattern; sorted for a fixed order.
        for path in sorted(self.folder.glob("b-*.json")):
            # `stem` is the file name without ".json", which is the block id.
            blocks.append(self.get(path.stem))
        return blocks
