"""Verify a block: move one of its versions into long-term memory.

Blocks are working material. Anyone, a person or an agent, can take or write
as many as they like, and nothing depends on them being right. They are the
short-term memory of the workspace.

Long-term memory is the endpoint, and it holds only what a person has
checked. *Verifying* is that check: it marks one version of a block as
verified, and verified versions are what gets stored in the endpoint (see
``memory/sync.py``). Taking the mark away again removes the version from the
endpoint at the next sync.

There is deliberately no agent tool for either. Like accepting a proposal,
deciding what is worth keeping is for a person.
"""

import logging
from datetime import UTC, datetime

from semantic_agent.blocks.model import Block, BlockError, BlockVersion
from semantic_agent.blocks.store import BlockStore

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def verify_block(
    store: BlockStore,
    block_ref: str,
    *,
    by: str = "command line",
    asked_by: str = "",
    mode: str = "",
) -> tuple[Block, BlockVersion]:
    """Mark one version of a block as verified, and save the block.

    ``block_ref`` is the id of a block, or "id@version". Without a version,
    the latest is meant. ``by`` is who verifies. If an assistant asked them
    to, ``asked_by`` names it and ``mode`` the mode it works in.

    Returns:
        The block as it is now, and the version that was marked.

    Raises:
        BlockError: if there is no such block or version, or the version is
            already verified.
    """

    block, version = version_to_verify(store, block_ref)

    # `model_copy(update=...)` makes a copy with some fields replaced; the
    # records themselves cannot be changed.
    marked = version.model_copy(
        update={
            "verified_by": by,
            "verified_at": datetime.now(UTC),
            "asked_by": asked_by,
            "mode": mode,
        }
    )
    log.debug("marking the block %s@%s as verified by %s", block.id, version.version, by)
    return _save_with(store, block, marked), marked


def unverify_block(store: BlockStore, block_ref: str) -> tuple[Block, BlockVersion]:
    """Take the verified mark off one version of a block, and save the block.

    Returns:
        The block as it is now, and the version the mark was taken off.

    Raises:
        BlockError: if there is no such block or version, or the version is
            not verified.
    """

    block, version = version_to_unverify(store, block_ref)

    # Nothing is kept of a verification that is taken back.
    unmarked = version.model_copy(
        update={"verified_by": "", "verified_at": None, "asked_by": "", "mode": ""}
    )
    log.debug("taking the verified mark off the block %s@%s", block.id, version.version)
    return _save_with(store, block, unmarked), unmarked


def version_to_verify(store: BlockStore, block_ref: str) -> tuple[Block, BlockVersion]:
    """Find the block and the version that ``block_ref`` names, to verify that version.

    Nothing is changed. Whoever wants to say what would be verified, before
    it is, asks here.

    Raises:
        BlockError: if there is no such block or version, or the version is
            already verified.
    """

    block, version = _find(store, block_ref)
    if version.verified:
        msg = f"block {block.id}@{version.version} is already verified (by {version.verified_by})"
        raise BlockError(msg)
    return block, version


def version_to_unverify(store: BlockStore, block_ref: str) -> tuple[Block, BlockVersion]:
    """Find the block and the version that ``block_ref`` names, to take its mark off.

    Raises:
        BlockError: if there is no such block or version, or the version is
            not verified.
    """

    block, version = _find(store, block_ref)
    if not version.verified:
        msg = f"block {block.id}@{version.version} is not verified"
        raise BlockError(msg)
    return block, version


def _find(store: BlockStore, block_ref: str) -> tuple[Block, BlockVersion]:
    """Find the block and the version that ``block_ref`` names."""

    block_id, _, wanted = block_ref.partition("@")
    block = store.get(block_id)
    version = block.version(wanted) if wanted else block.latest
    return block, version


def _save_with(store: BlockStore, block: Block, changed: BlockVersion) -> Block:
    """Save ``block`` with one of its versions replaced by ``changed``."""

    versions = tuple(
        changed if version.version == changed.version else version for version in block.versions
    )
    updated = block.model_copy(update={"versions": versions})
    store.save(updated)
    return updated
