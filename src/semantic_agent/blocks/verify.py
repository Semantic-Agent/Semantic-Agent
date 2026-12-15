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
    judgement: str = "",
) -> tuple[Block, BlockVersion]:
    """Mark one version of a block as verified, and save the block.

    ``block_ref`` is the id of a block, or "id@version". Without a version,
    the latest is meant. ``by`` is who verifies. If an assistant asked them
    to, ``asked_by`` names it and ``mode`` the mode it works in. If the
    assistant verified at its own judgement (auto mode), ``by`` names the
    assistant and ``judgement`` is the reason it gave.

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
            "judgement": judgement,
        }
    )
    log.debug("marking the block %s@%s as verified by %s", block.id, version.version, by)
    # The mark goes on every record of this content that has none yet. One
    # that was verified before keeps who verified it, and when.
    return _save_with_mark(store, block, marked, only_unmarked=True), marked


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
        update={
            "verified_by": "",
            "verified_at": None,
            "asked_by": "",
            "mode": "",
            "judgement": "",
        }
    )
    log.debug("taking the verified mark off the block %s@%s", block.id, version.version)
    # The mark comes off every record of this content.
    return _save_with_mark(store, block, unmarked, only_unmarked=False), unmarked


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


# What a verification writes into a record of a block, and takes out again.
_THE_MARK = ("verified_by", "verified_at", "asked_by", "mode", "judgement")


def _save_with_mark(
    store: BlockStore, block: Block, changed: BlockVersion, *, only_unmarked: bool
) -> Block:
    """Save ``block`` with the verification of ``changed`` on every record of its content.

    A block can hold the same content more than once: taken at two moments,
    once while its statements were in the ontology and once after they had
    left it, or said again after something else was said in between. Such
    records have the same fingerprint, and each has a time, an ontology and
    a "can be rewritten" of its own.

    It is the content that a person verifies, and that long-term memory
    keeps. So the mark is set on each record of that content, or taken off
    each, and nothing else of a record is touched: only the fields of
    ``_THE_MARK`` are written. With ``only_unmarked`` a record that is
    verified already keeps the mark it has.
    """

    mark = {field: getattr(changed, field) for field in _THE_MARK}
    versions = []
    for version in block.versions:
        same_content = version.version == changed.version
        if same_content and not (only_unmarked and version.verified):
            # `model_copy(update=...)` makes a copy with some fields replaced.
            versions.append(version.model_copy(update=mark))
        else:
            versions.append(version)
    updated = block.model_copy(update={"versions": tuple(versions)})
    store.save(updated)
    return updated
