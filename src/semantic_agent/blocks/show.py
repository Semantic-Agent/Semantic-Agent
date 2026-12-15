"""Show a block as text, and build the recipe for a span of lines.

These are the pieces that the command line (``cli_block.py``) and the agent
tools (``tools/block_tools.py``) both need, so that a person and a language
model are shown a block in exactly the same way.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from semantic_agent.blocks.model import Block, BlockError, BlockVersion, Selector
from semantic_agent.blocks.select import file_fingerprint

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.workspace import Workspace


def block_as_text(block: Block, version: BlockVersion, outcome: str = "") -> str:
    """Write a block as text: a few lines about it, an empty line, then its content.

    ``version`` is the version of the block to show. ``outcome`` is what
    fetching found out ("new", "unchanged" or "new version"); it is put in
    the first line when given.
    """

    heading = f"Block {block.id}@{version.version}"
    if outcome:
        heading += f"  ({outcome})"

    lines = [heading, f"  title:    {block.title}"]
    if not block.ontology:
        lines.append("  ontology: none; the block is about the workspace as a whole")
    elif version.ontology_fingerprint:
        lines.append(
            f"  ontology: {block.ontology} (fingerprint {version.ontology_fingerprint[:12]})"
        )
    else:
        lines.append(f"  ontology: {block.ontology}")
    lines.append(f"  recipe:   {block.selector.describe()}")
    if block.about:
        lines.append("  about:    " + ", ".join(block.about))
    if block.based_on:
        lines.append("  based on: " + ", ".join(block.based_on))
    lines.append(f"  form:     {form_in_words(version)}")
    if version.verified_at is not None:
        day = version.verified_at.strftime("%Y-%m-%d")
        if version.judgement:
            # The assistant verified it at its own judgement: auto mode.
            lines.append(
                f"  verified: by the assistant in auto mode ({version.verified_by}) on {day}; "
                "kept in long-term memory"
            )
            lines.append(f"  judged:   {version.judgement}")
        else:
            # (If an assistant asked the person to verify it, that is said too.)
            asked = ", asked for by the assistant" if version.asked_by else ""
            lines.append(
                f"  verified: by {version.verified_by} on {day}{asked}; kept in long-term memory"
            )
    if block.note:
        lines.append(f"  note:     {block.note}")
    lines.append("")
    lines.append(version.content)
    return "\n".join(lines)


def form_in_words(version: BlockVersion) -> str:
    """Say in a few words what a version holds, e.g. "25 statements, can be rewritten"."""

    if version.form == "statements":
        if version.editable:
            return f"{version.statement_count} statements, can be rewritten"
        return f"{version.statement_count} statements, read-only"
    if version.form == "table":
        return "a table, read-only"
    return "plain text, read-only"


def lines_selector(
    workspace: Workspace, ontology_name: str, first_line: int, last_line: int
) -> Selector:
    """Build the recipe for a span of lines of an ontology's own file.

    Lines are counted from 1, and both ends are included.

    Raises:
        BlockError: if the file cannot be read.
    """

    source = workspace.ontology_source(ontology_name)
    try:
        content = source.read_bytes()
    except OSError as error:
        msg = f"cannot read {source}: {error.strerror or error}"
        raise BlockError(msg) from error

    return Selector(
        kind="lines",
        # The recipe stores the file's path relative to the project folder,
        # so that it still works when the project is moved or shared.
        # `as_posix()` writes the path with "/" on every system.
        file=Path(os.path.relpath(source, workspace.root)).as_posix(),
        first_line=first_line,
        last_line=last_line,
        # Line numbers only mean something for one exact version of the file.
        file_fingerprint=file_fingerprint(content),
    )
