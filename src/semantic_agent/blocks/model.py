"""The records that describe a block.

A *block* is a recorded piece of an ontology: a set of statements, together
with a record of how to get them again. The idea is explained in
``semantic-agent-blocks-design.md``; this file defines the three records:

* ``Selector``      the recipe: how to get the block
* ``BlockVersion``  the content of a block at one moment
* ``Block``         the block itself: id, ontology, recipe, and all its versions

The records are pydantic models, because pydantic can turn them into JSON
and back, which is how blocks are stored on disk (see ``store.py``). They are
"frozen": once created they cannot be changed.
"""

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology.records import short_name


class BlockError(SemanticAgentError):
    """A block could not be found, fetched or stored.

    The message is written for the user and is shown as it is by the command line.
    """


class _Record(BaseModel):
    """Base class of the records: read-only, and unknown fields are an error."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Selector(_Record):
    """The recipe for a block: how to get its statements out of an ontology.

    ``kind`` says which sort of recipe this is; the other fields are filled
    in depending on the kind:

    ===========  ==========================================  =====================
    kind         selects                                     fields used
    ===========  ==========================================  =====================
    "entity"     everything about one named thing            iri
    "mentions"   the statements elsewhere that refer to it   iri
    "statement"  one plain statement                         statement
    "lines"      the statements written in a span of lines   file, first_line,
                 of the ontology's file                      last_line,
                                                             file_fingerprint
    "query"      the result of a SPARQL query                query
    "union"      several selectors joined into one           parts
    "written"    nothing: the block was written, not taken   key
    ===========  ==========================================  =====================

    A "written" block holds something a person or an agent learned, such as
    a lesson or a fact. There is no recipe that could get it again, so it
    cannot be refreshed; its content only changes when someone revises it.
    """

    kind: Literal["entity", "mentions", "statement", "lines", "query", "union", "written"]

    # entity, mentions: the IRI of the named thing.
    iri: str = ""

    # statement: subject, predicate and object. Subject and predicate are
    # IRIs. The object is an IRI, or a value written the Turtle way, for
    # example "Margherita"@en (with the quotes).
    statement: tuple[str, str, str] | None = None

    # lines: the file (relative to the project folder), the first and last
    # line of the span (counting from 1, both included), and the fingerprint
    # of the file. Line numbers only mean something for one exact version of
    # a file, so the fingerprint is part of the recipe.
    file: str = ""
    first_line: int = 0
    last_line: int = 0
    file_fingerprint: str = ""

    # query: the SPARQL text.
    query: str = ""

    # union: the selectors that are joined.
    parts: tuple["Selector", ...] = ()

    # written: a few random characters. A block's id is worked out from its
    # recipe, and all written blocks have the same (empty) recipe, so this
    # is what makes each of them a block of its own.
    key: str = ""

    def describe(self) -> str:
        """Return the recipe in plain words, for showing to a person."""

        if self.kind == "entity":
            return f"everything about <{self.iri}>"
        if self.kind == "mentions":
            return f"the statements elsewhere that refer to <{self.iri}>"
        if self.kind == "statement" and self.statement is not None:
            subject, predicate, value = self.statement
            return f"the statement <{subject}> <{predicate}> {value}"
        if self.kind == "lines":
            return f"lines {self.first_line} to {self.last_line} of {self.file}"
        if self.kind == "query":
            return f"the result of the query: {one_line(self.query)}"
        if self.kind == "written":
            return "written, not taken from an ontology"
        # union. (A "statement" recipe that names no statement ends here too,
        # and gives an empty text; `select` refuses to carry such a recipe out.)
        return " + ".join(part.describe() for part in self.parts)

    def title(self) -> str:
        """Return a short title for a block made with this recipe."""

        if self.kind == "entity":
            return f"About {short_name(self.iri)}"
        if self.kind == "mentions":
            return f"Mentions of {short_name(self.iri)}"
        if self.kind == "statement" and self.statement is not None:
            return f"One statement about {short_name(self.statement[0])}"
        if self.kind == "lines":
            return f"Lines {self.first_line}-{self.last_line} of {self.file}"
        if self.kind == "query":
            return f"Query: {one_line(self.query)}"
        if self.kind == "written":
            return "A written block"  # the writer normally gives a better title
        # union
        return " + ".join(part.title() for part in self.parts)


class BlockVersion(_Record):
    """The content of a block at one moment."""

    # A short fingerprint of the content. Two versions with the same
    # fingerprint say exactly the same thing.
    version: str

    # The fingerprint of the ontology the content was taken from.
    ontology_fingerprint: str

    # "statements": RDF statements, shown as Turtle
    # "text":       plain lines from a file that could not be read as statements
    # "table":      the rows returned by a SELECT query
    form: Literal["statements", "text", "table"]

    content: str  # the block itself, as text
    statement_count: int  # number of statements; 0 for "text" and "table"

    # May this version be rewritten and put back? True only for statements
    # that all really are in the ontology, with no formula cut in half.
    editable: bool

    captured_at: datetime

    # Verification. A block is working material until one of its versions is
    # verified: by a person, or by the assistant where its user chose auto
    # mode. A verified version is kept in long-term memory (the endpoint,
    # see the ``memory/`` folder). Empty until then.
    verified_by: str = ""
    verified_at: datetime | None = None
    # If an assistant asked for the verification: the assistant and its
    # run, and the mode it worked in ("manual": the user said yes). Both are
    # empty when the user verified unasked, by typing the command.
    asked_by: str = ""
    mode: str = ""
    # If the assistant verified at its own judgement, in auto mode: the
    # reason it gave. ``verified_by`` then names the assistant, and ``mode``
    # is "auto". Empty for every verification by a person.
    judgement: str = ""

    @property
    def verified(self) -> bool:
        """True if this version is verified: by a person, or by the assistant in auto mode."""

        return self.verified_at is not None


class Block(_Record):
    """A recorded piece of an ontology."""

    id: str  # e.g. "b-0d0162bffa"; see `block_id`

    # Name of the ontology in the workspace, e.g. "pizza". Empty for a
    # written block that is about the workspace as a whole.
    ontology: str
    selector: Selector  # how to get it again
    about: tuple[str, ...]  # IRIs of the named things the block describes
    title: str  # short description, e.g. "About Margherita"
    created_by: str  # a person, or an agent and its run
    note: str  # why the block was taken

    # Written blocks only: the blocks this one rests on, each written
    # "id@version". They are the evidence for what the block says.
    based_on: tuple[str, ...] = ()

    # Every content the block has had, oldest first. A block is never
    # overwritten: when its content changes, a version is added.
    versions: tuple[BlockVersion, ...]

    @property
    def latest(self) -> BlockVersion:
        """The most recent version."""

        return self.versions[-1]

    def version(self, wanted: str) -> BlockVersion:
        """Return the version with the given fingerprint.

        Raises:
            BlockError: if the block has no such version.
        """

        for candidate in self.versions:
            if candidate.version == wanted:
                return candidate
        known = ", ".join(candidate.version for candidate in self.versions)
        msg = f"block {self.id} has no version '{wanted}' (it has: {known})"
        raise BlockError(msg)


def block_id(ontology: str, selector: Selector) -> str:
    """Work out the id of the block that a recipe gives on an ontology.

    The id is "b-" followed by ten characters of a fingerprint of the
    ontology's name and the recipe. The same recipe on the same ontology
    therefore always has the same id, whoever asks and whenever.
    """

    # `model_dump_json` writes the selector as JSON text, always with the
    # fields in the same order, so equal selectors give equal text.
    text = ontology + "\n" + selector.model_dump_json()
    return "b-" + hashlib.sha256(text.encode()).hexdigest()[:10]


def one_line(text: str, limit: int = 60) -> str:
    """Squeeze ``text`` onto one line and shorten it to ``limit`` characters."""

    # `split()` with no argument cuts at any white space, including new lines.
    squeezed = " ".join(text.split())
    if len(squeezed) > limit:
        return squeezed[: limit - 1] + "…"
    return squeezed
