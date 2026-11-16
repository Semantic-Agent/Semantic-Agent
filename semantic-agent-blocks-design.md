# Semantic Agent — blocks

**Status:** steps 1 and 2 are built (taking and keeping blocks; the removed list). Proposals,
which use both to change an ontology, are design only · November 2026
**Part of:** [semantic-agent-v0.4-design.md](semantic-agent-v0.4-design.md)

This document describes *blocks*: recorded pieces of an ontology that people and language models
read, cite and rewrite. Blocks are the planned basis for every change to an ontology.

---

## 1. The idea in one paragraph

An ontology is too large to hand to a language model whole, and too delicate to let a model edit
as plain text. A **block** is a small, named piece of it: everything about one class, a span of
lines from the file, the result of a query, or a combination of these. Every block is recorded
with an id, the ontology it came from, what it is about, and the recipe for getting it again.
A model reads blocks, refers to them by id, and proposes a change by handing back a rewritten
block. The tool checks the rewrite and, once a person accepts it, records the change. The
original ontology file is never modified.

## 2. What a block is

> A block is **a set of statements from one ontology, together with a record of how to get them
> again.**

A *statement* is one RDF triple, for example "Margherita is a kind of NamedPizza". A formula such
as "has some TomatoTopping" is several statements hanging off a nameless node; a block always
takes such a formula whole or not at all.

Example. The block "everything about the class Margherita" in the Pizza ontology holds
25 statements. Shown as Turtle, the form a model sees by default, it reads:

```turtle
:Margherita a owl:Class ;
    rdfs:label "Margherita"@en, "Margherita"@pt ;
    rdfs:subClassOf :NamedPizza ,
        [ a owl:Restriction ; owl:onProperty :hasTopping ; owl:someValuesFrom :TomatoTopping ] ,
        [ a owl:Restriction ; owl:onProperty :hasTopping ; owl:someValuesFrom :MozzarellaTopping ] ,
        [ a owl:Restriction ; owl:onProperty :hasTopping ;
          owl:allValuesFrom [ a owl:Class ; owl:unionOf ( :MozzarellaTopping :TomatoTopping ) ] ] ;
    skos:prefLabel "Margherita"@en .
```

Its record says: id `b-0d0162bffa`, ontology `pizza`, about `…#Margherita`, obtained by the
recipe "everything about `…#Margherita`".

## 3. The ways to get a block (selectors)

The recipe for a block is called its **selector**. There are six kinds.

| Kind | Selects | Typical use |
|---|---|---|
| `entity` | Everything the ontology says *about* one named thing: the statements with that thing as subject, with their formulas. | Show a model one class or property; rewrite it. |
| `mentions` | The statements *elsewhere* that refer to one named thing: its subclasses' parent links, domains and ranges that name it, formulas that contain it. | See what depends on a class before deleting it. |
| `statement` | One plain statement between named things or values. | Remove a single parent link or label. |
| `lines` | The statements written in a span of lines of the ontology's file. | Work on the text as the author wrote it, comments included. |
| `query` | The result of a SPARQL query over the ontology. | Anything the other kinds cannot express: "all classes under NamedPizza". |
| `union` | Several selectors joined into one block. | A class together with its parent and the properties it uses. |

Notes on three of them:

- **`mentions` and formulas.** If the thing appears inside a formula, the whole statement that
  carries the formula is selected, because half a formula means nothing. A group of mutually
  disjoint classes that contains the thing is shown whole as well. (When the thing is later
  *deleted*, such a group is trimmed, not dropped, so that its other members stay disjoint.)
- **`lines`.** The span is read together with the prefix lines of the file. If that parses, the
  block holds statements. If it does not (the span cuts a statement in half, or the file is in a
  format that cannot be read in parts), the block holds the plain text and can be read but not
  rewritten. The selector records the fingerprint of the file, so a block taken from an older
  version of the file is recognised as out of date.
- **`query`.** A query that picks existing statements (`CONSTRUCT`, `DESCRIBE`) gives a block of
  statements. A query that returns a table (`SELECT`) gives a read-only table. Queries run on the
  ontology in memory; the endpoint does not need to be running.

## 4. The record

In the code these are pydantic models (`blocks/model.py`), so that they can be written to JSON
and read back. The fields are:

```python
@dataclass(frozen=True)
class Selector:
    """How to get a block: the recipe."""

    kind: str                    # "entity" | "mentions" | "statement" | "lines" | "query" | "union"
    iri: str = ""                # entity, mentions: the named thing
    statement: tuple[str, str, str] | None = None   # statement: subject, predicate, object
    file: str = ""               # lines: the file, relative to the workspace
    first_line: int = 0          # lines: first line of the span (counting from 1)
    last_line: int = 0           # lines: last line of the span, included
    file_fingerprint: str = ""   # lines: fingerprint of the file the line numbers refer to
    query: str = ""              # query: the SPARQL text
    parts: tuple["Selector", ...] = ()               # union: the selectors that are joined


@dataclass(frozen=True)
class BlockVersion:
    """The content of a block at one moment."""

    version: str                 # short fingerprint of the content, e.g. "dac37eb2"
    ontology_fingerprint: str    # which state of the ontology the content was taken from
    form: str                    # "statements" | "text" | "table"
    content: str                 # Turtle, raw lines, or a table
    statement_count: int         # number of statements (0 for text and tables)
    editable: bool               # may this version be rewritten and replaced? (see section 6)
    captured_at: datetime


@dataclass(frozen=True)
class Block:
    """A recorded piece of an ontology."""

    id: str                      # e.g. "b-0d0162bffa"
    ontology: str                # name of the ontology in the workspace, e.g. "pizza"
    selector: Selector           # how to get it again
    about: tuple[str, ...]       # IRIs of the named things the block describes
    title: str                   # short description, e.g. "About Margherita"
    created_by: str              # a person, or an agent and its run
    note: str                    # why the block was taken
    versions: tuple[BlockVersion, ...]   # every content the block has had, oldest first
```

What each part is for:

- **`id`** answers "which block?". It is `b-` followed by a short hash of the ontology name and
  the selector. The same recipe on the same ontology always gives the same id, so two agents
  that ask the same question are talking about the same block.
- **`selector`** answers "how do I get it?".
- **`ontology`** and **`ontology_fingerprint`** answer "from what?".
- **`about`** answers "what is it about?". For `entity` and `mentions` it is the one named thing.
  For the other kinds it is the named subjects of the statements in the block.
- **`versions`** is the history. A block is fetched again whenever it is needed; if its content
  has changed since the last time, a new version is appended. Nothing is ever overwritten. A
  particular version is written `b-0d0162bffa@dac37eb2`.

## 5. Where blocks are kept

Blocks are permanent records, because proposals and the change log refer to them by id.

```
my-workspace/
├── ontologies/
│   ├── pizza.owl              the original; never modified
│   ├── pizza.accepted.ttl     statements that were added
│   └── pizza.removed.json     statements that were removed
├── blocks/
│   └── b-0d0162bffa.json      one file per block, with all its versions
└── history/changes.jsonl      who changed what, when
```

`blocks/` belongs to the workspace and should be kept under version control with it. The content
of a block can always be fetched again from its selector, but the stored versions are the proof
of what a person or model actually saw at the time.

## 6. When a block may be rewritten

A version is **editable** only if all three hold:

1. Its form is statements (not plain text, not a table).
2. Every statement in it really is in the ontology. (A query can build statements that are not.)
3. No formula is cut: for every nameless node in the block, all of its statements are in the
   block.

And at the moment of replacing, a fourth:

4. The block is **fresh**: fetched again, it still has the version the rewrite was based on. If
   the ontology changed in between, the rewrite is refused and has to be redone on the new
   version. This is the rule a text editor follows when it refuses to save over a file that
   changed on disk.

## 7. How blocks change an ontology

Every change is one of three things, and all three are expressed with blocks.

| Change | In terms of blocks |
|---|---|
| **Add** | New statements, as Turtle. No block is needed. |
| **Delete** | Remove the statements of a block. |
| **Replace** | Remove the statements of a block and add the rewritten Turtle in their place. |

A change is first a *proposal*. It names the blocks it was based on, the block it removes (if
any), and the Turtle it adds (if any). Before a person sees it, the tool checks that:

- the added Turtle parses;
- a replacement only makes statements about the things the block is about, so a rewrite of
  `Margherita` cannot quietly change `Pizza`;
- a deletion of an `entity` block leaves nothing behind that still refers to the thing, unless
  the proposal also removes the `mentions` block (this is "cascade");
- the changed ontology still loads, and its Python classes still build.

The person is shown the exact statements that would be removed and added, and accepts or
rejects. Either way a line is written to the change log.

### What accepting does

- **Added statements** are appended to the overlay, `<name>.accepted.ttl`.
- **Removed statements** are recorded in `<name>.removed.json`.
- The ontology is loaded again: *original, minus removed, plus added*. This gives a new
  fingerprint, new records and new Python classes, and the endpoint is refreshed.

### How a removal is stored

The removed list does not store a selector. A query or a line range may select something
different tomorrow, and a removal must mean the same thing every time the ontology is loaded.
So at the moment of accepting, the block is resolved into exact entries of three kinds
(`ontology/removals.py`):

- a **statement**: subject, predicate, object;
- a **formula**: the named thing it hangs from, the relation (for example "subclass of"), and
  what the formula says, stored as N-Triples. Nameless nodes have no stable identity between two
  readings of a file, so when the list is applied, the formula in the ontology that *says the
  same* is the one removed. A formula that hangs from nothing has no thing and relation;
- a **member**: take one named thing out of every free-standing group it belongs to, such as a
  group of mutually disjoint classes. The rest of the group stays; a group left with fewer than
  two members is removed whole.

`removals_for(statements)` turns any whole set of statements into statement and formula entries.
An entry that matches nothing when the list is applied is ignored; it means the original file
no longer contains that statement.

Statements that came from the overlay are not recorded as removed; they are simply deleted from
the overlay, since that file is ours.

## 8. Choices made, and why

| Question | Choice | Reason |
|---|---|---|
| Are blocks kept? | Yes, permanently, with every version. | Proposals and the change log refer to them; they are the record of what was seen. |
| Does replacing a `lines` block edit the file? | No. The rewritten lines are read as statements, and the difference is recorded as a change. | The original file is never modified, so every change can be reviewed and undone, and a model cannot break the file's syntax. |
| What form does a model see by default? | Turtle, rebuilt from the statements. | It is the same for every file format (RDF/XML, OWL/XML, functional syntax, …) and is the most compact. The original lines are available through a `lines` block. |
| Where do queries run? | In memory, on the loaded ontology. | No server has to be running, and the result matches the records exactly. |
| How is a block identified? | By a hash of its ontology and selector. | The same question always gives the same id. |

## 9. Commands

These are built (`cli_block.py`):

```
semantic-agent block get NAME --about CLASS          everything about one thing
semantic-agent block get NAME --mentions CLASS       what refers to it
semantic-agent block get NAME --lines 480-512        a span of the source file
semantic-agent block get NAME --query "CONSTRUCT …"  the result of a query
semantic-agent block combine ID ID …                 join blocks into one
semantic-agent block show ID                         print a block and its record
semantic-agent block list [--ontology NAME] [--about IRI]
semantic-agent block refresh ID                      fetch it again; add a version if it changed
```

`block get` prints the block and saves its record. A thing can be named by its IRI, the last part
of its IRI, or a label. `block show` prints what is stored without reading the ontology. Agents
will use the same operations as tools. The commands that turn a block into a proposal
(`block replace`, `block remove`) belong to the proposals step and are not built.

## 10. Limits

- **Lines in XML files.** A span of an RDF/XML file is XML, which is harder for a model to
  rewrite than Turtle. `entity` blocks are the better choice there.
- **Lines in OWL-only formats.** Files in OWL/XML, functional or Manchester syntax cannot be read
  in parts, so their `lines` blocks are plain text only.
- **Layout is not kept.** A block shown as Turtle is rebuilt from statements; the comments and
  ordering of the source file appear only in `lines` blocks.
- **A block is not a guarantee of meaning.** The checks in section 7 are structural. Whether a
  rewritten class still means the right thing is for the reviewer, and later a reasoner, to judge.
- **Undo is not part of this design.** The change log records what happened; reverting an
  accepted change is a later addition.

## 11. Build order

1. Blocks: selectors, the record, the store, and the `block` commands. Read-only. **Built.**
2. Removal: the removed list, applied when an ontology is loaded. **Built.** There is no
   command that writes the list yet; that comes with proposals.
3. Proposals: add, delete and replace, with the checks, `accept` / `reject`, and the change log.
4. Agent tools that get blocks and make proposals.
