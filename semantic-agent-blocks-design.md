# Semantic Agent — blocks

**Status:** built: taking and keeping blocks, the removed list, proposals that change an
ontology, and the agent tools on top of them · November 2026
**Part of:** [semantic-agent-v0.4-design.md](semantic-agent-v0.4-design.md)

This document describes *blocks*: recorded pieces of an ontology that people and language models
read, cite and rewrite. Blocks are the basis for every change to an ontology.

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
| `mentions` | The statements *elsewhere* that refer to one named thing: its subclasses' parent links, domains and ranges that name it, formulas that contain it, and statements that use it as their relation (`anna writes emma` for the property `writes`). | See what depends on a class before deleting it. |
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

Blocks are the workspace's short-term memory: working material that anyone may take at any
time. A version that a person *verifies* (`block verify ID`) is also kept in the endpoint, the
long-term memory, where it can be asked with SPARQL. See section 10 of
[semantic-agent-agents-design.md](semantic-agent-agents-design.md).

Blocks are permanent records, because proposals and the change log refer to them by id.

```
my-workspace/
├── ontologies/
│   ├── pizza.owl              the original; never modified
│   ├── pizza.accepted.ttl     statements that were added
│   └── pizza.removed.json     statements that were removed
├── blocks/
│   └── b-0d0162bffa.json      one file per block, with all its versions
├── proposals/
│   └── p-3f9a1c0b72.json      one file per proposal, with what became of it
└── history/changes.jsonl      one line per accepted or rejected proposal
```

`blocks/`, `proposals/` and `history/` belong to the workspace and should be kept under version
control with it. The content
of a block can always be fetched again from its selector, but the stored versions are the proof
of what a person or model actually saw at the time.

## 6. When a block may be rewritten

A version is **editable** only if all three hold:

1. Its form is statements (not plain text, not a table).
2. Every statement in it really is in the ontology. (A query can build statements that are not.)
3. No formula is cut: for every nameless node in the block, all of its statements are in the
   block.

Rules 2 and 3 are checked unit by unit. A **unit** is the smallest piece that can be added or
removed on its own: a plain statement, a formula together with the statement that carries it, or
a formula that hangs from nothing (a group of disjoint classes). A nameless node has no stable
name, so a unit with a formula is looked up by *what it says* (`units_of` and `has_unit` in
`ontology/formulas.py`).

And both when a proposal is made from the block and when that proposal is accepted, a fourth:

4. The block is **fresh**: fetched again, it still has the version the rewrite was based on. If
   the ontology changed in between, the rewrite is refused and has to be redone on the new
   version. This is the rule a text editor follows when it refuses to save over a file that
   changed on disk.

## 7. How blocks change an ontology

Every change is one of three things, and all three are expressed with blocks.

| Change | In terms of blocks | Command |
|---|---|---|
| **Add** | New statements, as Turtle. No block is needed. | `propose add NAME FILE` |
| **Remove** | Take the statements of a block out. | `propose remove BLOCK [--cascade]` |
| **Replace** | Compare a block with a rewritten version of it; take out what the rewrite no longer says, put in what it says newly. | `propose replace BLOCK FILE` |

Replace is how a language model edits an ontology. It is shown a block as Turtle and hands back
the Turtle it would like to see instead. It never touches a file, and it does not have to say
what it changed: the tool works that out by comparing the two, unit by unit.

### The proposal

A change is first a *proposal* (`proposals/model.py`), kept as `proposals/<id>.json`:

```python
class Proposal:
    id: str                          # e.g. "p-3f9a1c0b72"
    ontology: str                    # e.g. "pizza"
    kind: str                        # "add" | "remove" | "replace"
    based_on: tuple[str, ...]        # the blocks it was made from, each "id@version"
    removals: tuple[Removal, ...]    # what is taken out: entries for the removed list
    additions: str                   # what is put in, as Turtle
    created_by: str
    note: str
    created_at: datetime
    status: str                      # "proposed" | "accepted" | "rejected"
    decided_by: str
    decided_at: datetime | None
    reason: str                      # why it was rejected
    fingerprint_before: str          # accepted only: the ontology before ...
    fingerprint_after: str           # ... and after the change
```

A proposal holds the change itself, exactly: the entries that will go onto the removed list and
the Turtle that will go into the overlay. What a person reviews is what will be written.

### What is checked when a proposal is made

- **The Turtle can be read.** The ontology's prefixes may be used without declaring them. A
  relative IRI such as `<#Book>` is refused, because the text has no file address to resolve it
  against.
- **The block is fresh and editable** (remove and replace; section 6).
- **Add: there is something new.** Statements the ontology already makes are left out; if none
  are left, the proposal is refused.
- **Replace: the rewrite stays inside its block.** New statements must be about a thing the
  block already makes statements about. A rewrite of `Margherita` cannot quietly change
  `Pizza`; new things go into an add proposal. A rewrite that says the same as the block, or
  says nothing, is refused.
- **Remove: nothing is left dangling.** Removing an `entity` block deletes the thing. That is
  refused while statements elsewhere still refer to it, unless `--cascade` is given.
- **The changed ontology still works.** The change is carried out on a copy in memory, which
  must still give records and Python classes.

### Cascade

`propose remove BLOCK --cascade` removes a thing together with everything that refers to it: the
`entity` block and the `mentions` block. Both are recorded in `based_on`. One kind of mention is
treated differently: a group such as "A, B and C are all disjoint" is not removed for listing the
thing. The thing is taken out and the rest of the group stays (a `member` entry; see below).

Cascade can remove more than the name suggests, because half a formula means nothing. Deleting
`MeatTopping` from the Pizza ontology removes the whole definition of `VegetarianPizza`, which
is "a pizza with no meat topping and no fish topping", and leaves `HamTopping` without a parent.
The proposal lists every statement that goes, so this is visible before anything is accepted.

### Deciding

`proposal show ID` prints what the proposal takes out and puts in, and whether it can still be
accepted. `proposal accept ID` and `proposal reject ID` decide. Either way one line is added to
the change log, `history/changes.jsonl`: the time, the proposal, the decision, who decided, and
for an accepted proposal the fingerprint of the ontology before and after.

Accepting (`proposals/decide.py`, `ontology/changes.py`) does this:

1. **Checks that the proposal still fits.** Every block in `based_on` is fetched again and must
   still have the version the proposal names. If the ontology has changed underneath it, the
   proposal is refused and has to be made again from what the block says now. The change is also
   tried once more on a copy.
2. **Writes the change.** Added statements go to the overlay, `<name>.accepted.ttl`. Removed
   statements go onto the removed list, `<name>.removed.json`, each entry stamped with the id of
   the proposal. A statement that itself came from the overlay is simply deleted there. The
   original file is not touched.
3. **Reads the ontology back.** The files are loaded again and compared with what was intended.
   If they differ, both files are put back as they were and the proposal stays undecided.

The ontology now has a new fingerprint, new records and new Python classes. A running endpoint
keeps the old statements until `endpoint up` is run again.

### How a removal is stored

The removed list does not store a selector. A query or a line range may select something
different tomorrow, and a removal must mean the same thing every time the ontology is loaded.
So when a proposal is made, the block is resolved into exact entries of three kinds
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
no longer contains that statement. Entries are applied in the order they were accepted.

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
| Does a model say what it changed? | No. It hands back the whole rewritten block; the tool compares. | A model is good at rewriting text and poor at producing exact edit lists. Comparing unit by unit gives the smallest change, whatever the layout of the rewrite. |
| What does a proposal store? | The exact entries to remove and the exact Turtle to add. | What is reviewed is what is written. Nothing is worked out again at the moment of accepting. |
| When is a proposal out of date? | When a block it was based on has a different version. | Proposals about different parts of an ontology do not block each other; two about the same part cannot both be applied blindly. |
| Deleting a thing that is still used? | Refused, unless cascade is asked for. | A deletion should never leave references to something that no longer exists. |

## 9. Commands

Blocks (`cli_block.py`):

```
semantic-agent block get NAME --about CLASS          everything about one thing
semantic-agent block get NAME --mentions CLASS       what refers to it
semantic-agent block get NAME --lines 480-512        a span of the source file
semantic-agent block get NAME --query "CONSTRUCT …"  the result of a query
semantic-agent block combine ID ID …                 join blocks into one
semantic-agent block show ID                         print a block and its record
semantic-agent block list [--ontology NAME] [--about IRI]
semantic-agent block refresh ID                      fetch it again; add a version if it changed
semantic-agent block verify ID [--by NAME]           keep a version in long-term memory
semantic-agent block unverify ID                     take it out again
```

`block get` prints the block and saves its record. A thing can be named by its IRI, the last part
of its IRI, or a label. `block show` prints what is stored without reading the ontology.

Proposals (`cli_proposal.py`):

```
semantic-agent propose add NAME FILE                 put the statements in FILE into an ontology
semantic-agent propose remove BLOCK [--cascade]      take the statements of a block out
semantic-agent propose replace BLOCK FILE            replace a block by the rewritten Turtle in FILE
semantic-agent proposal list [--status …] [--ontology NAME]
semantic-agent proposal show ID                      what it would change; can it be accepted?
semantic-agent proposal accept ID                    carry the change out
semantic-agent proposal reject ID [--reason …]       turn it down
semantic-agent proposal history                      print the change log
```

FILE is a Turtle file, or `-` to read standard input. BLOCK is a block id, or `id@version` to
say which version a rewrite was made from; without a version the latest is meant. The `propose`
commands print the proposal and change nothing. Only `proposal accept` changes an ontology.

A complete rewrite, on the Pizza ontology:

```
semantic-agent block get pizza --about Margherita          # prints block b-0d0162bffa as Turtle
#   ... save the Turtle as margherita.ttl and edit it ...
semantic-agent propose replace b-0d0162bffa margherita.ttl # prints proposal p-…: what goes, what comes
semantic-agent proposal accept p-…
```

Agents use the same operations as tools (`tools/block_tools.py`, `tools/proposal_tools.py`):
`get_block_about`, `get_block_mentions`, `get_block_lines`, `get_block_query`, `combine_blocks`,
`show_block`, `list_blocks`, `propose_add`, `propose_remove`, `propose_replace`,
`show_proposal` and `list_proposals`. Each returns the same text the command prints. A tool
writes the calling agent into the record it creates. There is deliberately no tool that accepts
or rejects a proposal. Any tool can be tried by hand:

```
semantic-agent tool run get_block_about --args '{"ontology": "pizza", "entity": "Margherita"}'
```

## 10. Limits

- **Lines in XML files.** A span of an RDF/XML file is XML, which is harder for a model to
  rewrite than Turtle. `entity` blocks are the better choice there.
- **Lines in OWL-only formats.** Files in OWL/XML, functional or Manchester syntax cannot be read
  in parts, so their `lines` blocks are plain text only.
- **Layout is not kept.** A block shown as Turtle is rebuilt from statements; the comments and
  ordering of the source file appear only in `lines` blocks.
- **A block is not a guarantee of meaning.** The checks in section 7 are structural. Whether a
  rewritten class still means the right thing is for the reviewer, and later a reasoner, to judge.
- **Consequences are shown as statements.** A proposal lists the statements that go and come. It
  does not yet summarise them ("three classes lose their parent"); the reviewer reads the list.
- **Notes on statements count as mentions.** OWL can attach a note to a single statement
  (`owl:Axiom`). Such a note about a thing's own statement is found as a mention of the thing,
  so deleting the thing needs `--cascade`.
- **Undo is not part of this design.** The change log records what happened; reverting an
  accepted change is a later addition. (Deleting the overlay and the removed list undoes
  everything at once.)

## 11. Build order

1. Blocks: selectors, the record, the store, and the `block` commands. Read-only. **Built.**
2. Removal: the removed list, applied when an ontology is loaded. **Built.**
3. Proposals: add, remove and replace, with the checks, `accept` / `reject`, and the change
   log. **Built.**
4. Agent tools that get blocks and make proposals. **Built.**
