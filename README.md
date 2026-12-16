# Semantic Agent

**Semantic Agent** (`semantic-agent`) is a framework for agents that work on OWL, RDFS and SKOS
ontologies: several specialist agents share one toolbox, query a SPARQL endpoint the tool starts
itself, and hand work to each other through reviewable artifacts.

Documents are in `docs/`. They are working documents kept on the author's machine, and are not
part of the repository yet:

| Document | Holds |
|---|---|
| [docs/STATUS.md](docs/STATUS.md) | where the project stands: what is built, proven, and waiting |
| [docs/FEATURES.md](docs/FEATURES.md) | every feature, with its commands |
| [docs/ROADMAP.md](docs/ROADMAP.md) | what comes next, stage by stage |
| [docs/design/semantic-agent-v0.4-design.md](docs/design/semantic-agent-v0.4-design.md) | the framework design |
| [docs/design/semantic-agent-blocks-design.md](docs/design/semantic-agent-blocks-design.md) | blocks and proposals: how ontologies are changed |
| [docs/design/semantic-agent-agents-design.md](docs/design/semantic-agent-agents-design.md) | agents, what a model is told, and the two memories |
| [docs/design/semantic-agent-project-design.md](docs/design/semantic-agent-project-design.md) | the project folder, the hidden workspace that holds a project's state, and the system workspace; partly built |
| [docs/design/semantic-agent-chatgpt-login.md](docs/design/semantic-agent-chatgpt-login.md) | signing in with ChatGPT and using your plan from the terminal |

What works today:

- make a folder a project, take ontology files into it, and check it (`init`, `add`, `status`,
  `check`); settings for all your work (`config`);
- read OWL 1 and OWL 2 ontologies in every common file format (`inspect`);
- build a Python class, with a JSON Schema, for every ontology class (`schema`);
- write an ontology and its accepted changes as one OWL file (`export`);
- take, keep and list blocks, the recorded pieces of an ontology (`block`);
- propose a change (add, remove or replace statements), review it, and accept or reject it
  (`propose`, `proposal`);
- start a SPARQL endpoint and load the ontologies into it (`endpoint up`);
- verify a block, which keeps it in the endpoint as long-term memory, and query that memory
  (`block verify`, `memory`);
- run any of the tools that agents will use, by hand (`tool`);
- chat with your ontologies inside Claude Code (`mcp`);
- run an agent on a goal with Claude, a ChatGPT plan, or an OpenAI-protocol server such as
  vLLM, and read the record of every run (`agent`, `run`);
- talk with an assistant about your ontologies in the terminal, and watch its words and its
  tool calls as they happen (`chat`);
- use your ChatGPT plan as the model, after signing in (`chatgpt login`);
- use the `claude` program (Claude Code) or the `codex` program as the model, if you have
  one installed and signed in.

Not built yet: matching two ontologies, querying a database through an ontology, and the
agents that will do them; snapshots of a project and taking in a new version of an ontology
file; a mode that answers one question without a chat.

## Set up

The project is managed with [uv](https://docs.astral.sh/uv/). Install it and the development
tools into a local `.venv`:

```bash
uv sync
```

## Run

```bash
uv run semantic-agent --version
uv run semantic-agent --help
```

**A project is a folder of yours.** Keep your ontology files, data and documents in it as you
like. Make it a project once, from inside it:

```bash
cd my-project
uv run semantic-agent init
uv run semantic-agent add ontologies/people.ttl      # take an ontology file of yours into the project
uv run semantic-agent status
```

`init` creates one hidden folder, `.semantic-space/`, the project's *workspace*. Everything
Semantic Agent records about the project goes there, so your files and the tool's are never
mixed, and the folder holds the state of the project: move or copy `my-project`, and it comes
along. `init` also writes the settings for all your work where they are missing, in
`~/.semantic-agent/` (see [Settings](#settings)), and says each file it wrote. It never
replaces one of them.

| In `my-project/` | Holds |
|---|---|
| your files | ontologies, data, documents; arranged as you like, never modified |
| `assistant/` | where the assistant puts a new file when you name no place: reports, notes, small tables. Made when it first writes one there |
| `.semantic-space/config.toml` | the *manifest*: which ontologies and endpoints, and settings that differ for this project |
| `.semantic-space/models.toml` | the models of this project |
| `.semantic-space/ontologies/NAME/` | the tool's own copy of each ontology file, and the changes accepted since |
| `.semantic-space/alignments/` | alignments: pairs between two ontologies, one file each |
| `.semantic-space/removed/NAME/` | what the tool kept of an ontology that you took out with `remove` |
| `.semantic-space/state.json` | where each ontology stands; compared with the files whenever a command starts |
| `.semantic-space/blocks/`, `proposals/`, `history/`, `runs/` | blocks, proposals, the log of decisions, agent runs and chats |
| `.semantic-space/replaced/` | the earlier content of each file the assistant changed |
| `.semantic-space/cache/` | the endpoint's store, logs; can be deleted, and is left out of version control |

**`add` takes a copy.** `add FILE` copies your ontology file into the workspace and writes its
table into the manifest; `--name NAME` chooses what the ontology is called (otherwise the name
is made from the file's name). From then on the tool works from its copy: your file is only
read, never written to, and you can edit, move or delete it without changing the project.

```toml
# my-project/.semantic-space/config.toml, as "add" writes it
[ontologies.people]
source = "ontologies/people.ttl"     # where it came from; relative to the project folder
```

**`remove` takes an ontology out again, and deletes nothing.** `remove NAME` takes the
ontology out of the manifest. What the tool kept of it, its copy and the changes accepted on
it, is moved to `.semantic-space/removed/NAME/`; your own file is not touched. Blocks,
proposals and alignments that name the ontology stay, as records of what was done; an open proposal of it can
no longer be accepted. The ontology also leaves the endpoint: at once if it is running,
otherwise at its next `endpoint up`, which then prints `dropped people: no longer an ontology
of the project`. The name is free again, so the file can be added anew.

```bash
uv run semantic-agent remove people
```

```
Removed ontology 'people' from the project.
  kept:      .semantic-space/removed/people  (the tool's copy, and 2 accepted change(s))
  your file: ontologies/people.ttl  (not touched)
  3 block(s) and 1 proposal(s) that name 'people' stay in the project, as records.
```

**The state is watched.** Whenever a command starts, it compares the ontology's files with what
was recorded after the last change. If a file was edited by hand, or a change was interrupted,
it prints a warning before doing its work. Steps that change the state (accepting or rejecting
a proposal, verifying a block, adding or removing an ontology, saving settings) hold a lock, so a chat and
a command in another terminal cannot write over each other.

```bash
uv run semantic-agent check
```

`check` looks closer. For each ontology it carries every accepted proposal out again in memory,
starting from the tool's copy, and compares the result with the two change files on disk and
with `state.json`. It prints what it finds, exits with status 1 if something differs, and
changes nothing. It also lists every copy that a sync program such as Syncthing left among the
project's files (`p-….sync-conflict-….json`), with the file to compare it with: the tool does
not read such a copy, but it may hold a change that the file beside it lacks.

`init` refuses to replace an existing manifest unless `--force` is given. `status` validates the
manifest, lists the declared ontologies and endpoints, and exits with status 1 if the manifest
is invalid or an ontology file is missing.

**Commands find the project.** A command looks for `.semantic-space/` in the folder you are in
and then in each folder above it, as `git` does, so it works from anywhere inside a project. To
work on a project from elsewhere, name its folder with `--project FOLDER`. The
examples below are run inside the project.

List the classes and properties found in a declared ontology (no endpoint needed):

```bash
uv run semantic-agent inspect people
```

List the ontologies of the project, find a thing by words in its names and labels, see what an
ontology holds about one thing, and draw the class hierarchy:

```bash
uv run semantic-agent ontologies
uv run semantic-agent search people author
uv run semantic-agent describe people Author
uv run semantic-agent tree people
```

`search` finds things by the words of their names and labels. A name is taken apart into
words: `ConferenceMember` gives `conference` and `member`, and `E22_Human-Made_Object` gives
`e22`, `human`, `made` and `object`. So the order of the words, and the way they are written,
do not matter. Every thing that shares at least one word with what you type is listed, the
best first, with a score from 0 to 1 in front:

```
0.63  class  E22_Human-Made_Object  <http://www.cidoc-crm.org/cidoc-crm/E22_Human-Made_Object>  labels: ...
0.31  property  P19i_was_made_for  <http://www.cidoc-crm.org/cidoc-crm/P19i_was_made_for>  labels: ...
0.28  class  E19_Physical_Object  <http://www.cidoc-crm.org/cidoc-crm/E19_Physical_Object>  labels: ...
```

Those are the first lines of `search crm made object` for CIDOC-CRM. The score is the weight of the
words that are shared, divided by the weight of all words of the two together; a word that is
rare in the ontology weighs more than a common one. `1.00` stands only where the words are
the same. The beginning of a word counts at half (`produc` finds `Production` with `0.50`);
letters from the middle of a word (`duct`) find nothing. A thing has the score of its best
name or label. `--limit` says how many things are listed, 20 unless you say otherwise.

For a class, `describe` says where it stands in the hierarchy: what it is a `subclass of`,
its `ancestors` (every class above it, the nearest first), its `subclasses`, and how many
`descendants` it has. No reasoner is used. A class is a subclass of another where the file
says so (`rdfs:subClassOf`, or `skos:broader` for a SKOS concept), and where it is defined as
exactly that class and something more: `CheesyPizza equivalentTo Pizza and (hasTopping some
CheeseTopping)` makes CheesyPizza a subclass of Pizza, and so does `subClassOf` in the place
of `equivalentTo`. `tree` draws the same hierarchy.

`describe` writes a thing in one of three sizes, and says everything unless told otherwise:

```bash
uv run semantic-agent describe people Author --size line
uv run semantic-agent describe people Author --size paragraph
uv run semantic-agent describe people Author --size full
```

A `line` is one line: the sort of thing, its name, one label, and what it is a subclass of.
For a property it has what it is a subproperty of, its domain and its range; for an
individual, its types:

```
class E22_Human-Made_Object "E22 Human-Made Object": subclass of E19_Physical_Object, E24_Physical_Human-Made_Thing
object property P108_has_produced "P108 has produced": subproperty of P31_has_modified, P92_brought_into_existence; domain E12_Production; range E24_Physical_Human-Made_Thing
```

A `paragraph` is a few lines: the IRI, one label, the direct superclasses, up to ten of the
`indirect superclasses` above them, the beginning of the definition (at most 200
characters), the formulas, and up to three `siblings` (the other subclasses of its
superclasses):

```
class E22_Human-Made_Object  <http://www.cidoc-crm.org/cidoc-crm/E22_Human-Made_Object>
  label: E22 Human-Made Object
  subclass of: E19_Physical_Object, E24_Physical_Human-Made_Thing
  indirect superclasses: E18_Physical_Thing, E71_Human-Made_Thing, E70_Thing, E72_Legal_Object, E77_Persistent_Item, E1_CRM_Entity
  definition: This class comprises all persistent physical objects of any size that are purposely created by human activity and have physical boundaries that separate them completely in an objective way from other ...
  siblings: E20_Biological_Object, E25_Human-Made_Feature, E78_Curated_Holding
```

The one label is the English one if there is one, and of several English ones the first by
the alphabet. Below a `full` description stand the blocks that were written about the thing.

**Names that are ids.** A thesaurus often names its concepts by ids, such as `_8bca4bf1` or
`7219`. A list of such names cannot be read, so the label stands beside a name wherever the
two share no word:

```
_a1 "Chronologie"
  _b2 "Bronze age"
  _c3 "Eisenzeit"
```

```
class _b2 "Bronze age": subclass of _a1 "Chronologie"
class _b2 "Bronze age": 1.00 7002 "Bronze age" (easy), 0.56 7003 "Late Bronze age"
```

This holds in every list: `tree`, the lists of `describe` and `inspect`, the candidates of
matching, and the pairs of `alignment show`. A name that shares a word with its label, such
as `E22_Human-Made_Object` or `Margherita`, stands alone as before.

Show the JSON Schema of the Python class that is generated for one ontology class:

```bash
uv run semantic-agent schema people Author
```

Start the project's SPARQL endpoint, query it, and stop it:

```bash
uv run semantic-agent endpoint up
curl -H 'Accept: application/sparql-results+json' \
     --data-urlencode 'query=SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }' \
     http://127.0.0.1:7878/query
uv run semantic-agent endpoint status
uv run semantic-agent endpoint down
```

`endpoint up` also loads every ontology declared in the manifest, each into its own named graph
`urn:semantic-agent:ontology:<name>`, replacing what an earlier run loaded there:

```toml
[ontologies.people]
source = "ontologies/people.ttl"
```

## Supported ontology files

OWL 1 and OWL 2 ontologies, RDFS schemas and SKOS vocabularies, in any of these formats:

| Format | Usual file ending | How it is read |
|---|---|---|
| RDF/XML | `.owl`, `.rdf` | directly |
| Turtle | `.ttl` | directly |
| N-Triples | `.nt` | directly |
| JSON-LD | `.jsonld` | directly |
| OWL/XML | `.owx`, `.owl` | converted to N-Triples first |
| Functional syntax | `.ofn` | converted to N-Triples first |
| Manchester syntax | `.omn` | converted to N-Triples first |
| OBO | `.obo` | converted to N-Triples first |

A file ending in `.owl` or `.xml` is checked by its contents, so it may be in any of these
formats (Turtle saved as `.owl` works too). Imported ontologies (`owl:imports`) are listed by `inspect` but not loaded.

## Accepted changes

Semantic Agent never modifies an ontology file. Changes that have been accepted are kept in two
files in the project's workspace, in a folder named after the ontology:

| File | Holds |
|---|---|
| `ontologies/people.owl` | your file; only read |
| `.semantic-space/ontologies/people/base.owl` | the tool's copy of it, as it was when added; never modified |
| `.semantic-space/ontologies/people/accepted.ttl` | the *overlay*: statements that were added, as Turtle |
| `.semantic-space/ontologies/people/removed.json` | the *removed list*: statements that were taken out |

Every command reads the ontology as the copy, minus the removed list, plus the overlay, and
the fingerprint shown by `inspect` covers all three files. Deleting the two extra files undoes
every change.

The two files are written when a proposal is accepted (see *Changing an ontology* below). Both
are plain text and can be read, compared and kept under version control.

## Blocks

A block is a recorded piece of an ontology: something small enough to read, cite and rewrite.
Take one in any of four ways:

```bash
uv run semantic-agent block get people --about Author
uv run semantic-agent block get people --mentions Author
uv run semantic-agent block get people --lines 12-20
uv run semantic-agent block get people --query "SELECT ..."
```

`--about` gives everything the ontology says about one thing, `--mentions` the statements
elsewhere that refer to it, `--lines` a span of the ontology's file, and `--query` the result of
a SPARQL query. Each block is printed and kept as a file in `.semantic-space/blocks/`, with an id
such as `b-0d0162bffa`. The same request always gives the same id.

```bash
uv run semantic-agent block list
uv run semantic-agent block show b-0d0162bffa
uv run semantic-agent block refresh b-0d0162bffa
uv run semantic-agent block combine b-0d0162bffa b-1843dad7b1
```

`refresh` fetches a block again; if the ontology now says something different, the new content is
added as a new version and the old one is kept. A new version is also kept when the content
reads the same but the block can no longer be rewritten, because the ontology no longer makes
all of its statements. These commands only read the ontology. Keep
`.semantic-space/` under version control together with the project; its cache is left out.

A block can also be *written* instead of taken. A written block holds what no ontology says: a
lesson from working with it, a fact about the field, a preference of yours.

```bash
uv run semantic-agent block write --ontology people --about Author \
    --text "Anonymous works are recorded under Person, not Author." \
    --based-on b-0d0162bffa
uv run semantic-agent block revise b-7c1e22a0b4 --text "..."
```

Give `--text` for plain words or `--statements FILE` for facts as Turtle. `--about` says which
things the block is about, and that is how it is found again: `describe_entity` and
`get_block_about` end with a list of what was written about the thing. `--based-on` names the
blocks it rests on. A written block cannot be refreshed; `revise` gives it a new version and
keeps the old one. Agents write blocks with the `write_block` tool. Like every block, a written
one is working material until you verify it (see *Memory*).

## Changing an ontology

Nothing changes an ontology directly. A change is first a *proposal*, which says exactly which
statements would be taken out and which would be put in. You read it, then accept or reject it.
There are three ways to make one:

```bash
uv run semantic-agent propose add people new-classes.ttl
uv run semantic-agent propose remove b-0d0162bffa
uv run semantic-agent propose replace b-0d0162bffa author.ttl
```

- `propose add` puts the statements of a Turtle file into the ontology. The ontology's prefixes
  may be used without declaring them.
- `propose remove` takes the statements of a block out. If the block holds everything about one
  thing, the thing is deleted; that is refused while other statements still refer to it, unless
  you add `--cascade`, which removes those statements as well.
- `propose replace` replaces a block by a rewritten version of it. Take a block with
  `block get`, save and edit its Turtle, and hand the file back. Only the difference becomes the
  proposal. This is the way a language model edits an ontology.

Each command prints the proposal and changes nothing. Then:

```bash
uv run semantic-agent proposal list
uv run semantic-agent proposal show p-3f9a1c0b72
uv run semantic-agent proposal accept p-3f9a1c0b72
uv run semantic-agent proposal reject p-3f9a1c0b72 --reason "not needed"
uv run semantic-agent proposal history
```

`accept` writes the change to the overlay and the removed list, loads the ontology again, and
checks that it reads back as intended; the original file is not modified. A proposal can only be
accepted while the ontology still says what the proposal was made from. If something else changed
the same block in the meantime, it is refused and has to be made again. An addition is refused
too if the ontology has come to say part of it (the message names what is already there, so
you see what is left to propose), or if it refers to a thing that another proposal has deleted
since. `proposal show` says so before you try. Every decision is added to
`.semantic-space/history/changes.jsonl`, and is recorded whole or not at all: if a file cannot
be written, the others are put back and the proposal is still open. Proposals are kept in
`.semantic-space/proposals/`.

A running endpoint keeps the old statements until you run `endpoint up` again.

## Subsumption: what one class is to another

Four commands, for one ontology:

| Command | What it does | Asks a model |
|---|---|---|
| `subsumption judge NAME X Y` | says what the class X is to the class Y | only where the ontology does not state it |
| `subsumption candidates NAME` | lists the pairs in which the first class may be a subclass of the second, by their words | no |
| `subsumption propose NAME` | judges every candidate, and proposes each subclass statement that comes of it | yes, about every candidate |
| `subsumption superclasses NAME LABEL` | for a new concept, lists the classes that may be its superclasses, by the words of its label | no |

A fifth form asks about a concept the ontology does not have yet: `subsumption judge NAME
--new LABEL Y...` says what the new concept is to each class named. And the `placer` agent
puts these together: it finds where a new concept belongs and proposes to add it there
("Placing a new concept with an agent", below).

### What one class is to another

`subsumption judge` says what one class of an ontology is to another: subclass of it,
superclass of it, equivalent to it, or neither.

```bash
uv run semantic-agent subsumption judge people Author Person
uv run semantic-agent subsumption judge people Co_author Author
uv run semantic-agent subsumption judge people Co_author Author --model claude:claude-haiku-5-5 --effort high
```

```
class Author: subclass of Person  stated in the ontology
class Co_author: subclass of Author  sure  "A co-author is an author of a paper."  (j-3f9a1c0b72)
```

- **What the ontology states is answered from it,** with no model: a subclass statement, also
  through classes in between; two classes it declares equivalent; and two it declares
  disjoint, themselves or through their superclasses, which are neither.
- **Anything else is put to a model.** It is shown both classes in full and answers with one
  of the four, whether it is sure, and one sentence of reason. That sends the names, labels
  and definitions of the two classes to the model's service.
- **The answer is kept,** as every judgment is: asked again, nothing is sent. `--anew` asks
  again.
- **Which model, and how hard it thinks:** `--model` and `--effort`; else `judge_model` and
  `judge_effort` under `[agents]`; else the model of agents and its own level.
- **Nothing is proposed and nothing is changed.**

An assistant has it as the tool `judge_subsumption`, for up to ten pairs in a call. It is free
in every mode. The assistant cannot choose the model or the effort, and another chat program
that uses the tools through MCP is not offered it.

### Subclass statements an ontology may lack

An ontology often names a narrower class by adding a word to the name of a broader one:
"Early Bronze age" and "Bronze age". Where it does so and states no subclass relation between
the two, a statement may be missing. `subsumption candidates` lists such pairs, and asks no
model:

```bash
uv run semantic-agent subsumption candidates periods
uv run semantic-agent subsumption candidates periods --root Bronze_age
```

```
periods: 3 pairs in which the first class may be a subclass of the second, by their words
class Early_Bronze_age: Bronze_age
class Early_Bronze_age_I: Bronze_age, Early_Bronze_age
```

- **A pair is a candidate** where every word of a name or label of the second class is among
  the words of a name or label of the first, and that name of the first has more words.
- **A pair the ontology settles already is left out:** one class above the other, also
  through classes in between, or the two declared equivalent or disjoint.
- **A part of the ontology:** `--root CLASS` for a class and its descendants, `--block ID` for
  the classes a block is about. A pair belongs to a part where both its classes do.

`subsumption propose` puts every candidate to a model, as `subsumption judge` does, and makes
a proposal for each subclass statement that comes of it:

```bash
uv run semantic-agent subsumption propose periods
uv run semantic-agent subsumption propose periods --root Bronze_age --model claude:claude-haiku-5-5 --effort high
```

```
Judging with model 'claude' (claude-haiku-5-5, at Anthropic): at most 50 new judgments.
  1 of 3  class Early_Bronze_age: subclass of Bronze_age  sure  "An early Bronze age is a Bronze age."  (j-0a1b2c3d4e)
  2 of 3  class Early_Bronze_age_I: subclass of Bronze_age  sure  "It lies within the Bronze age."  (j-2b3c4d5e6f)
  3 of 3  class Early_Bronze_age_I: subclass of Early_Bronze_age  sure  "It is its first part."  (j-5f6a7b8c9d)
  1 of 2  p-3f9a1c0b72  class Early_Bronze_age: subclass of Bronze_age  (j-0a1b2c3d4e)
  2 of 2  p-8d2e4f6a1c  class Early_Bronze_age_I: subclass of Early_Bronze_age  (j-5f6a7b8c9d)
periods: 3 pairs judged, 0 answers were kept already; 3 subclass statements, 1 of them left out as following from others; 0 equivalent and 0 not sure, not proposed; 0 neither
2 proposals were made, each of one statement.
Nothing has been changed yet. See them with 'semantic-agent proposal list'; accept or reject each with 'semantic-agent proposal accept ID' or 'semantic-agent proposal reject ID'.
```

- **Each answer is shown as it comes,** in full and with its place among the pairs: what the
  first class is to the second, whether the model is sure, its sentence of reason, and the id
  of the judgment. So you see how far a long run is, and how the model reasons. An answer that
  was kept, for which nothing is sent, is marked `(kept already)`.
- **One proposal for each statement,** so that you accept the right ones and reject the wrong
  ones. Its note names the command, the judgment it rests on, and the model's sentence of
  reason. Nothing in the ontology changes until you accept one.
- **Each proposal is shown as it is made,** with its place among those to make: every one is
  tried on a copy of the ontology first, which takes a moment for a large ontology. The line
  of counts follows at the end.
- **Which answers become a statement:** "subclass" and "superclass", where the model is sure;
  the second is a statement in the other direction. A pair it judged equivalent, or was not
  sure of, is named in the result and not proposed.
- **A statement that follows from the others is left out.** Of `Early_Bronze_age_I` below
  `Early_Bronze_age` and below `Bronze_age`, only the first is proposed: the second follows
  once `Early_Bronze_age` is below `Bronze_age`.
- **The statement is written in the ontology's own vocabulary:** `skos:broader` between two
  SKOS concepts, `rdfs:subClassOf` between every other two classes.
- **A limit on what one call costs:** at most `max_judgments` new judgments (50 unless you set
  it under `[agents]`; `--max-judgments` for one call). A call that reaches the limit keeps
  its judgments and proposes nothing yet: run it again to go on. Only when every candidate is
  judged can a statement that follows from the others be left out.
- **Run again, it proposes nothing twice.** A statement that an earlier proposal holds, one
  that still waits or one that you rejected, is not proposed again; the result names it. A
  statement you accepted is in the ontology, and its pair is no candidate any more.
- **Which model, and how hard it thinks:** as for `subsumption judge`. `--anew` asks the model
  again about every candidate, which has to fit into the one call.

An assistant has the two as the tools `find_subsumption_candidates` and
`propose_subsumptions`, both free in every mode. It cannot choose the model, the effort or
the limit of `propose_subsumptions`, and another chat program that uses the tools through MCP
is offered `find_subsumption_candidates` only.

### Where a new concept may belong

A new concept is one the ontology does not have yet. `subsumption superclasses` lists the
classes that may be its superclasses, from its label alone. It asks no model and keeps
nothing:

```bash
uv run semantic-agent subsumption superclasses periods Early Copper Age
uv run semantic-agent subsumption superclasses periods "Early Copper Age" --also "Frühe Kupferzeit"
uv run semantic-agent subsumption superclasses periods Early Copper Age --root Copper_age --limit 5
```

```
periods: 9 candidate superclasses for "Early Copper Age", by its words
0.75  class Copper_age  shares words itself; 2 subclasses share words: Late_Copper_age, Middle_Copper_age
0.53  class Early_Bronze_age  shares words itself
0.41  class Bronze_age  shares words itself; 1 subclass shares words: Early_Bronze_age
0.36  class Period  3 subclasses share words: Copper_age, Bronze_age, Stone_age
...
```

- **The siblings speak for their superclass.** A new concept seldom shares words with its
  superclass, and often with the classes that will be its siblings. So a class counts by the
  score of its own names and labels, plus half the score of each of its direct subclasses
  that shares words with the label. `Period` above shares no word with "Early Copper Age",
  and is a candidate through three of its subclasses.
- **The number in front orders the list.** It is a sum, so it can be above 1.
- **A line says why a class is a candidate,** and names the subclasses that share words:
  they are what to look at next, as siblings of the new concept or as classes that belong
  below it.
- **The label** is typed with or without quotation marks; `--also` gives another label of the
  same concept, such as a translation, up to four times.
- **How many, and where:** ten candidates unless `--limit` says otherwise, up to fifty; the
  whole ontology, or a part of it with `--root CLASS` or `--block ID`.
- **Words find about half of all superclasses.** Tried on nine vocabularies with 5,488
  classes, each hidden in turn and looked for by its labels, a real superclass stood first
  for 26% and among the first five for 44%; for about half, no class above them shares a
  word with them or with a sibling. Where no candidate fits, walk down the hierarchy with
  `tree` and `describe`.

An assistant has it as the tool `find_candidate_superclasses`, free in every mode, and so has
another chat program through MCP.

### What a new concept is to a class

`subsumption judge` with `--new` holds a new concept against classes of the ontology, and
asks a model about each:

```bash
uv run semantic-agent subsumption judge periods --new "Early Copper Age" Copper_age Bronze_age
uv run semantic-agent subsumption judge periods --new "Early Copper Age" --definition "The first part of the Copper Age." Copper_age
```

```
Judging with model 'claude' (claude-opus-5-5, at Anthropic): 2 questions.
periods: 2 questions answered; 0 answers were kept already
new concept "Early Copper Age": subclass of Copper_age  sure  "It is a part of the Copper Age."  (j-3f9a1c0b72)
new concept "Early Copper Age": neither subclass nor superclass of Bronze_age  sure  "It is another age."  (j-81c2a0d4e6)
```

- **The four answers, for a new concept:** subclass of the class (the class is a superclass of
  the concept); superclass of it (the class belongs below the concept); equivalent to it (the
  ontology has the concept already); or neither.
- **Each class is one request to the model,** which is shown the label and the definition of
  the concept and the class in full. One to five classes in a call. The answers are kept.
- `--model`, `--effort` and `--anew` are those of `subsumption judge` for two classes.

An assistant and the `placer` have it as the tool `judge_new_concept`: a second opinion, for a
class they have read and cannot decide. They say what their doubt is, and a run has 20 such
questions unless you set `max_questions` under `[agents]`. They cannot choose the model or the
effort, and another chat program through MCP is not offered the tool.

### Placing a new concept with an agent

The `placer` is an agent: a language model that finds where a new concept belongs in an
ontology and proposes to add it there, with the tools above as its help.

```bash
uv run semantic-agent agent run placer "Place 'Early Copper Age' in periods. Definition: the first part of the Copper Age."
uv run semantic-agent proposal list
uv run semantic-agent proposal show p-3f9a1c0b72
```

- **The goal names the ontology and the concept:** its label, and its definition if it has
  one. If it names an IRI for the new class, the placer uses it; if not, it takes the
  namespace of the superclass and the label with underscores.
- **It first looks whether the ontology has the concept already.** If a class means the same,
  it proposes nothing and names that class.
- **It asks for candidate superclasses** (`find_candidate_superclasses`), reads the classes
  (`describe_entity`), and where the words find nothing walks down the hierarchy
  (`class_tree`). It is told to judge by meaning, and to go as far down as is true: to the
  most specific class of which every instance of the concept is an instance.
- **For a class it cannot decide** it may ask for a second opinion (`judge_new_concept`,
  above). The answer is advice: the placer decides. After a run the program prints what it
  counted, such as `Second opinions: 2 of 20 questions asked.`
- **It makes one proposal,** with `propose_add`: the new class, its label, its definition, and
  one statement for each superclass, written as the ontology writes its own classes
  (`skos:Concept` and `skos:broader` in a SKOS vocabulary, `owl:Class` and `rdfs:subClassOf`
  otherwise). Nothing changes until you accept it.
- **It changes no class that exists.** Classes that may belong below the new concept are
  named in its result, and not moved.
- **Its result** names the proposal, the superclasses, the classes that may belong below, or
  the class that is there already, and says in a summary what it was not sure of. The
  program accepts the result only if the proposal was made in the run, adds one new class,
  puts it below each superclass named, and states nothing about a class the ontology has.
- A run has the limits of every agent, 24 steps and 600 seconds unless `--max-steps` and
  `--max-seconds` or the manifest say otherwise.

## Alignments

An alignment is a record of pairs between two ontologies of a project: which thing of the
first answers to which thing of the second. It is kept like a block or a proposal, as one
file in `.semantic-space/alignments/`, and every pair in it waits for your yes or no.
Keeping an alignment changes nothing in either ontology.

```bash
uv run semantic-agent alignment save cmt conference \
    Author=Author Paper=Contribution:narrower Document=Paper:broader
uv run semantic-agent alignment list
uv run semantic-agent alignment show a-3f9a1c0b72
uv run semantic-agent alignment show a-3f9a1c0b72 --full
```

A pair is written as two names with `=` between them: a thing of the first ontology, then a
thing of the second. A name is the last part of a thing's IRI, a label, or the IRI itself. A
word after the pair says that the first is not the same as the second:
`Paper=Contribution:narrower` says that every Paper is a Contribution, and `:broader` the
other way round. If one pair is not good (a name that is no thing, a class paired with a
property, the same pair twice), nothing is kept and the message names the pair.

```
Alignment a-3f9a1c0b72: cmt -> conference
  made by hand by Ann, 2026-12-10 14:02
  cmt at fingerprint 95bf3d7488ce; conference at da892f6577cc

  1  Author   = Author        1.00  proposed  by hand
  2  Paper    < Contribution  1.00  proposed  by hand
  3  Document > Paper         1.00  proposed  by hand
```

Each pair says how it was found, and its confidence is set by the program from that: a pair
you write by hand has 1.00. An alignment records the fingerprint each ontology had when it
was made; if one has changed since, `alignment show` says so, and marks a pair whose thing
is no longer there. `--full` adds each pair's two IRIs, its reason and what it rests on.

**Adding to it later.** A large alignment need not be made in one go. `alignment add` puts
further pairs into one that is there, written as for `alignment save`:

```bash
uv run semantic-agent alignment add a-3f9a1c0b72 Review=Report Bid=Offer:narrower
```

The alignment keeps its id, and every pair its number: new ones come at the end. A pair whose
two things are there already is passed over and named. If one pair is not good, none of that
call is added; what was added before stays. If one of the two ontologies has changed since the
alignment was made, nothing can be added to it.

The assistant has this as the tool `add_pairs`, for an alignment it made itself.

**Taking pairs out.** `alignment remove` takes out pairs that were a slip, each named by its
number in `alignment show` or by its two things:

```bash
uv run semantic-agent alignment remove a-3f9a1c0b72 2
uv run semantic-agent alignment remove a-3f9a1c0b72 Review=Report Document=Paper
```

The answer names what was taken out, and the pairs after it move up, so their numbers change.
The alignment remembers what was removed (`alignment show ID --full` lists it), so that
matching again does not bring it back; adding the pair by name does. Only a pair that is still
proposed can be removed. If one pair cannot be removed, none is. The assistant has this as the
tool `remove_pairs`, for an alignment it made itself.

An alignment keeps at least one pair. To take a whole one away, delete it:

```bash
uv run semantic-agent alignment delete a-3f9a1c0b72
```

You are asked first, since it cannot be brought back. The two ontologies are not touched. Only
you can do this, in a terminal: no assistant can, and it is not run inside a chat.

An assistant has the same three as tools: `save_alignment`, `list_alignments` and
`show_alignment`. A pair it keeps is marked as found by an agent, and waits for you like
any other.

### Finding pairs by words

Two commands find pairs for you, with no model. The first shows, for each class and property
of one ontology, the things of the other that share words with it:

```bash
uv run semantic-agent alignment candidates cmt conference
uv run semantic-agent alignment candidates cmt conference ConferenceMember
uv run semantic-agent alignment candidates cmt conference --limit 3
```

```
cmt -> conference: 13 classes and properties; 11 have candidates, 5 of them easy; 2 have none
class Author: 1.00 Author (easy), 0.50 Regular_author
class ConferenceMember: 0.43 Conference, 0.39 Committee_member, 0.28 Conference_participant
class Document: 1.00 Contribution, 1.00 Written_document
class Bid: no candidate
data property hasName: 1.00 has_name (easy), 0.30 has_email
```

- A class gets classes as candidates, and a property gets properties, of any kind.
  Individuals get none.
- The number in front of a candidate is the score of `search`: `1.00` means the same words.
  A thing gets its five best candidates, whatever their score; `--limit` changes the five.
- A pair is **easy** when the two have the same words and neither has a rival: no other
  candidate of the thing has the same words, and no other thing of the first ontology has the
  same words as that partner. `Document` above is not easy: two classes carry its name.
- With a thing after the two ontologies you get its candidates alone, one on a line, as
  `search` writes them.
- A thing that both ontologies have, with the same address, is one thing and no pair: a
  term of a vocabulary both use, such as `skos:Concept`, which a thesaurus declares in its
  own file. It gets no candidates, its line says `the same thing in both ontologies`, the
  first line counts it apart, and `alignment match` never keeps it.
- Nothing is kept: the candidates are worked out anew each time.

The second command matches the two ontologies by words alone and keeps the easy pairs, and
nothing else, as an alignment:

```bash
uv run semantic-agent alignment match cmt conference --method words
```

```
Kept alignment a-df59bcc047: cmt -> conference, 5 pairs, each proposed. See it with 'semantic-agent alignment show a-df59bcc047'
```

Each of its pairs says the same, was found `by equal names`, and has the confidence 0.90; an
SSSOM table gives `semapv:LexicalMatching` as its justification. The other way,
`--method judgments`, asks a model and is described further down. `--by NAME` says under whose
name the alignment is made. In a chat
both commands are typed after `/`, as every command is: `/alignment match cmt conference
--method words`. An assistant has them as the tools `find_candidates` and `match_ontologies`.

**A part of an ontology.** Two large ontologies are matched a part at a time. Both commands
take a part of the first ontology and a part of the second, each named in one of three ways:

```bash
uv run semantic-agent alignment candidates cmt conference --source-root Person
uv run semantic-agent alignment candidates cmt conference --source-root Person --target-root Person
uv run semantic-agent alignment candidates cmt conference --source-block b-8c8c3f041f
uv run semantic-agent alignment match cmt conference --method words \
    --source-root Document --target-root Written_document
```

| Option | The part is |
|---|---|
| `--source-root CLASS`, `--target-root CLASS` | that class and its descendants, with the properties that have one of them as domain or range |
| `--source-block ID`, `--target-block ID` | the classes and properties the block is about (see "Blocks": `block get`, `block combine`) |
| `--source-part NUMBER`, `--target-part NUMBER` | a part of the list that `alignment parts` gives, by its number (below) |
| none of them | the whole ontology, which is right for a small one |

The things of the part of the first ontology are looked for in the part of the second, and
rivals are counted within the parts: two classes of one name in two branches are rivals in
the whole, and not when you look in one branch. The first line says which parts the counts
are for:

```
cmt (Person and its descendants) -> conference: 5 classes and properties; 4 have candidates, 2 of them easy; 1 has none
```

An alignment that `alignment match` makes for a part records the part: `alignment list`
marks it with `(a part)`, `alignment show` has a line such as `of cmt only: Person and its
descendants`, and an exported SSSOM table says so in its description.

**Which parts are there?** `alignment parts` shows the whole job on one page. It cuts the
smaller of the two ontologies into numbered parts and says how much work is in each:

```bash
uv run semantic-agent alignment parts cmt conference
uv run semantic-agent alignment parts cmt conference --alignment a-3f9a1c0b72
```

```
'periods' is the smaller of the two, with 412 classes and properties; 'ages' has 980.
It is cut into 3 parts. Each row is one part of 'periods':
  easy  has a partner with the same letters in a label, and no rival
  open  has candidates, and someone has to judge them

  periods part  things  easy  open  mostly in these ages parts  what the periods part is
             1     118    20    98  2 (61%), 5 (12%), 1 (9%)    Iron_Age and its descendants
             2     198    31   167  1 (40%), 2 (22%), 3 (8%)    Period and 64 branches below it, Antiquity to Roman
             3      96    12    84  4 (75%), 1 (10%)            96 properties, after to within
           all     412    63   349

Where the candidates of the open ones lie: 'ages' is cut into parts too, with numbers of their own. Those named above are:
  ages part 1  Bronze_Age and its descendants
  ages part 2  Iron_Age and its descendants
  ...
```

- Every class and property is in exactly one part, and a part has at most 200. A class with
  50 or more classes in its branch is a part of its own, unless it is too large; smaller
  branches below the same class are gathered. Properties come last, by themselves.
- **Two kinds of numbers.** A row is a part of the ontology that was cut. The numbers under
  "mostly in these ages parts" are parts of the other one: they say where most candidates of the
  row's open things lie. Part 1 of the one and part 1 of the other have nothing to do with each
  other. Only the parts that a row names are explained below the list.
- A column `none` (no candidate) or `in both` (the same IRI in both ontologies) is there when it
  has something to say.
- With `--alignment ID` a column `pairs` says how many pairs that alignment has from each
  part, so you see what is done and what is not.

Then take one part by its number, with `--source-part` or `--target-part` on `alignment
candidates`, `alignment judge` and `alignment match`. The numbers stay the same as long as the
ontology does:

```bash
uv run semantic-agent alignment candidates periods ages --method letters --source-part 2
```

The assistant has the list as the tool `find_parts`.

**By letters.** Two names can mean the same and share no word: `Submycenean` and
`Submycenaean`, `Wrack` and `wreck`. With `--method letters` names are compared by how they
are written, every three letters in a row:

```bash
uv run semantic-agent alignment candidates periods ages --method letters
```

```
periods -> ages, by letters: 6 classes and properties; 4 with candidates, 1 of them easy; 1 without; 1 in both ontologies
class p2 "Copper Age": 1.00 Chalcolithic (other name "Copper Age"), 0.13 i1 "Iron Age" (other name "Coper Age")
class p4 "Submycenean": 0.64 Submycenaean
class p5 "Bronze Age": 1.00 b "Bronze_Age" (easy), 0.18 i1 "Iron Age"
```

- **Other names count too:** `skos:altLabel`, `skos:hiddenLabel`, and the synonyms that
  biomedical ontologies write. A candidate that was found by one says which. `search`,
  `describe` and the candidates by words read labels only.
- `1.00` means the same letters. An **easy** pair has them in a *label* of each, with no
  rival; another name never makes a pair easy.
- A thing gets its ten best candidates; names that are alike by chance are among them, with
  low scores.

**Agents choose for themselves.** The assistant and the `matcher` have both ways in their tool
`find_candidates`, as its argument `method`, and are told when each helps: words where both
ontologies use the same terms; letters where words find little, where the labels are in
different languages or spellings, or where there are synonyms. `alignment judge` and
`alignment match` work on the candidates by words.

### Asking a model about the candidates

`alignment judge` asks a language model, thing by thing, which candidate means the same. For
each class and property of the first ontology that has candidates, the model is shown the
thing and its candidates, each in a paragraph, and answers which one is the same, or none.

```bash
uv run semantic-agent alignment judge cmt conference
uv run semantic-agent alignment judge cmt conference Author
uv run semantic-agent alignment judge cmt conference --source-root Person --max-judgments 20
uv run semantic-agent alignment judge cmt conference --model small --effort low
```

```
Judging with model 'claude' (claude-opus-5-5, at Anthropic): at most 50 new judgments.
  1 of 3  class Author: = Regular_author  sure  "Both write papers."  (j-3f9a1c0b72)
  2 of 3  class Paper: = Paper  sure  "The same name and the same place."  (j-81c2a0d4e6)
  3 of 3  class Person: = Person  sure  "The top class of people in both."  (j-0b7d5a11c3)
cmt -> conference: 3 things judged, 3 with a partner, 0 with none; 1 had no candidate; 0 answers were kept already
```

- **Each answer is shown as it comes,** with its place among the things to judge, so that
  you see how far a long run is; the line of counts follows at the end. An answer that was
  kept, for which nothing is sent, is marked `(kept already)`. With one thing to judge, its
  line stands after the counts, without a place.
- A line has the candidate chosen with `=` (same), `<` (narrower) or `>` (broader), or
  `none`; whether the model is sure; its one sentence of reason; and the id of the judgment.
- **It sends the names, labels and definitions of those things to the model's service**, and
  says which model before anything is sent.
- **Every answer is kept**, as a record in `.semantic-space/judgments/`: the exact text that
  was asked, the model and its effort, the answer, the tokens. Asked again with the same model,
  effort and text, the kept answer is given and nothing is sent. `--anew` asks again.
- **One call makes at most 50 new judgments**, and says how many things it did not reach; a
  second call goes on from there. `--max-judgments N` changes the number for a call, and
  `max_judgments` under `[agents]` in the settings changes the usual one.
- **Which model judges:** the one named with `--model`; else the line `judge_model` under
  `[agents]`, for instance a cheaper model; else the model of agents.
- **How hard it thinks:** the level named with `--effort`, for this call; else the line
  `judge_effort` under `[agents]`; else the level of the model's own table. With `judge_effort
  = "high"` the same model can judge at a higher level than the one agents work at.
- A thing with no candidate is not asked about, and no alignment is kept: keep the pairs you
  want with `alignment save`.
- It takes a part of either ontology, as `alignment candidates` does.

An assistant has it as the tool `judge_candidates`. It is free in every mode, since a run
that nobody watches has nobody to ask, and the limit on new judgments is what guards the cost.
Another chat program that uses the tools through MCP is not offered it.

To ask about one pair that you name yourself, give the thing and `--with`:

```bash
semantic-agent alignment judge cmt conference Author --with Regular_author
semantic-agent alignment judge cmt conference Author --with Regular_author --with Contribution_writer
```

- `--with` once asks whether the two mean the same; up to five times asks which of them it is.
- The model is shown the thing and each candidate in full: every label, the whole definition
  and the place in the hierarchy.
- `--model`, `--effort` and `--anew` hold as above. `--limit`, `--max-judgments` and the
  options that name a part do not: the candidates are those you name.

An assistant has this as the tool `judge_pairs`: a second opinion on pairs it cannot decide by
itself. It asks at most ten questions in a call, and gives its doubt in a sentence with each.
The answer is advice: the assistant decides, and keeps its pairs itself. Which model judges and
how hard it thinks are yours to say, in the settings (`judge_model`, `judge_effort`) or with
the options of the command; the assistant cannot choose them.

### Matching with a model, in one command

`alignment match A B --method judgments` does in one command what the two before it do one
by one, and keeps the result: the candidates by words, a judgment by a model for every thing
that has candidates, and an alignment of the pairs the model chose. The order of the steps is
set; no model decides what is done next.

```bash
uv run semantic-agent alignment match cmt conference --method judgments
uv run semantic-agent alignment match cmt conference --method judgments --source-root Person
uv run semantic-agent alignment match cmt conference --method judgments --source-block b-0d0162bffa
uv run semantic-agent alignment match cmt conference --method judgments --model small --max-judgments 20
```

- **Which pairs are kept:** those where the model chose a candidate, with the relation it
  chose: the same (`=`), narrower (`<`) or broader (`>`). Where the model answers none, nothing
  is kept, also for two things with equal names.
- **Equivalences only:** `--same-only` keeps the pairs that mean the same and leaves the
  narrower and broader ones out; the first line then says how many it left out. The judgments
  hold all three either way, so a second run without the option costs nothing.
- **How sure a pair is:** 0.95 where the model is sure that the two mean the same and they
  also have equal names with no rival; 0.80 where it is sure; 0.60 where it chose the candidate
  and is not sure. Each pair names the judgment it rests on (`alignment show ID --full`).
- **One partner each:** where two things choose the same candidate as the same, the stronger
  pair keeps it, and the other thing is named in what is printed. Narrower and broader pairs
  do not compete: several things can be narrower than one thing.
- **The limit:** a run makes at most 50 new judgments (`--max-judgments`, or `max_judgments`
  under `[agents]`). A run that reaches it keeps its judgments and no alignment: run it
  again, and it goes on where it stopped. The alignment is kept when every thing is judged.
- **Asked anew:** `--anew` asks about every thing again in the one run. If more things have
  candidates than the limit allows, it is refused before anything is sent, and says which
  limit would do: a run that stopped half-way would mix new answers with old ones.
- **A part:** it takes a branch or a block of either ontology, as `alignment candidates`
  does, and the alignment says which.
- **Each answer is shown as it comes,** as `alignment judge` shows it.
- `--model`, `--effort`, `--limit` and `--anew` are those of `alignment judge`.

It finds no partner that shares no word with the thing: where two ontologies use different
words or different languages, the `matcher` below finds more. An assistant has it as the tool
`match_ontologies` with the method `judgments`; another chat program that uses the tools
through MCP is refused that method, and can still match by words.

### Matching large ontologies with a model, in groups

One request for each thing is slow and costly where there are thousands. `--method grouped` is
made for that. It asks about ten things in one request, only about those that are not clear,
and it finds partners by how names are written, so also where no word is shared:

```bash
uv run semantic-agent alignment match periods ages --method grouped --dry-run
uv run semantic-agent alignment match periods ages --method grouped
uv run semantic-agent alignment match periods ages --method grouped --source-part 2 --alignment a-3f9a1c0b72
```

What it does, in this order:

1. The smaller of the two sides asks for its partners in the larger one. The pairs are kept in
   the direction you named all the same.
2. Ten candidates are found for each thing, by letters (see "By letters" above), over
   alternative labels and synonyms too.
3. A pair with the same letters in a label of each, and no rival in either ontology, is kept
   without a question. A thing that nothing is written like (no candidate scores 0.20) is not
   asked about, and is named in the result.
4. First round: the model sees ten things and their candidates, a line for each, and says which
   could be meant, at most two for each thing.
5. Second round: it sees ten things with the candidates that are left, each with its definition
   and its place in the hierarchy, and decides: the same, narrower, broader or none; whether it is
   sure; and why.
6. Where two things chose the same partner, the stronger pair keeps it.

`--dry-run` does the first three and says what the rest would take. Nothing is asked:

```
periods -> ages, grouped: 271 classes and properties of 'periods', the smaller side: 69 clear, 160 to ask about, 42 that nothing resembles
Requests: 16 in the first round and at most 16 in the second, in groups of 10; one call makes at most 50.
Nothing was asked and nothing was kept.
```

- **Nothing is lost.** The pairs are kept after every answer of the second round. A call that
  reaches the limit (50 new requests unless `--max-judgments` or the settings say otherwise), or
  that breaks off, names its alignment: run it again with `--alignment ID`, and it goes on where
  it stopped. Answers that are there cost nothing.
- **Part by part into one alignment.** Take the parts from `alignment parts`, one after the
  other, with `--source-part N` and the same `--alignment ID`. A part takes at most 40 requests.
  What the alignment has already stays: a pair you rejected does not come back, and where it has
  another partner for a thing, the new pair is not kept but named. A pair you removed stays
  away too.
- **What is printed** are the counts, and then only what to look at: the pairs the model is not
  sure of, each with its number for `alignment remove`, and those that lost their partner. All
  pairs are in `alignment show`.
- `--same-only`, `--limit`, `--model`, `--effort` and `--anew` are as for `judgments`.
  `--group-size N` puts another number of things into one request, up to 20.

An assistant has it as the tool `match_ontologies` with the method `grouped`; another chat
program that uses the tools through MCP is refused it. How well a model chooses when it is asked
in groups has not been measured yet; `--method judgments` asks about one thing at a time.

### Matching with an agent

The two commands above find pairs by a rule. The `matcher` is an agent: a language model that
reads the two ontologies and judges the pairs itself, with the tools as its help.

```bash
uv run semantic-agent agent run matcher "Match cmt with conference." --max-steps 80 --max-seconds 1800
uv run semantic-agent alignment list
uv run semantic-agent alignment show a-3f9a1c0b72 --full
```

- It looks at both hierarchies, asks for candidates (`find_candidates`), and reads the things
  it compares (`describe_entity` in a line or a paragraph). It is told that the candidates are
  a help and not the answer: they find nothing where two ontologies use different words or
  different languages for the same thing.
- For a large ontology it works a part at a time, with `source_root` and `target_root`.
- For a pair it has read and cannot decide, it may ask for a second opinion (`judge_pairs`,
  above). The answer is advice: the matcher decides, and keeps the pair itself. A run has 20
  such questions unless you set `max_questions` under `[agents]`; each answer says how many are
  left, and an answer that is kept already costs none.
- A pair that rests on a second opinion names its judgment, and `alignment show` marks a pair
  that was kept against it. After a run the program prints what it counted, such as `Second
  opinions: 7 of 20 questions asked; 55 pairs kept, 5 rest on a judgment, 1 of them against
  it.`
- To run the matcher without the second opinion, switch `judge_pairs` off for the project or
  in a profile (`semantic-agent switches`).
- It keeps what it found as one alignment, each pair with a sentence of reason and marked as
  found by an agent. Every pair is proposed: the agent accepts nothing.
- Its result names the alignment and says what it matched, what it left out and which parts
  it did not look at. The program accepts the result only if that alignment was kept in the
  run.
- A run has limits, 24 steps and 600 seconds unless you say otherwise. Matching needs more:
  give `--max-steps` and `--max-seconds`, or set them under `[agents]` in the manifest. A run
  that reaches a limit before it has kept its alignment loses its pairs; `run show` still has
  every step.

It does not have `match_ontologies`: the pairs with equal names are marked `easy` in the
candidates it reads, and it keeps one alignment of its own.

**If the job is too large for it,** the `matcher` can hand it over to the `large-matcher` (below). It decides that itself: where the ontologies are too large for what it can read,
where there would be more pairs than it can write in one call, or where you ask for it in the goal.
The large matcher then runs on the same goal, with the same model and a note on what the first one
has seen, and its result is the result of the job.

- You say yes once. Before the run a line says that it may be handed over, and what that may
  take: 300 steps and 6 hours more. `--max-steps` and `--max-seconds` are for the first run only.
- It can hand over until it has kept an alignment, so that a job never ends with two.
- `--no-hand-over` forbids it for a run: the matcher then does not have the tool `hand_over`. So
  does a project or a profile that switches the `large-matcher` off.
- Each run has its own record, and `run show` names the other one.

### Matching large ontologies with an agent

The `large-matcher` is for ontologies that are too large to read whole. It works a part at a
time, into one alignment, and leaves to the program what needs no judgement:

```bash
uv run semantic-agent agent run large-matcher "Match periods with ages."
uv run semantic-agent agent run large-matcher "Go on with a-3f9a1c0b72." --max-steps 500 --max-seconds 43200
```

1. It looks at both hierarchies, asks for the parts (`find_parts`), and makes a plan.
2. It matches one part after the other (`match_ontologies` with the method `grouped`), all into
   one alignment. The program keeps the clear pairs and asks the judging model about the rest.
3. It looks itself only at what is doubtful: pairs the judging model was not sure of, and things
   that lost their partner. It removes what is wrong and adds what is missing.
4. At the end it checks what is missing (`find_missing`, below). The program writes into the
   result which classes and properties nobody has looked at, by their parts, and takes the
   result only if the agent says why.

- **Its limits** are 300 steps and 6 hours unless the run says otherwise; `[agents] max_steps` and
  `max_seconds` in the settings do not hold for it. Beside its own steps it asks the judging model,
  at most `max_judgments` new requests in each call (50 unless you set it). A line says so before
  the run begins, and at its end you read how often it asked.
- **What is matched is kept** as it comes. A run that ends early is gone on with: name its
  alignment in the task. Only an alignment that the large matcher made can be gone on with.
- Which model judges and how hard it thinks is for the settings to say (`judge_model`,
  `judge_effort`), not for the agent.

**Its notes.** While it works it keeps two files in your project folder, in a folder named after
the run:

| File | Who writes it | What it holds |
|---|---|---|
| `matching/r-3f9a1c0b72/notes.md` | the agent | its plan, what it decided where it was doubtful and why, what it learned |
| `matching/r-3f9a1c0b72/considered.tsv` | the program | one row for each class and property of both ontologies: its part, what became of it (`clear`, `matched`, `not sure`, `no partner`, `lost its partner`, `nothing like it`, `in both`, `removed`, `chosen, not kept`, `not looked at yet`), its partner, its best candidates |

- Only the large matcher can add to its notes, only to those of its own run, and only until the
  run ends. It needs no yes for that: it cannot choose the file, and cannot change or delete what
  stands there.
- A file that is there already is never touched: the new one gets another name, such as
  `notes-2026-12-16.md`. That holds also for a table that you change or replace while the run goes
  on. Your own lines in `notes.md` stay, and the agent adds its notes after them.
- Nothing is written outside the project folder. Trouble with one of the files does not end a
  run; only if the notes cannot be begun at all, the run does not start.
- After the run they are files like any other: yours to keep, change or delete. Which files the
  large matcher made is recorded in `.semantic-space/large-matcher-files.json`, so that a later
  run on the same alignment is given the earlier notes.
- `--no-notes` switches all of this off for a run: no files, and no check at the end. So does
  switching off `add_note` or `find_missing` in the project's switches.

### What is missing?

```bash
uv run semantic-agent alignment missing a-3f9a1c0b72
```

```
Of the 2754 classes and properties of 'mouse', the smaller of the two: 940 clear, 507 matched, 12 in both, 1171 no partner, 1 lost its partner, 28 nothing like it, 95 not looked at yet.

Done, nothing left to look at: mouse parts 1, 2, 3, 5, 6 ... 19 and 20.
Not looked at yet: 95.
  mouse part 4, 95 of its 200: skin, scalp, hair ...

Second look: 141 of 'mouse' have no partner, but their superclass or a subclass has one. Beside that partner stand things of 'human' that have none either:
  hand digit: Finger, Wrist  (below hand = Hand)
```

First it says which parts of the smaller ontology are done, and what nobody has looked at yet: a
part of which nothing was looked at by its number, and in the others the things by name. A thing
counts as looked at if its partner was looked for in the *whole* other ontology; one that was held
against a part of it (`--target-root`, say) may have its partner elsewhere.

If a judgment chose a partner that nobody kept as a pair, the two are named next.

Then comes a second look that does not go by names: where two classes are matched, the subclasses
of the one that have no partner are listed with the subclasses of the other that have none, and
the same for their superclasses. Where too many stand side by side to list them, that is said, with
how many. What you find there you add with `alignment add`. No model is asked. A long list comes in
pages, with `--offset` and `--limit`.

It knows what was looked at from the pairs, from `--method grouped`, and from the judgments that
are kept (`alignment judge`, `--method judgments`). If an ontology has changed since the alignment
was made, it says so first.

### Writing an alignment as a file for others

An alignment can be written in the two forms that other people and programs read. The
ending of the file chooses the form:

```bash
uv run semantic-agent alignment export a-3f9a1c0b72 --to cmt-conference.sssom.tsv   # an SSSOM table
uv run semantic-agent alignment export a-3f9a1c0b72 --to cmt-conference.rdf         # the OAEI's form
```

| Ending | Form | Read by |
|---|---|---|
| `.sssom.tsv`, `.tsv` | an [SSSOM](https://w3id.org/sssom/spec) table: a head of a few lines, each behind a `#`, and one row for each pair | the SSSOM tools, a spreadsheet |
| `.rdf`, `.xml` | the RDF Alignment format of the Alignment API | the Ontology Alignment Evaluation Initiative (OAEI) and MELT, which take a matcher's alignment and give their reference alignments in it |

Every pair that was not rejected is written, with its confidence. `--accepted-only` writes
the pairs you accepted alone. `--with-rejected` keeps the rejected ones in an SSSOM table,
marked `Not`; the OAEI's form has no such mark. `--same-only` writes the pairs that mean the
same and leaves the narrower and broader ones out, for a file that is to hold equivalences
alone; the command says how many it left out. A file that exists is replaced only with
`--force`, and an export is never written over a file of an ontology, nor into
`.semantic-space/`, where the tool keeps its own records. Neither the alignment nor an
ontology is changed.

**The address an ontology is named by.** The OAEI's form names each ontology by an address,
and an SSSOM table gives it where there is one. The tool takes the first of these:

1. the line `iri` of the ontology's table in the manifest, if you write one:

   ```toml
   [ontologies.periods]
   source = "periods.ttl"
   iri = "http://example.org/periods/"
   ```

2. what the file states: its `owl:Ontology`, or else its SKOS concept scheme, if it declares
   exactly one. A thesaurus written in SKOS is named so without your doing anything;
3. for the OAEI's form only, the beginning that most of the addresses of its things share.
   The command then says so in a second line.

So an export is not refused because a file does not name itself, and no ontology is changed
to give it a name. `ontologies` and `inspect` show the address of 1 and 2.

```
#curie_map:
#  cmt: http://cmt#
#  conference: http://conference#
#mapping_set_id: https://w3id.org/sssom/mappings/a-3f9a1c0b72
#mapping_set_description: cmt (http://cmt) and conference (http://conference), kept on 2026-12-10 as alignment a-3f9a1c0b72
#license: https://creativecommons.org/licenses/by/4.0/
#subject_type: owl class
#object_type: owl class
#mapping_tool: semantic-agent
#mapping_tool_version: 0.1.0
#mapping_date: 2026-12-10
subject_id      subject_label   predicate_id      object_id                 mapping_justification          confidence
cmt:Author      Author          skos:exactMatch   conference:Author         semapv:ManualMappingCuration   1
cmt:Document                    skos:narrowMatch  conference:Paper          semapv:ManualMappingCuration   1
cmt:Paper                       skos:broadMatch   conference:Contribution   semapv:ManualMappingCuration   1
```

(The columns are separated by tabs; they are lined up here for reading.)

**An SSSOM table must name the licence of your mappings**, and only you can give it. Write
it once in the settings, of a project or of all your work, as the address of the licence's
text; or give it for one export with `--license ADDRESS`. Without either, the export stops
and says so. The OAEI's form has no place for a licence and asks for none.

```toml
[alignments]
license = "https://creativecommons.org/licenses/by/4.0/"
base = "https://example.org/mappings/"     # optional, see below
```

| In the table | Holds |
|---|---|
| a thing | its short name, `prefix:name`. The prefix of an ontology's things is the ontology's name in the project. A thing in another namespace takes the prefix its file declares. A thing for which neither gives a prefix stops the export, and the message names it: the format takes short names only, and a prefix is not made up |
| `predicate_id` | `skos:exactMatch` for the same; `skos:broadMatch` for a first thing that is narrower (`Paper skos:broadMatch Contribution`: Contribution is the broader one); `skos:narrowMatch` for one that is broader |
| `mapping_justification` | how the pair was found: `semapv:ManualMappingCuration` by hand, `semapv:AgentBasedMatching` by an agent |
| `subject_type`, `object_type` | `owl class`, `owl object property` and so on; written once in the head when every row has the same |
| `reviewer_label` | who decided the pair |
| `confidence`, `comment` | the confidence the program set; the pair's reason |
| `mapping_set_id` | the line `base` of `[alignments]` with the alignment's id after it. Without that line a placeholder is written, under `https://w3id.org/sssom/mappings/`, where nothing is to be found |

The table is written in the form the specification calls canonical: the rows sorted, the
columns in the specification's order, a column left out if no row has a value for it. Two
exports of one alignment are the same file.

In the OAEI's form each ontology is named by its own IRI, so an ontology that states none
stops the export. A pair has `=`, `<` or `>`: `<` says that the first thing is the narrower
one, as `alignment show` writes it.

An assistant has the tool `export_alignment`. It writes a file where it is told to, so in a
chat you are asked first, with the full path; in `-p`, in a specialist's run and through
the MCP server it is not run. It cannot set the licence.

## Memory

A project has two memories.

- **Blocks are the short-term memory.** Take or write as many as you like; they are working
  material.
- **The endpoint is the long-term memory.** It holds the ontologies, the blocks you have
  *verified*, and the proposals you have accepted or rejected. Nothing undecided is put there.

Verify a block to keep it, and ask the memory with SPARQL:

```bash
uv run semantic-agent block verify b-0d0162bffa --by ann
uv run semantic-agent endpoint up
uv run semantic-agent memory query \
    'SELECT ?title ?by WHERE { GRAPH <urn:semantic-agent:memory:records> {
         ?block sa:title ?title ; sa:hasVersion ?v . ?v sa:verifiedBy ?by } }'
```

`block verify` marks one version of a block (the latest, or `ID@VERSION`) as verified. If the
endpoint is running it is updated at once; otherwise `endpoint up` loads the verified blocks
after the ontologies. `block unverify` takes a version out again, and `memory sync` makes a
running endpoint match the files.

In the endpoint, each verified version is a graph of its own, and the graph
`urn:semantic-agent:memory:records` describes the blocks: `sa:title`, `sa:about` (the terms a
block describes), `sa:verifiedBy`, `sa:verifiedAt`, and `sa:statementsIn` (the graph holding
the statements). The meaning of every term is loaded with them, in
`urn:semantic-agent:vocabulary`. `memory query` accepts reading queries only, and the prefixes
`sa:`, `rdf:`, `rdfs:`, `owl:`, `xsd:` and `skos:` need not be declared.

Decisions are kept too. Every proposal you accept or reject is described in the records
(`sa:Proposal`, with `sa:status`, `sa:note`, `sa:reason`, `sa:decidedBy`, `sa:decidedAt`), and
what it took out and put in is held in two graphs named by `sa:takesOut` and `sa:putsIn`. So
the memory can answer what changed, when, and why:

```bash
uv run semantic-agent memory query \
    'SELECT ?class ?by ?why WHERE {
       GRAPH <urn:semantic-agent:memory:records> {
         ?p sa:status "accepted" ; sa:putsIn ?g ; sa:decidedBy ?by ; sa:note ?why }
       GRAPH ?g { ?class a owl:Class } }'
```

When you accept or reject a proposal while an endpoint is running, the endpoint is brought up
to date at once, including the changed ontology.

The files stay the truth. The endpoint's store can be deleted and is rebuilt from them.

## Settings

How long a run may take, which model agents use, and your name are written in a settings
file. The models themselves are declared in a models file beside it. There are two of each:

| File | Holds | For |
|---|---|---|
| `~/.semantic-agent/config.toml` | `[you]`, `[agents]`, `[alignments]` | all your work: the *system* settings |
| `~/.semantic-agent/models.toml` | `[models.NAME]` | all your work: the models you can reach |
| `.semantic-space/config.toml` in a project, the manifest | `[you]`, `[agents]`, `[alignments]` (and the ontologies and endpoints) | that one *project* |
| `.semantic-space/models.toml` in a project | `[models.NAME]` | the models of that project |

A project reads all four. Every model of both models files can be used; a model of the
project replaces a system model of the same name. Each value of `[agents]` is taken from the
manifest if it is written there, else from the system file, else it keeps its built-in
value. So a model server is declared once, in the system's models file, and a single
project can still say otherwise. The two lines of `[alignments]`, the licence and the base
of an alignment written for others, are taken in the same way (see "Writing an alignment as
a file for others").

Three commands write these files, and each writes a file only where it should:

| Command | Writes |
|---|---|
| `semantic-agent init` | a project: its manifest and its models file. And the system's two files, where they are missing |
| `semantic-agent config --create` | the system's settings file and its models file, each where it is missing |
| `semantic-agent models init` | the models file of a project; `--force` replaces the one that is there |

```bash
uv run semantic-agent config --create                   # write the two files in ~/.semantic-agent/
uv run semantic-agent config                            # every setting in use, and where it comes from
```

`config --create` never replaces a file: when both are there it says so and stops. `config`
lists your name, the models and the agent settings, each with its source: `project`,
`system` or `built in`. It also works in a folder that is not in a project. Under each model
it says whether what the model needs is there: its key (`key: OPENAI_API_KEY is set`, or `is
not set in this shell`), a sign-in, or its program. It names the variable and never shows a
key.

**The models file.** A model is a table of three or four lines. A new models file declares
three, each in force:

```toml
# models.toml
[models.claude]
provider = "anthropic"
model = "claude-opus-5-5"
effort = "medium"                       # low, medium, high, xhigh or max

[models.openai]
provider = "openai"                     # OpenAI itself, with OPENAI_API_KEY
model = "gpt-6-luna"

[models.local]
provider = "openai-compatible"          # a server of your own: vLLM, Ollama
base_url = "http://localhost:8000/v1"   # where the server listens
model = "the-name-the-server-uses"
```

Claude and the model at OpenAI need their key in your shell. The third is a server of your
own: put its address and the name of its model right, or take the table out. To add or
change a model, edit the file by hand.

**Naming a model.** Wherever a model is chosen, it is named by its table: `--model claude`.
To say which model of that kind, put a colon and the model's ID after the name:

```bash
uv run semantic-agent agent run matcher "Match cmt with conference." --model claude:claude-haiku-5-5 --effort high
uv run semantic-agent alignment judge cmt conference --model claude:claude-opus-5-5
uv run semantic-agent chat --model local:Qwen/Qwen3.5-27B
```

```toml
# config.toml
[agents]
model = "claude:claude-haiku-5-5"
judge_model = "claude:claude-opus-5-5"
judge_effort = "high"
```

- `NAME:MODEL-ID` is the table `NAME`, asked for that model; the address, the key and the
  effort of the table hold as they are. A table's name has no colon, so an ID may hold `/`
  and `:` itself.
- It is taken on every command with `--model` (`chat`, `-p`, `agent run`, `alignment judge`,
  `alignment match`), by the tools that take a model, and on the lines `model` and
  `judge_model` of `[agents]`. A command then says by itself which model ran.
- The ID is not checked before the first request: a model the service does not know is
  refused by the service.
- The first line of a run and its record always name both: `'claude' (claude-haiku-5-5, at
  Anthropic)`.

```bash
uv run semantic-agent models                  # the models, and whether each can be reached
uv run semantic-agent models init             # write the models file of this project
uv run semantic-agent models init --force     # replace it with the starter file
```

`models` lists the models, with the line about a key that `config` shows, and the four
files. `models init` writes a project's models file and refuses when one is there;
`--force` replaces that file whole and keeps nothing of it. Nothing else of the project is
touched, and the system's files are never written by it. Neither command is the chat's
`/model`, which goes on with another model. In a chat the listing is typed `/models`;
`models init` cannot be run there, as `init` cannot.

A models file holds `[models.NAME]` tables and nothing else, and it is the only place for
them. A `[models.NAME]` table in a settings file is left out, and `config`, `models` and a
chat say so: `Left out: [models.local] in FILE: models are declared in models.toml, beside
this file; move this table there`.

A mistake in the table of one model does not stop the tool either. That table is left out,
the model cannot be used, and `config`, a chat and the chat's `/model` say which table it is
and what is wrong: `Left out: [models.local] in FILE: ...`. A mistake anywhere else in a
settings file stops a command, with the place of the mistake.

A chat also starts when the key of its model is not in your shell. It says which variable is
missing, at its start and when you go on with such a model; a message is not sent until the
key is there, and `/model NAME` goes on with another model.

```toml
# ~/.semantic-agent/config.toml
[you]
name = "Ann"          # written into what you accept, reject and verify

[agents]
model = "local"       # one of the models in models.toml
```

**A project that stands by itself.** A project can turn the system workspace off, in its
manifest:

```toml
# my-project/.semantic-space/config.toml
[system]
system_workspace = false

[you]
name = "Ann"
```

Nothing in `~/.semantic-agent/` is then read for that project: no models, no limits, no name,
no `AGENTS.md`. Everything comes from the project's own two files and the project folder,
the chat's `/save` writes to them, and `config` says that the system workspace is turned
off. Such a project behaves the same on every machine.

API keys are never written in any of these files; they stay in your shell. Notes for the agents go
in a file called `AGENTS.md`, in `~/.semantic-agent/` for all your work and in a project folder
for that project (see [Agents](#agents)). The folder `~/.semantic-agent/` can be put elsewhere
with the environment variable `SEMANTIC_AGENT_HOME`.

### Use your ChatGPT plan in the terminal

From the code checkout, run the following command to sign in.

```bash
uv run --extra chatgpt semantic-agent chatgpt login
```

On a local desktop, login tries to open your usual browser. If no window appears,
copy the printed link into your browser. Over SSH, login goes straight to the link.
Run the printed port-forward command in a second terminal on your own computer, then
open the link there. Choose your ChatGPT account and workspace and approve plan access.

Back in the terminal, choose a numbered model. This saves its ID under `[models.chatgpt]`
in `~/.semantic-agent/models.toml`. Choosing `0` keeps your settings as they are. From the checkout,
these commands use the saved model in an existing ontology project. Replace the project path
with your own.

```bash
uv run --extra chatgpt semantic-agent chat --model chatgpt --project /path/to/project
uv run --extra chatgpt semantic-agent agent run explorer "Which classes are here?" --model chatgpt --project /path/to/project
```

The terminal shows **Using ChatGPT plan**, the account and the model before sending a
prompt. This confirms chat loaded your saved login. If the message fails, the error
identifies whether the terminal was renewing the session or receiving the model’s reply.
Tool calls run in your project. Eligible requests count against your ChatGPT
allowance or credits you have enabled. Review limits in ChatGPT. [Usage settings](https://chatgpt.com/settings/usage)

**Changing the plan's model in a chat.** A ChatGPT plan offers several models. When you are
signed in, `/model` lists the others, and `/model chatgpt MODEL-ID` goes on with one of them.
The change lasts for that chat; `/save` writes it into your settings, so that later chats
start with it.

For a project with `system_workspace = false`, declare `[models.chatgpt]` in
`.semantic-space/models.toml` with `provider = "chatgpt"` and `model` set to an ID from
the login list. `semantic-agent config` shows which model declaration the project uses.
To end the active login on this machine, run `uv run --extra chatgpt semantic-agent chatgpt logout`.
The accounts you signed in for stay in the list that `chatgpt login` shows, without their
sessions, so that a later login can use one again. To remove them from this machine as well,
add `--forget`: `uv run --extra chatgpt semantic-agent chatgpt logout --forget`. The next login
then starts as a first one.

### Use the `claude` or the `codex` program as the model

Some plans may be used only through the company's own program: Claude Code (`claude`) for a
Claude plan, Codex (`codex`) for a ChatGPT plan. If you have such a program installed and
signed in, Semantic Agent can use it as the model. It starts the program for each message
you send. It has no sign-in of its own for this, and never sees a key or a token.

Sign in to the program itself first: start `claude` and type `/login`, or run `codex login`.
Then name the program's model when you start a chat or a run. Nothing has to be written in
a settings file: the two models `claude-code` and `codex` are there by themselves.

```bash
uv run semantic-agent chat --model claude-code --project /path/to/project
uv run semantic-agent agent run explorer "Which classes are here?" --model codex --project /path/to/project
```

In a chat, `/model codex` goes on with it, and `/save` keeps it as the model you start with.
Such a model is used only when you name it; a chat that names no model works as before.
`/model` also lists, under each of the two, the other models the program offers, and
`/model codex MODEL-ID` goes on with one of them, without anything being written by hand.

The program then answers with the model it would use by itself. To ask it for another one,
declare the model, in `~/.semantic-agent/models.toml` or in a project's
`.semantic-space/models.toml`:

```toml
[models.claude-code]
provider = "claude-code"
model = "sonnet"            # as 'claude --model' takes it

[models.codex]
provider = "codex"
model = "MODEL-ID"          # as 'codex --model' takes it
```

`effort` in such a table says how hard the model thinks, and is handed to the program each
time it is started: `claude --effort LEVEL`, and for Codex its setting
`model_reasoning_effort`. Claude Code takes `low`, `medium`, `high`, `xhigh` and `max`; Codex
takes those and `ultra`, and not every one of its models takes every level. Left out, the
program is handed none, and its own setting holds.

```toml
[models.codex]
provider = "codex"
effort = "high"
```

A model's name may be written as the program shows it: `GPT-6.2-Sol` is taken as
`gpt-6.2-sol`, the name Codex takes. If the program refuses a model, the error lists the
names it takes.

What to know:

- **The model works with Semantic Agent's tools, and with nothing else.** The program is
  told to switch its own tools off (its shell, reading and writing files, the web). Each tool
  the model calls is carried out by Semantic Agent itself, as for any other model: the limits
  on steps and time hold, and every call is in the record of the chat or the run.
- **The program keeps a copy of the conversation**, as it does for its own sessions, and is
  started again for each message to go on with it. A chat that is reopened, or that goes on
  with another model, is handed over as written text.
- **With `codex`**, a reply appears when it is complete, not while it is written, and Codex's
  own instructions stay in place beside Semantic Agent's.
- **Requests count against your plan** with Anthropic or OpenAI.
- `base_url`, `api_key_env`, `max_tokens` and `effort` cannot be set for such a model: the
  program holds the sign-in and decides the rest.
- The MCP library is needed (`uv sync --extra mcp`): it is how the program is given the tools.

## Chat

```bash
export ANTHROPIC_API_KEY=...
uv run semantic-agent chat
```

`chat` opens a conversation with the assistant, which can use every tool: it looks things up,
answers, takes and writes blocks, and proposes changes. The first line says which model is
used and where the conversation will be sent.

`chat --model NAME` starts with another of your models, and `chat --effort LEVEL` with that
level of effort from the first message on, as `/effort LEVEL` sets it inside the chat. A level
the model does not take is refused before the chat starts.

If your settings declare several models and `[agents]` names none of them, the chat starts
without a model. The `/` commands work at once. A message is not sent anywhere until you
have chosen a model with `/model NAME`; `/save` then keeps it for next time. `agent run` has
no conversation to choose in, so there it takes `--model NAME`.

- **You watch the turn as it happens.** The assistant's words appear while they are written,
  and each tool it uses is shown as soon as it has run. A model reached through the OpenAI
  protocol, such as vLLM, still answers in one piece.
- **Answers are rendered.** The assistant writes Markdown, and the chat shows it as headings,
  bold, lists, tables and code. `--plain` prints the text as it came.
- **Pasting is safe.** Text pasted with line breaks, such as a table, arrives as one message;
  press Enter to send it. The up arrow recalls earlier messages.
- **Proposals are put to you at once.** When the assistant proposes a change, the chat shows it
  and asks: accept, reject (with an optional reason), or later. The assistant is told what you
  decided.
- **The assistant can ask to carry a decision out.** When you have said that you want it, the
  assistant asks to accept or reject a proposal, or to verify a block (or take it out of the
  long-term memory again). You are shown the proposal, or the block, and a question such as
  `The assistant asks to accept p-ID. [y]es / [n]o, or type what you want instead:`. Only a
  yes carries it out, and each yes holds for that one action. Anything else you type goes to
  the assistant as your answer, and nothing is decided. The record keeps who decided (you),
  that the assistant asked, and the mode.
- **The assistant can ask to start or stop the endpoint.** When it needs the long-term memory
  and the endpoint is stopped, it asks: `The assistant asks to start the endpoint 'workspace',
  a SPARQL server on this machine. [y]es / [n]o, or type what you want instead:`. Only a yes
  starts it. Bringing the long-term memory up to date (`memory sync`) it does by itself:
  that changes nothing in the project.
- **The assistant can ask to export an ontology.** You are shown the file with its full path:
  `The assistant asks to export 'library' to /home/ann/library.ttl. [y]es / [n]o, or type what
  you want instead:`. If a file is there, the question says that it is replaced. Only a yes
  writes it.
- **The assistant can ask to add an ontology.** `The assistant asks to add the file
  /home/ann/papers.ttl to the project, as the ontology 'papers'. [y]es / [n]o, or type what
  you want instead:`. After a yes the file is copied into the project, as `add` does, and the
  assistant can work on it at once. Your file is only read.
- **The assistant can ask to run a specialist.** It can look at the agents (`agent list`,
  `agent show`) by itself. To run one it asks: you are shown the goal it wrote, whole, and
  then `The assistant asks to run the agent 'explorer' with the model 'claude'
  (claude-opus-5-5, at Anthropic): up to 24 steps and 600 seconds. [y]es / [n]o, or type what
  you want instead:`. After a yes the specialist's steps appear as they happen, as `agent run`
  prints them, and the assistant is given the result. Ctrl-C stops the specialist and the
  assistant's turn.
- **The assistant can read a file.** A text file in the project folder, such as notes beside
  the ontologies, it reads by itself (`read_file`). For a file anywhere else it asks
  (`read_outside_file`): `The assistant asks to read the file /home/ann/notes/loans.md (120
  lines). Its content goes to the model. [y]es / [n]o, or type what you want instead:`.
  Only a yes reads it. A file is read a page at a time: the text as it stands in the file, up
  to 2,000 lines or 50 KB, and then a line such as `[Showing lines 1-2000 of 8412. Use
  offset=2001 to continue.]`. So a file of any length can be read; for a file outside the
  project you are asked for each page. Some files it never reads, whatever you answer: see
  "Files the assistant never reads" below.
- **The assistant can write a new file, and asks before it changes one.** With `write_file` it
  writes a new report, note or small table into the project folder. A file that is there it
  changes only in pieces, with `edit_file`, and only after your yes: you are shown the lines
  that would change, and then `The assistant asks to change 2 pieces of the file
  /home/ann/my-project/notes/report.md. [y]es / [n]o, or type what you want instead:`. See
  "Files the assistant writes and changes" below.
- **Ctrl-C stops the assistant's current turn**, and the chat goes on. Ctrl-D or `/quit` ends it.

Lines that start with `/` are carried out by the program and never sent to the model:

| Command | Does |
|---|---|
| `/proposals`, `/show ID` | list the proposals waiting; print a proposal (`p-...`) or a block (`b-...`) |
| `/accept ID`, `/reject ID [reason]` | decide on a proposal |
| `/history` | the proposals decided so far, oldest first |
| `/verify ID` | keep a block in long-term memory |
| `/unverify ID` | take a verified block out of long-term memory again |
| `/check` | check that every ontology's files say what the project's records say, as `semantic-agent check` does |
| `/status` | the project, its ontologies and endpoints, as `semantic-agent status` shows them |
| `/model`, `/model NAME` | list the models; go on with another one, which is given the conversation so far and a note that the model was changed |
| `/model NAME MODEL-ID` | go on with another model that is reached the same way as `NAME`: another model of your ChatGPT plan, of the `codex` program, of the same server. `/model` lists the ones it can find out, under each model after `also:`: a plan's when you are signed in, a program's when it is installed, a server's and Anthropic's when they answer. For that, `/model` sends one small question to each server and, if a key is set, to Anthropic or OpenAI; none goes to a model |
| `/effort` | the model in use, its provider, its effort, and the levels the effort can be set to; the first three lines are those `/config` begins with |
| `/effort LEVEL` | how hard the model thinks: `low`, `medium`, `high`, `xhigh` or `max`; for a model at OpenAI or on a server of your own also `none` and `minimal`; for the `codex` program also `ultra`. `/effort off` takes the level off again, so that nothing is sent and the model's own default holds |
| `/steps N` | how many steps the assistant may take per turn |
| `/auto-memory`, `/auto-memory on`, `/auto-memory off` | whether the assistant may ask to verify a block by itself: on, whenever it finds one worth it; off, only when you have said so. You are asked either way |
| `/mode`, `/mode auto`, `/mode manual` | which mode the chat is in; let the assistant do at its own judgement most of what it asks you about; be asked again. See [Auto mode](#auto-mode) |
| `/config` | show the settings in use |
| `/save`, `/save project` | keep model, effort, steps and auto memory as your defaults for all your work (`~/.semantic-agent/config.toml`, and the model's table in `models.toml` beside it); or for this project only (its manifest and its models file). If the file declared another model under the same name, a second line says which one was replaced |
| `/file PATH` | attach a text file to your next message |
| `/debug`, `/debug on`, `/debug all`, `/debug off` | whether the debug mode is on; switch it on (a short account, or every detail) or off for the rest of the chat. Its lines go to a log file only; see [Debug mode](#debug-mode) |
| `/cost`, `/clear` | tokens used so far; start a fresh conversation |
| `/resume`, `/resume ID` | list the earlier chats; reopen one |
| `/help`, `/quit` | `/exit` and `/q` end the chat too |
| `/` and any other terminal command | `/block list`, `/proposal accept ID`, `/run show ID`, `/tool list`: the command is run for the chat's project and prints what it prints at the terminal. The words above are tried first. If the command changed something, the assistant is told at your next message. `/chat`, `/mcp`, `/init` and `/models init` are refused, and so is `--project` |

**Continuing a conversation.** Every chat is kept in `.semantic-space/runs/`, and can be reopened:

```bash
uv run semantic-agent chat --continue           # the chat that was used last
uv run semantic-agent chat --resume r-3f9a1c0b72
```

The assistant is handed the earlier conversation, the last messages are shown to you, and new
messages are added to the same record. A reopened chat is told that time has passed and which
state the ontologies are in now. What is not carried over is the model's private reasoning;
everything that was said and done is.

Your name, written into what you accept and verify, is the one under `[you]` in
`~/.semantic-agent/config.toml`; `--by NAME` says otherwise, and without either it is
"User". `run show ID` prints a chat step by step. A chat in which the model never replied
leaves no record. If the model cannot be reached in the middle of a conversation, or you stop a
turn, nothing is lost: what the model was still owed goes with your next message.

A bug in a tool does not end the chat. If a tool fails through a fault of the program itself,
the assistant is told that the tool failed, the traceback is printed, and the chat goes on. The
traceback is kept with the call in the chat's record, where `run show ID` prints it again.

### Auto mode

A chat is in **manual mode**: before the assistant accepts or rejects a proposal, verifies a
block, changes a file of yours, or does anything else that decides or reaches outside the
project, you are asked, and it is done only at your yes.

In **auto mode** the assistant does most of that at its own judgement, without asking you.
Only you can switch it on, and it holds for one conversation:

```bash
uv run semantic-agent chat --mode auto     # a chat that starts in auto mode
```

or, inside a chat, `/mode auto`; `/mode manual` ends it, and `/mode` says which it is.

| In auto mode | |
|---|---|
| Run at the assistant's judgement | `accept_proposal`, `reject_proposal`, `verify_block`, `unverify_block`, `edit_file`, `start_endpoint`, `stop_endpoint`, `run_agent` |
| Still asked, every time | `add_ontology`, `export_ontology`, `export_alignment`, `read_outside_file`: each takes a path outside the project folder, and a path is never left to a model |
| Still asked, whatever the assistant judges | accepting or rejecting a proposal that was **not made in this chat**: one you made at the terminal, one of a specialist's run, one of an earlier chat |
| Asked again, whatever the assistant judges | anything you were asked about in this chat and **did not say yes to**: a proposal, a block, a file, an endpoint, an agent. A "no" or a "later" of yours is not overruled by a judgement |
| Never, as before | anything among the program's own records in `.semantic-space/`, and the files that are never read or written |

- **How it judges.** With each such call the assistant gives its judgement, "safe" or "ask",
  and one sentence of reason. It is told to say "safe" only if you asked for the action in
  the conversation, it stays inside the project, it can be undone, it is no larger than what
  you asked for, and the project's check finds nothing wrong. With "ask" you are asked as in
  manual mode, with its reason shown. A call without a judgement is not run.
- **What you see.** What the action is about, as the question shows it in manual mode (the
  proposal, the lines of a file that change, the block), and then one line with the reason:
  `auto mode: accept_proposal p-3f9a1c0b72 is run at the assistant's own judgement. Its
  reason: ...`. A proposal of the chat that is still open when the turn is over is put to
  you, as in manual mode.
- **What is recorded.** A decision made this way is written down as the assistant's, with
  its reason: `history` says "by the assistant in auto mode", `proposal show` and `block
  show` add the chat and the judgement, and `run show ID` says who switched auto mode on,
  and when.
- **It is not kept.** Every chat starts in manual mode, a reopened one too, and so does a
  fresh conversation after `/clear`; `/save` does not save the mode. A project can keep a
  tool out of the assistant's judgement altogether: `accept_proposal = "ask"` under
  `[levels]` (see [Making a tool stricter in one project](#making-a-tool-stricter-in-one-project)).
- **Where it is not.** `-p`, a specialist's run and the MCP server have no auto mode: what
  decides or reaches outside is not run there.

The judgement is the model's own, and a model can be wrong. The program holds what the table
says whatever the model judges; whether an action was wise is yours to check afterwards, in
`history` and in the chat's record. With auto memory on (`/auto-memory on`), a block the
assistant finds worth it is verified without a question in auto mode.

## One task, without a chat: `-p`

`semantic-agent -p` gives the assistant one task. It works on it by itself, taking as many
steps as the task needs, and ends with one result; then the program ends. Nobody has to be at
the keyboard, so it can be run from a script, from another program, or in a pipe.

```bash
uv run semantic-agent -p "Which classes of people describe authors?"
cat request.txt | uv run semantic-agent -p
cat notes.txt | uv run semantic-agent -p "Summarise this"
uv run semantic-agent -p "Add a class for essays" --json
```

- **The task** is the message in quotes, or what is piped in, or both: the message, then the
  piped text. Text is piped in through a pipe or from a file (`< notes.txt`).
- **What is printed.** At a terminal you watch the run as you watch a turn of a chat. In a
  pipe or into a file, the answer alone is on standard output; every other line (which model
  the task goes to, a proposal that waits, an error) is on standard error. With `--json`
  standard output holds one JSON object: `run`, `ok`, `answer`, `model`, `tools`, `proposals`,
  `blocks`, `tokens`, and `error` if the assistant could not end.
- **Nothing is decided.** A proposal the assistant makes waits for you; its id is printed.
  A tool that would decide something, or reach outside the project, is not run in this mode.
- **The run is kept** as a chat is, in `.semantic-space/runs/r-ID.json`, and its answer alone in
  `r-ID.answer.md` beside it. `--continue` and `--resume ID` go on with an earlier run or chat.
- **A file of your own for the answer.** `--output FILE` writes the answer to FILE as well. A
  file that is there already is not written over, and nothing is sent to the model, unless
  you add `--force`.
- **For one run** you can set `--model NAME`, `--effort LEVEL`, `--steps N`, `--seconds N`, and
  attach text files with `--file PATH`. Left out, the settings hold.
- **The exit status** is 0 if the assistant ended with an answer, and 1 if it could not. If it
  used all its steps, the last line says how to let it go on.

`-p` is only this mode. It is not a short form of `--project`, which has none.

## Chat in Claude Code

The tools can be used from a chat program through MCP, the standard by which Claude Code and
Claude Desktop use outside tools. Register the server once, naming your project folder:

```bash
claude mcp add semantic-agent -- uv run --project /full/path/to/semantic_agent \
    semantic-agent mcp --project /full/path/to/my-project
```

Then start Claude Code and ask, for example, "Using semantic-agent, which pizzas have a spicy
topping?" or "Propose that Margherita uses parmesan instead of mozzarella." Claude looks things
up with the tools and can make proposals. It cannot accept them: the tools that decide are not
offered through MCP, because this program cannot ask you for your yes there. When Claude makes a
proposal, it gives you the command to run yourself, such as `semantic-agent proposal accept
p-...`. The same goes for verifying a block.

`claude mcp list` shows whether the server is connected, and `claude mcp remove semantic-agent`
takes it out again. The MCP library is installed by `uv sync`.

Two things differ from our own agents, which are not built yet. The session is not recorded
by Semantic Agent. And because Claude Code can also run shell commands, whether it may run
`proposal accept` itself is decided by Claude Code's permission prompts, not by us.

## Agents

An agent is a language model working with the tools until a task is done. Each agent is a
short description: the tools it may use, the shape of its result, and a check that decides
whether a result is accepted. One shared loop carries every agent out.

```bash
uv run semantic-agent agent list
uv run semantic-agent agent show explorer --briefing
```

`agent list` shows the agents and whether they can run yet; `explorer` (answers questions),
`editor` (turns a requested change into proposals), `matcher` (matches two ontologies) and
`placer` (finds where a new concept belongs) can, the others wait for their tools.
`agent show` prints exactly what a model is told: the tools, the shape of the result, the
instructions (Markdown files in `src/semantic_agent/prompts/`), and with `--briefing` the
outline of the project that goes in front of the goal. Write an `AGENTS.md` in the project folder
to add your own notes to every briefing there, and one in `~/.semantic-agent/` for notes that
hold for all your work; both are passed on, the general one first.

The briefing shows each ontology's class hierarchy as an indented tree. A hierarchy of up to
150 lines is shown whole (all of CIDOC-CRM fits); a larger one is cut at the deepest level
that fits, and says how many classes are below each class it stops at. Change the limit with
`outline_classes` in the manifest's `[agents]` table; `0` leaves the hierarchy out. Whatever
the limit, an agent can ask for any part of the hierarchy in full with the `class_tree` tool.
A class with no parent and nothing below it has no line in a tree: the briefing names the
first few below the tree, and `class_tree`, asked for the whole hierarchy, lists them all.

A run ends when the agent calls `finish` with a result that passes its check, or `give_up`
with a reason, or at its step or time limit. A tool that fails through a fault of the program
does not end the run: the model is told, and the traceback is printed and kept. Every run is
kept in `.semantic-space/runs/`, saved after each step, with what the model was told, every tool
call and answer, tokens and time:

```bash
uv run semantic-agent run list
uv run semantic-agent run show r-3f9a1c0b72
```

### Running an agent

```bash
uv run semantic-agent agent run explorer "Which pizzas have a spicy topping?"
uv run semantic-agent agent run editor "Margherita should use parmesan, not mozzarella."
uv run semantic-agent agent run matcher "Match cmt with conference." --max-steps 80 --max-seconds 1800
```

`agent run` first says which model and which service the project's data will be sent to,
then prints each step as it happens, and ends with the result, the tokens used and the run id.
It exits with status 1 if the agent did not finish. `--max-steps` and `--max-seconds` override
the limits. `--model NAME` chooses one of your models for this run, and `--effort LEVEL` says
how hard it thinks in this run, in place of the level of its table; a level the model does not
take is refused before anything is sent:

```bash
uv run semantic-agent agent run matcher "Match cmt with conference." --model openai --effort high
```

In a chat the same command is typed after `/`. The assistant can also start a specialist
itself (`run_agent`), with a model and an effort if you name them; you are asked first, and
the question names both. A specialist started from a chat does not follow the chat's own
`/model` and `/effort`: without your word it uses what the settings say for agents. The editor only *proposes*: accept or reject its proposals with `proposal accept`
and `proposal reject`.

Which models there are is said in a models file, and which one agents use in a settings
file (see [Settings](#settings)). Without a model in any models file, agents use Claude
(`claude-opus-5-5`) through Anthropic, and need `ANTHROPIC_API_KEY` in your shell:

```bash
export ANTHROPIC_API_KEY=...
```

To use a model on a server of your own that speaks OpenAI's protocol, such as vLLM, declare
it in a models file, and name it in a settings file:

```toml
# models.toml
[models.local]
provider = "openai-compatible"
base_url = "http://localhost:8000/v1"
model = "the-name-the-server-uses"
```

```toml
# config.toml
[agents]
model = "local"        # the model agents use unless --model names another
max_steps = 24
max_seconds = 600
outline_classes = 150  # how much of each class hierarchy agents are shown up front
auto_memory = false    # true: the assistant may ask by itself to verify a block
judge_model = "local"  # which model makes judgments; without it, the model of agents
judge_effort = "high"  # how hard it thinks for a judgment; without it, its own level
```

A vLLM server must be started with tool calling switched on, for example
`vllm serve MODEL --enable-auto-tool-choice --tool-call-parser hermes` (the parser depends on
the model). No limit on the length of a reply is sent to such a server unless you set
`max_tokens` in the model's table, because a model with a small context refuses a request that
asks for more than fits.

A model at OpenAI itself is `provider = "openai"`: set `OPENAI_API_KEY`, and it is billed to
your OpenAI API account. It is reached with OpenAI's Responses protocol, and OpenAI is asked
to keep nothing of the conversation. A server of your own, such as vLLM or Ollama, is
`provider = "openai-compatible"` with its `base_url`. It is reached with chat completions,
and is sent no key unless its table names one with `api_key_env`.

```toml
# models.toml
[models.openai]
provider = "openai"
model = "the-name-as-OpenAI-lists-it"
```

A Claude model declared with a `base_url`, a gateway or a proxy, is likewise sent a key only
if its table names one: `ANTHROPIC_API_KEY` goes to Anthropic only. Select among configured
models with `--model NAME`.

For Claude, `effort` (`low` to `max`) sets how hard it thinks, and is `medium` by default.
For a model at OpenAI itself, `effort` takes the same levels and also `none` and `minimal`.
Left out, OpenAI's own default holds. OpenAI refuses a level that a model does not take.
For a server of your own, `effort` is sent as `reasoning_effort`. What it does depends on
the model the server runs: some models take only some levels, and some ignore it. For a
model reached through the `claude` or the `codex` program, see that section above. A model
of a ChatGPT plan has no such setting.

Not every model takes an effort. A model at OpenAI that takes none refuses the request, and
the error then says what to do: type `/effort off` in the chat, or take the `effort` line
out of the model's table. `/effort off` is not the level `none`: `none` is sent, and `off`
sends nothing.
`max_tokens` is 32000 unless you set it; Claude's thinking counts towards it, and replies are
read as a stream, so a long reply does not time out. If
Claude's safety filter declines a request, the API answers it with another Claude model
instead of stopping; every step of a run records which model answered. Set `fallback = false`
in the model's table to turn this off.

The libraries are optional extras, installed by `uv sync` for development. A plain install
can install the chosen provider with `uv sync --extra anthropic`, `--extra openai` or
`--extra chatgpt`. A model reached through the `claude` or the `codex` program needs
`--extra mcp`.

## Tools

A tool is something an agent can do: search an ontology, take a block, propose a change. Each
tool is defined once and can be run by hand, exactly as an agent would run it:

```bash
uv run semantic-agent tool list
uv run semantic-agent tool show search_entities
uv run semantic-agent tool run search_entities ontology=people text=author
uv run semantic-agent tool run search_entities \
    --args '{"ontology": "people", "text": "author"}'
```

`tool list` shows every tool with its group and effect. The effect is `read` (it only looks),
`write` (it writes working material), `propose` (it writes a proposal for you to accept or
reject), `decide` (it carries a decision out: `accept_proposal`, `reject_proposal`,
`verify_block` and `unverify_block`) or `outside` (it reaches outside the project:
`start_endpoint` and `stop_endpoint` start and stop a server on this machine,
`export_ontology` writes a file where it is told to, `add_ontology` takes an ontology
file from anywhere on your disk into the project, `run_agent` runs a specialist on a
model, which costs money or uses your plan, `read_outside_file` reads a file that lies
outside the project folder, `export_alignment` writes an alignment as a file where it is
told to, and `edit_file` changes a file of yours in the project folder). An
assistant runs a tool that decides, or reaches outside, only after your yes, in a chat, and
never where nobody can be asked; in a chat that you switched to auto mode it runs most of
them at its own judgement (see [Auto mode](#auto-mode)). Beside them stand the terminal command that does the same
as the tool (`block get --about` for `get_block_about`; `-` where there is none), and the
tool's level in each of three modes, `manual`, `auto` and `-p`: whether an assistant may call it
by itself. Every tool is `free` in all three but the four that decide and the eight that reach
outside, which are `ask` in `manual` mode (a chat) and `never` in `-p`. In `auto` mode eight
of the twelve are `judge` (the assistant runs them at its own judgement) and the four that
take a path outside the project are `ask`. `tool show` prints what a language model
is told about a tool: its description and the JSON Schema of its arguments, under two lines
with the command and the levels. Every command that has a tool does its work by running it,
so that you and an assistant get the same text. Where the two need different words, each gets
their own: after an error you are told a command to type, a model a tool to call. Five tools
have no command.
`show_cost` tells an assistant how many tokens its chat has used so far, which `/cost` tells
you in a chat; a chat program on the MCP server is not offered it. `read_file` and
`read_outside_file` read a file for the assistant; at the terminal you read a file with your
own programs, and in a chat you attach one with `/file`. `write_file` and `edit_file` write
and change a file for the assistant; at the terminal you do that with your own programs. A result that is given to a
model is cut after 40,000 characters, with a last line that says so; at the terminal you get
it whole. The two tools that read a file limit themselves: a page of up to 2,000 lines or
50 KB, which the model asks for with `offset` and `limit`. `tool run` takes the arguments as words, each `ARG=VALUE`, or all of them as JSON
after `--args`, as a model writes them. A tool that takes a while, such as `start_endpoint`
or `run_agent`, prints lines while it works, as its command does; what a model would get
follows them. It exits with status 1 if the
tool could not do what was asked. What a tool returns goes to a model, so it never holds the
full path of the project or of your home folder: they are written as `<workspace>` and `~`.

### Files the assistant never reads

The two tools that read a file hold some files back themselves. Such a file is refused before
you are asked, in every mode and through the MCP server, whatever you would answer:

| | Never read |
|---|---|
| This program's own files | the saved ChatGPT sign-in, the system workspace `~/.semantic-agent/`, and `.semantic-space/` of any project (the assistant has tools for what it holds) |
| Places in your home folder | `.ssh/`, `.gnupg/`, `.aws/`, `.azure/`, `.kube/`, `.docker/`, `.config/gcloud/`, `.config/gh/`, `.config/syncthing/`, `.password-store/`, `.local/share/keyrings/`, `.mozilla/`, `.config/google-chrome/`, `.config/chromium/`, `.claude/`, `.claude.json`, `.codex/`, `.netrc`, `.pgpass`, `.git-credentials`, `.npmrc`, `.pypirc`, `.bash_history`, `.zsh_history`, `.python_history` |
| Places of the system | `/proc/`, `/sys/`, `/dev/`, `/run/`, `/etc/shadow`, `/etc/gshadow`, `/etc/sudoers`, `/etc/sudoers.d/`, `/etc/ssh/`, and anything that is not an ordinary file |
| By name, wherever the file is | a file inside a folder named `.git`, `.ssh`, `.gnupg` or `.aws`; `.env` and any name that begins with `.env.`; `.netrc`, `.pgpass`, `.git-credentials`, `.npmrc`, `.pypirc`, `.htpasswd`; `id_rsa`, `id_dsa`, `id_ecdsa`, `id_ed25519`; a name that ends in `.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore` or `.kdbx`; `credentials`, `credentials.json`, `secrets.json`, `secrets.yaml`, `secrets.yml`, `secrets.toml`, `token.json`, `accounts.json` |
| By what the file holds | a private key, under whatever name |

A path is looked at as it is written and as it really is, with every link followed: a link in
the project folder that points to such a file does not open it. A link to any other file
outside the project counts as a file outside the project, and is asked about.

The list cannot know a password that stands in ordinary notes. And a file that is on it by
mistake, such as a public certificate that ends in `.pem`, is refused too: attach it yourself
with `/file`. The list holds the assistant back, never you.

### Files the assistant writes and changes

Your project folder is yours: it holds your ontologies and your notes. So the assistant has
two tools for files, which differ in what they may touch, and the program holds the
difference, whatever a model asks for:

| Tool | What it does | When |
|---|---|---|
| `write_file` | writes a **new** text file whole: a report, a note, a small table | freely, in every mode |
| `edit_file` | changes **pieces** of a file that is there | in a chat, after your yes; in [auto mode](#auto-mode) at the assistant's own judgement; never where nobody can be asked |

**A file that is there is never written again whole.** A new file loses nothing of yours; a
change to a file that is there is yours to allow.

**A new file** goes where the assistant is told, anywhere in the project folder; folders that
are missing are made. Where you name no place it is told to write into the folder
`assistant/`:

```
Wrote assistant/report.md: 120 lines, 14 KB.
```

**A change** names pieces: for each, the text that stands in the file and the text that is to
stand there. Before anything is changed you are shown what would change, line by line:

```
line 3:
- The library has one class.
+ The library has two classes.
line 6:
- Checked by nobody yet.
+ Checked by Ann.
The assistant asks to change 2 pieces of the file /home/ann/my-project/notes/report.md. [y]es / [n]o, or type what you want instead:
```

Only a yes changes the file. The assistant then reads `Changed 2 pieces of notes/report.md: 6
lines, 79 bytes. The earlier content is kept as
.semantic-space/replaced/notes/report.md.2026-12-15_09-31-40.`

- **A piece is found exactly, or nothing is changed.** Each old text must stand in the file
  exactly once, as it is given, with its spaces and line breaks; no two pieces may overlap;
  all are looked for in the file as it was, not one after the other. At most twenty pieces
  in a call. If one cannot be made, none is, and the assistant reads what to put right: not
  found, found three times, two pieces overlap, nothing would change. All of this is checked
  before you are asked.
- **Nothing is lost by a yes.** Before a file is changed, its earlier content is kept in
  `.semantic-space/replaced/`, under the file's path and the moment.
- **Never written or changed,** whatever you would answer:

  | | |
  |---|---|
  | anything in `.semantic-space/` | the tool keeps there the records that the levels protect |
  | anything outside the project folder | also through a link: a place is judged by where the file would really be |
  | a file of an ontology | an ontology is changed by a proposal |
  | a name on the list of files that are never read, such as `.env` or a key file | what cannot be read back should not be written |
  | a file or folder whose name begins with a dot, such as `.gitignore` | such files steer programs |
  | `CLAUDE.md`, `AGENTS.md`, `GEMINI.md` | they give instructions to models |

- **A text must have the form its file's ending claims,** or nothing is written and the
  assistant reads what is wrong: `.json` must parse; `.ttl`, `.nt`, `.owl`, `.rdf` and
  `.jsonld` must parse as RDF; in `.csv` and `.tsv` every row has as many cells as the first
  (a line that begins with `#` is no row). Any other ending is written as it is. For a
  change this holds for the file as it would be afterwards.
- **Only text,** in UTF-8, of at most 200,000 characters. A long table of pairs is not typed
  by a model: `alignment export` writes it from the records.
- **It is written safely:** under a temporary name and then moved into place, so that a file
  is never seen half-written. Line endings are kept as they were.
- **In a `-p` run** the assistant can write a new file and cannot change one: nobody is there
  to ask. To be asked before a new file is written too, set `write_file = "ask"` under
  `[levels]` (below).
- **Only the assistant has the two tools:** no specialist, and not a chat program on the MCP
  server.

The two tools follow the pi agent's `write` and `edit`: one for a new file, one for a change
to a part. What is different here is what each may touch.

### Making a tool stricter in one project

A project can make a tool's level stricter than it is built, never looser. Write the table
`[levels]` in the project's `.semantic-space/config.toml`, with one line for a tool:

```toml
[levels]
write_block = "ask"      # you are asked before the assistant writes a block
sync_memory = "never"    # the assistant cannot bring the memory up to date
```

| Level | In a chat | In `-p`, in a specialist's run, through the MCP server |
|---|---|---|
| `"ask"` | you are shown the tool and what the assistant gave it, and asked; only your yes runs it | the tool is not run, because nobody can be asked; the MCP server does not offer it |
| `"never"` | the tool is not run for the assistant | the same |

Any tool can be named, also one that only reads. Only `"ask"` and `"never"` can be written: a
line with `"free"`, or with a name that is no tool, is refused when the project is read, and
the message names the line. The table belongs to a project; the system settings file has
none. It is read when a chat or a command starts.

Your own commands are never held back: `semantic-agent block write` works whatever the table
says. The assistant of a chat is told at the start which of its tools are stricter in the
project. Run in a project, `tool list` and `tool show` print the project's levels and mark
each one the project changed; `config` lists the table in a group `Levels`.

### Switching tools and agents off

A project can switch a tool or an agent off. A tool that is off is not given to any agent:
it is not among the tools of a chat, of `-p` or of an agent's run, a model is not told of
it, and the MCP server does not offer it. Your own commands still work, and so does `tool
run`. An agent that is off cannot be started.

What is switched is written in a file of switches, which lists every tool and every agent:

```toml
# What holds for a tool or an agent that is not listed here: one that is
# built after this file was made. "on", or "off".
others = "on"

[tools]
list_ontologies = "on"
save_alignment  = "off"

[agents]
assistant = "on"
matcher   = "off"
```

You do not write the file from memory. The command makes it, with every tool and agent as
it is switched now, and you turn a line to `"off"` in an editor:

```bash
uv run semantic-agent switches                     # every tool and agent: on or off, and which file says so
uv run semantic-agent switches --create            # write the project's .semantic-space/switches.toml
uv run semantic-agent switches --create --system   # write ~/.semantic-agent/switches.toml, for all your projects
```

A file that is there is not replaced, unless you add `--force`. The file is read when a
chat, a run or the MCP server starts; a chat that is open keeps its tools.

| File | Holds for |
|---|---|
| `~/.semantic-agent/switches.toml` | every project, unless the project has turned the system workspace off |
| `.semantic-space/switches.toml` | this project, while no profile is in use |

Off in either file is off: a project can switch off more than the system's file does, not
fewer. With `others = "off"` a project stays as it was on the day its file was made, whatever
tools are built later.

A word that is neither `"on"` nor `"off"` refuses the file, and the message names the line.
A name that is no tool or agent is passed over, so that an older file still loads after a
tool was renamed; `switches` lists such names. In a project, `tool list` has `off` in place
of the levels of a tool that is off, and `tool show` names the file that says so. The
assistant has no tool for the switches: they are yours alone to see and to change.

### Profiles: switching quickly

A profile is a file of switches with a name. Keep one for each set of tools you want to
compare, and switch between them with one command:

```bash
uv run semantic-agent switches --create --profile matching   # write .semantic-space/profiles/matching.toml
uv run semantic-agent switches --profile matching            # what that profile would give, without using it
uv run semantic-agent switches --use matching                # this project uses it from now on
uv run semantic-agent switches --use-none                    # back to the project's own switches.toml
```

For one run only, name the profile on the command that starts the agent. Nothing is written,
so a script of runs cannot leave the project in another state:

```bash
uv run semantic-agent chat --profile matching
uv run semantic-agent -p "Match the two ontologies." --profile matching
uv run semantic-agent agent run explorer "Which classes are there?" --profile reading
uv run semantic-agent mcp --profile reading
```

| | |
|---|---|
| Where a profile is | `.semantic-space/profiles/NAME.toml` in a project; `~/.semantic-agent/profiles/NAME.toml` for all your projects (`--create --profile NAME --system`). With one name in both, the project's is taken |
| What it may be called | letters, digits, `-` and `_`: `matching`, `2026-12-10` |
| What it replaces | the project's own `switches.toml`. The system's `switches.toml` holds beside it, and off in either is off |
| Where the one in use is written | the project's `config.toml`: `[switches]`, `profile = "matching"`. `--use` writes the line and `--use-none` takes it out; `config` lists it in a group `Switches` |
| Which wins | `--profile` on a command, for that run; then the project's `config.toml` |
| A profile that is named and not there | the command stops, lists the profiles there are, and says how to go on without one. A run never goes on with other tools than you meant |
| What a run says | `agent run` and `chat` print a second line at their start where a profile is in use or a tool of the agent is off, such as `Switches: profile 'reading' (named by --profile); 11 of the matcher's 12 tools are on; off: judge_pairs.` The run's record keeps it, and `run show` prints it. Where nothing is switched there is no such line |

## Export

To get the ontology and its accepted changes as one OWL file, for Protégé or to share:

```bash
uv run semantic-agent export people --to people-full.ttl
```

The format follows the file ending: `.ttl` (Turtle), `.owl` or `.rdf` (RDF/XML), `.nt`, `.jsonld`.
The file is written with rdflib and then read back to confirm it holds the same ontology. Its
content is complete, but its layout is rdflib's: comments and the order of statements in the
original file are not kept. An existing file is only replaced with `--force`, and the ontology's
own files are never written over. Nor is an export written into `.semantic-space/`, where the
tool keeps its own records, or among the tool's settings: such a place is refused, also
through a link. Prefer `.ttl`: RDF/XML cannot hold a property whose IRI ends in
something that is not a legal XML name (for example `.../property/123`).

## The endpoint

The endpoint is an [Oxigraph](https://github.com/oxigraph/oxigraph) server, installed by
`uv sync`. It keeps running after `endpoint up` returns. Its store, pid file and log live in
`.semantic-space/cache/endpoints/<name>/`, and the store is kept when the endpoint stops.
Linux and macOS only.

## Debug mode

To see what a command does, put `--debug` before it:

```bash
uv run semantic-agent --debug proposal accept p-3f9a1c0b72
uv run semantic-agent --debug-all proposal accept p-3f9a1c0b72
```

The command then writes what it does into a log file, shows the same lines dimmed on the
screen, and says where the file is. When it stops with an error, the place in the code the
error came from follows the error. In a chat the lines go to the file only; follow it from a
second terminal with `tail -f`. A chat can also switch the mode while it runs: `/debug on`,
`/debug all` and `/debug off`.

There are two levels:

| Option | For every command of a terminal | The log holds |
|---|---|---|
| `--debug` | `export SEMANTIC_AGENT_DEBUG=1` | a short account: the project and the settings at a glance, the steps that change or decide something, whatever is out of the ordinary, every step that took half a second or more, and errors |
| `--debug-all` | `export SEMANTIC_AGENT_DEBUG=2` | all of that and every detail: each file read, each request to the endpoint, each query in full with its answer, the lock, the whole list of settings |

| Command run | Its log |
|---|---|
| in a project | `.semantic-space/cache/logs/`, one file per command, the newest 50 kept |
| outside any project | `~/.semantic-agent/logs/` |

The log covers the project, the settings, the lock, `state.json`, ontologies, blocks,
proposals, `check`, the endpoint, the memory, every tool call, the agent loop, each request
to a model with its reply, and every step of signing in with ChatGPT. At the less detailed level a request is told by its size
and a reply by its tokens and its time; `--debug-all` writes both in full. A key or a token
is never written, nor a sign-in code, the sign-in link or the name of an account. The
conversation of a chat is kept in its run record either way.

## Develop

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

Run these from the project root; `pytest` only finds the tests from there.

Commit `uv.lock` together with any change to `pyproject.toml`.

One development dependency is there for a single test: the `sssom` package, the SSSOM
format's own tool, with which a test reads a table that `alignment export` wrote and runs
its validator. It brings about a hundred packages with it. The program itself does not use
it, and a plain install does not get it.

## Code style

The code is written to be read. Every file starts by saying what it is for and how its parts fit
together, each step has a comment explaining what it does and why, and the obvious construct is
preferred over the compact one. Please keep new code in the same style.

A good reading order: `workspace.py`, `settings.py`, `system.py`, `cli.py`, then the `ontology/` folder (`records.py`,
`formats.py`, `graph.py`, `loader.py`, `expressions.py`, `classes.py`, `snapshot.py`,
`export.py`, `formulas.py`, `removals.py`, `changes.py`), then the `blocks/` folder (`model.py`,
`select.py`, `fetch.py`, `store.py`, `show.py`, `verify.py`), then the `proposals/` folder (`model.py`,
`store.py`, `make.py`, `decide.py`, `show.py`), then the `memory/` folder (`vocabulary.py`, `records.py`, `sync.py`, `query.py`), then the
`agents/` folder (`provider.py`, `catalog.py`, `context.py`, `record.py`, `loop.py`), then the
`tools/` folder (`registry.py`,
`ontology_tools.py`, `block_tools.py`, `proposal_tools.py`, `memory_tools.py`), then the
`endpoints/` folder
(`driver.py`, `oxigraph.py`, `process.py`).
The commands for blocks, proposals, memory, tools and agents are in `cli_block.py`,
`cli_proposal.py`, `cli_memory.py`, `cli_tool.py` and `cli_agent.py`. `mcp_server.py` offers the tools to chat programs, and the
texts a model is given are in `prompts/`. `errors.py` holds the base class of the errors meant for the user.
