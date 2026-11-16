# Semantic Agent — v0.4 framework design

**Status:** draft v0.4, for review · November 2026
**Relation to v0.3:** the v0.3 system design (July 2026, not in this repository) remains the
long-term vision. This document defines the framework that is built first. Where the two
disagree, v0.4 governs what gets built now.

Everything below is design. Section 12 says what exists in code today. The July 2026 scaffold is
kept outside version control as reference only; v0.4 is written fresh.

---

## 1. Purpose

The question behind v0.4: *if agents can harness an ontology, what do we want from them?* The
answers so far are ontology matching, concept placement (extending an ontology), knowledge graph
building and question answering, with more to come. The list is open, so v0.4 does not build one
capability in depth. It builds the framework in which adding a tool, an agent or an endpoint
engine is a one-file job.

What changes from v0.3:

| Topic | v0.3 | v0.4 |
|---|---|---|
| Build order | layer by layer, kernel first | framework first, then one tool group at a time |
| Agents | four task agents under an orchestrator | several agents side by side, no fixed order, no orchestrator yet |
| Hand-off between agents | delegation | shared typed artifacts only |
| Endpoint | external, configured by URL | started and loaded by the tool itself (Oxigraph first) |
| Ontology in memory | one frozen record model | dual core: records plus run-time Python classes |
| Ontology changes | out of scope | proposals that a human accepts; then reload |
| Contracts | generated `.py` modules | classes built at run time; file generation deferred |

What is kept from v0.3: agents act only through typed, masked tools; every step is recorded in a
trajectory; budgets are enforced by the runtime; `finish` is checked by code; nothing generated
by an LLM reaches the endpoint without passing the gate; failures are reported, never papered
over.

## 2. Architecture

```
   matcher ○    placer ○    builder ○    querent ○    explorer ✔      agent registry
      └───────────┴───────────┴────┬──────┴────────────┘               (✔ first version, ○ slot)
                                   ▼    each agent = goal + allowed tools + playbook + finish check
                     shared runtime: one tool call per step, budgets, trajectory
                                   ▼
   ┌─────────────────────────── tool registry ────────────────────────────┐
   │ first version: search_entities · describe_entity · class_schema ·    │
   │                sparql · propose_change · save_artifact               │
   │ slots:         block_candidates · judge_pairs · candidate_parents ·  │
   │                instantiate · validate_shacl · sample_instances · …   │
   └───────┬──────────────────────┬──────────────────────────┬────────────┘
           ▼                      ▼                          ▼
   ontology snapshots       artifact store             managed endpoint
   (dual core, §3)          (hand-off, §7)             (Oxigraph ✔, others ○, §4)
```

A *slot* is registered and visible everywhere a working item is, with its name, signature and
description, but calling it returns a typed "not implemented" result.

## 3. Dual core

Each loaded ontology is held as a **snapshot**. A snapshot has two cores, built together from the
same files and stamped with the same content hash, so they cannot disagree.

```
OWL files + accepted-changes overlay file        ← source of truth, also loaded in the endpoint
        │ load / reload
        ▼
snapshot @ hash ──┬── record core: classes and properties as plain frozen data
                  │     search, compare, diff, match, place
                  └── class core: run-time Pydantic classes derived from the records
                        LLM output schemas, validation, writing triples,
                        inherited-property views, compact class signatures for prompts
```

**Record core.** An `Ontology` (`ontology/records.py`) of frozen class and property records. It
holds named classes and properties with their definitions, parents, domains, ranges and inverses,
and also what a simple loader drops: `rdf:Property` declarations, every language-tagged label including
`skos:prefLabel`, `skos:broader` as a parent link, flattened restrictions, disjointness,
equivalence and property characteristics. Deeply nested class expressions stay as raw triples in
the endpoint.

**Class core.** One Pydantic class per ontology class, built with `pydantic.create_model`:
parents become base classes; properties become typed fields from their domains and ranges;
cardinality restrictions decide between a single value and a list; each field keeps its property
IRI in metadata; a shared base provides `to_triples()`. When a hierarchy cannot be expressed as
Python inheritance, the builder copies inherited fields into a flat class and records that it did.

The class core is an approximation of OWL. An OWL individual can belong to several classes,
membership can be inferred, and a missing value means unknown. The class core is therefore
derived, read-only and never the source of truth.

**Rules.**

1. Neither core is edited in place. A change produces a new snapshot with a new hash.
2. An agent that wants to change an ontology writes a **proposal**: the statements to take out
   and the statements to put in. It is made from *blocks*, recorded pieces of the ontology; see
   [semantic-agent-blocks-design.md](semantic-agent-blocks-design.md).
3. A proposal is tried on a copy of the ontology in memory, to check that it loads and that
   both cores build. The real snapshot is untouched.
4. On accept, added statements go to an **overlay file** next to the ontology
   (`<name>.accepted.ttl`) and removed ones onto a **removed list** (`<name>.removed.json`). The
   original file is never modified. The ontology is then loaded again, which gives a new hash
   and both cores anew.
5. Every accept or reject appends one line to `history/changes.jsonl`: time, proposal id, who
   decided, old hash, new hash.

## 4. Managed endpoint

The tool starts its own SPARQL endpoint. A driver hides the engine:

```python
class EndpointDriver(Protocol):                    # endpoints/driver.py
    def start(self) -> EndpointStatus: ...         # returns once the server answers queries
    def stop(self) -> EndpointStatus: ...
    def status(self) -> EndpointStatus: ...        # name, engine, running, sparql_url, pid
    def load(self, graph_iri: str, source: Path) -> int: ...      # replaces the graph; returns its size
```

The first driver (`endpoints/oxigraph.py`) launches `oxigraph serve` as a detached process bound
to `127.0.0.1`. The server program comes from the `oxigraph` package on PyPI, an ordinary
dependency, so `uv sync` installs it. Everything the endpoint owns lives under
`.semantic-agent/endpoints/<name>/`: its store, a pid file and a log. Starting and stopping are
idempotent, and the store survives a stop.

The server outlives the command that starts it, so later commands find it through the pid file.
Because the operating system reuses pids, a recorded pid is trusted only while that process still
has the endpoint's store path on its command line (`endpoints/process.py`). Process management is
POSIX only. Further engines are further drivers.

Graph layout:

| Named graph | Holds |
|---|---|
| `urn:semantic-agent:ontology:<name>` | one ontology, original plus overlay, reloaded as a whole |
| `urn:semantic-agent:artifact:<id>` | one artifact mirrored as triples |

Queries go through one HTTP SPARQL client. Agent queries pass the gate first: parsed with rdflib's SPARQL parser,
updates and `SERVICE` rejected, `LIMIT` and a timeout applied. Only the artifact store and the
reload path write to the endpoint.

## 5. Tools

A tool is one typed function. In code it is a `Tool` in a `ToolRegistry` (`tools/registry.py`):

```python
@dataclass(frozen=True)
class Tool:
    name: str                          # "search_entities"
    group: str                         # "ontology", "blocks", "proposals", …
    effect: Effect                     # "read" | "propose"
    description: str                   # read by the model, so written for the model
    parameters: type[BaseModel]        # the arguments; checked before the handler runs
    handler: Callable[[ToolContext, Any], str]   # does the work, returns text
```

One definition serves three callers: agents are shown the name, the description and the JSON
Schema of the arguments; the CLI exposes `semantic-agent tool run <name>`; Python code calls
`registry.run(context, name, arguments)`. A `ToolContext` carries the workspace and who is
calling, which is written into the records a tool creates.

`registry.run` never raises for something the caller got wrong. An unknown tool, bad arguments
and a request that could not be carried out all come back as a `ToolResult` with `ok` false and
an explanation, which an agent shows to its model so that it can try again. A bug in a tool is
not caught.

Effects: **read** only looks (taking a block keeps a record, but changes no ontology);
**propose** writes a proposal, which changes nothing until a person accepts it. No tool changes
an ontology, and none accepts or rejects a proposal.

Built:

| Group | Tool | Does | Effect |
|---|---|---|---|
| ontology | `list_ontologies` | names and sizes of the workspace's ontologies | read |
| ontology | `search_entities` | find classes, properties, individuals by words in names and labels | read |
| ontology | `describe_entity` | labels, definition, parents, children, formulas of one thing | read |
| ontology | `class_schema` | JSON Schema of the run-time class of an ontology class | read |
| blocks | `get_block_about` | everything about one thing, as Turtle | read |
| blocks | `get_block_mentions` | the statements elsewhere that refer to it | read |
| blocks | `get_block_lines` | a span of lines of the ontology's file | read |
| blocks | `get_block_query` | the result of a SPARQL query (in memory; `SERVICE` refused) | read |
| blocks | `combine_blocks`, `show_block`, `list_blocks` | join, re-read and list blocks | read |
| proposals | `propose_add` | new statements, as Turtle | propose |
| proposals | `propose_remove` | take a block out, optionally with what refers to it | propose |
| proposals | `propose_replace` | replace a block by a rewritten version | propose |
| proposals | `show_proposal`, `list_proposals` | read proposals and what became of them | read |
| memory | `query_memory` | ask the endpoint, which holds the ontologies and the verified blocks | read |

`search_entities` is a plain word match; a lexical index and an embedding retriever are later
additions. SPARQL is available through `get_block_query`, which also records what was asked.

Planned, not built (an agent that names one of these reports it as missing):

| Group | Tools |
|---|---|
| matching | `block_candidates`, `judge_pairs`, `compare_entities`, `write_alignment`, `coherence` |
| placement | `candidate_parents`, `judge_subsumption` |
| building | `inspect_source`, `instantiate`, `validate_shacl` |
| querying | `sample_instances`, `probe` |

## 6. Agents

An agent is data, run by the shared loop (`agents/runtime.py`). Its `AgentSpec` names everything
the loop needs:

```python
@dataclass(frozen=True, slots=True)
class AgentSpec:
    name: str
    goal_model: type[BaseModel]
    result_model: type[BaseModel]
    mask: frozenset[str]               # tools this agent may call
    playbook_id: str                   # prompt in prompts/
    budgets: Budgets
    verifier: FinishVerifier           # code that admits or rejects finish
    consumes: frozenset[str] = frozenset()
    produces: frozenset[str] = frozenset()
```

| Agent | Does | Tool groups | Consumes | Produces | Status |
|---|---|---|---|---|---|
| explorer | answers questions about a loaded ontology | common | — | answer | first version |
| matcher | aligns two ontologies | common, matching | — | alignment | slot |
| placer | proposes where a new concept belongs | common, placement | alignment (optional) | change proposal | slot |
| builder | lifts tables, JSON or text into instances | common, building | alignment (optional) | lifted graph | slot |
| querent | answers questions over instance data | common, querying | — | answer | slot |

Agents have no fixed order. Any agent can run alone; one agent's artifact can be another's input.
A slot agent is registered with its intended tools and a stub playbook, and reports which of its
tools are not built.

**Runtime behaviour.** One tool call per step. Step and wall-clock budgets are enforced before
each step; token usage is recorded per step. A `finish` that fails its verifier comes back as an
`UnverifiedFinish` observation and the loop continues. On budget exhaustion the run returns its
trajectory with a failure. Trajectories are saved to `.semantic-agent/runs/<id>.json`.

**Explorer finish check.** The result validates against its model, and every ontology term cited
in the answer appears in an observation in the trajectory.

**Providers.** The LLM sits behind a `DecisionProvider` protocol. Three
implementations: Anthropic, OpenAI-compatible (covers vLLM and Ollama), and a scripted provider
for offline tests. The provider SDKs are optional extras.

## 7. Artifacts

Agents never message each other. An agent's result is an artifact:

```python
class Artifact(BaseModel):
    id: str
    kind: str                          # "alignment", "change_proposal", "lifted_graph", "answer"
    status: Literal["proposed", "accepted", "rejected"]
    agent: str
    run_id: str
    inputs: dict[str, str]             # ontology name → snapshot hash; artifact id → kind
    created_at: datetime
    path: Path                         # content file under artifacts/
```

The content is a file in a standard format where one exists (SSSOM for alignments, Turtle for
graphs, JSON for proposals and answers), mirrored to its own named graph so agents can query it.
Review is explicit: `artifact accept` and `artifact reject`. Accepting other kinds than a change
proposal only changes their status.

Change proposals are the one kind that is built. They have their own record and folder
(`proposals/`) and their own commands (`propose`, `proposal`), because accepting one changes an
ontology through the overlay and the removed list of §3. The general artifact store above is
still planned.

## 8. Workspace

```
my-workspace/
├── semantic-agent.toml          # manifest
├── ontologies/
│   ├── cmt.owl                  # original, never modified
│   ├── cmt.accepted.ttl         # overlay: statements that were added
│   └── cmt.removed.json         # removed list: statements that were taken out
├── blocks/                      # recorded pieces of the ontologies
├── proposals/                   # proposed changes, with what became of them
├── artifacts/                   # other durable agent outputs (planned)
├── history/changes.jsonl        # accept and reject log
└── .semantic-agent/             # disposable: endpoint store, runs, caches
```

```toml
[ontologies.cmt]
source = "ontologies/cmt.owl"

[endpoints.workspace]
kind = "managed"
engine = "oxigraph"
port = 7878

[llm]
provider = "anthropic"           # or "openai" with base_url for vLLM / Ollama
agent_model = "…"

[agents.defaults]
max_steps = 16
max_wallclock_s = 300
```

## 9. CLI

| Command | Does |
|---|---|
| `--version` | print the installed version |
| `init` | create a workspace manifest |
| `inspect <files>` | load ontology files and summarise them |
| `status` | validate the manifest and report what is declared and running |
| `endpoint up \| down \| status` | start, stop and inspect the managed endpoint; `up` loads all ontologies |
| `schema <name> <class>` | show the JSON Schema of the Python class built for a class |
| `export <name> --to <file>` | write an ontology and its accepted changes as one file |
| `block get \| combine \| show \| list \| refresh` | take and keep blocks |
| `propose add \| remove \| replace` | propose a change to an ontology |
| `proposal list \| show \| accept \| reject \| history` | review proposals; show the change log |
| `tool list` | all tools, with group, effect and working-or-slot |
| `tool run <name> --args '{…}'` | call one tool directly |
| `agent list` | all agents, with their tools and status |
| `agent run <name> "<goal>"` | run one agent |
| `trace show <run>` | print a saved trajectory |
| `artifact list \| show \| accept \| reject` | review agent outputs |

## 10. Extending

**Add a tool.** In the file of its group under `tools/`, write a class for its arguments, the
function that does the work, and an entry in that file's `TOOLS` list. It appears in `tool list`
and `tool run`, and is offered to every agent that names it. A new group is a new file, named in
`default_registry` in `tools/__init__.py`.

**Add an agent.** Write goal and result models, a verifier and an `AgentSpec` in a module under
`agents/`, add a playbook under `prompts/`, and register the spec. It appears in `agent list` and
`agent run`.

**Add an endpoint engine.** Implement `EndpointDriver` in a module under `endpoints/` and
register it under its engine name.

**Add an artifact kind.** Name the kind, its file format and, if accepting it should do more than
change status, an accept handler.

## 11. Build stages

| Stage | Delivers | Done when |
|---|---|---|
| 0 Housekeeping | repository, this document | checks still green |
| A Endpoint | config, Oxigraph driver, SPARQL client, `endpoint` commands | `endpoint up` loads each ontology; a count per graph matches the loader; `endpoint down` leaves no process |
| A2 Dual core | extended loader, class core, snapshots, change proposals, overlay, log | both cores share a hash; a class validates, rejects and writes triples; accept → reload gives a new hash and a log line; the original file is unchanged |
| B Toolbox | parameter models, gate, lexical index, six tools, artifact store, `tool` and `artifact` commands | each tool runs from the CLI; an update query is rejected; a literal containing "Set" is admitted |
| C Agents | providers, runtime changes, agent registry, explorer, `agent` and `trace` commands | explorer runs offline with the scripted provider and live with both providers; slot agents report missing tools |

After the framework, one tool group at a time: matching (on the OAEI Conference track, lexical
retrieval first) → placement → building → querying over instance data → embedding retriever →
second endpoint engine → orchestrator.

Deferred from v0.3: generated `.py` modules, `owl:imports` closure, reasoner, Neo4j and Cypher,
dataset profile, context folding, reflection, replay and trace freezing, PROV-O export, MCP,
orchestrator, cost-budget enforcement.

## 12. What exists today

An installable package whose command line reports its version, creates a starter workspace
manifest (`init`), and validates one (`status`). The manifest accepts ontology sources and
managed Oxigraph endpoints. `endpoint up`, `down` and `status` start, stop and inspect a managed
Oxigraph server that answers SPARQL, and `endpoint up` loads each declared ontology into its own
named graph. Files are sent to the server as they are.

The record core is built (`ontology/`). It reads OWL 1 and OWL 2 ontologies, RDFS and SKOS, from
RDF/XML, Turtle, N-Triples and JSON-LD directly, and from OWL/XML, functional syntax, Manchester
syntax and OBO by converting them to N-Triples with py-horned-owl. A file with an ambiguous
ending (`.owl`, `.xml`) is classified by its contents. The records hold:

- classes: labels in every language, definition, parents, superclass expressions, equivalent
  classes, disjoint classes, keys, deprecation;
- properties: kind, domain and range (named or expressions), characteristics, inverses,
  equivalent and disjoint properties, property chains;
- class expressions as a recursive `Expression` record (and, or, not, one-of, some, only, value,
  self, min, max, exactly, datatype restrictions) with a Manchester-style text form;
- individuals with their types, and the ontology's IRI, version IRI and imports.

`inspect <name>` prints all of it, and `endpoint up` uploads the converted file for OWL-only
formats.

The class core is built (`ontology/classes.py`). `build_class_core` creates one Pydantic class per
ontology class at run time. The rules:

- **Parents.** Stated superclasses, plus the named operands of an "and" expression given as a
  superclass or a definition (`A ≡ B and …` makes `A` a kind of `B`). A parent that is an
  ancestor of another parent is dropped as redundant.
- **Fields.** A property is a field of the classes in its domain (including the named members of
  a union domain) and of classes that restrict it. Restrictions on an inverse property add no
  field. Each property has one field name for the whole ontology (`ClassCore.field_names`).
- **Values.** Object-property values are validated IRIs. Data-property values follow the range
  datatype and are written back with that datatype. A property declared only as `rdf:Property`
  is treated as an object property when its range is a class of the ontology.
- **One or many.** A field is a single value when the property is functional, or when the class
  or an ancestor limits it to one (`max 1`, `exactly 1`; a qualified limit counts only if the
  filler is the property's range or `owl:Thing`). Otherwise it is a list. Nothing is required.
- **Fallback.** A hierarchy Python cannot linearise is built flat and recorded in
  `ClassCore.flattened`.

`OntologyThing.to_triples()` writes an object back as RDF, and `schema <name> <class>` prints a
class's JSON Schema.

Snapshots are built (`ontology/snapshot.py`). `load_snapshot(source, overlay)` returns the record
core and the class core together, stamped with one content hash that covers the original file
and the overlay. The overlay is `<name>.accepted.ttl` next to the original
(`Workspace.ontology_overlay`); it is read on top of the original by the loader, shown by
`inspect` and `schema`, and added to the ontology's named graph by `endpoint up`. The original
file is never written to.

One graph per ontology (`ontology/graph.py`). `load_graph` is the single place where an
ontology's files are combined into one rdflib graph; the records, the export and the endpoint
all start from it. `endpoint up` writes that graph as N-Triples under `.semantic-agent/graphs/`
and uploads it, so the endpoint holds exactly the statements the records were built from. This
settles the earlier open question about relative IRIs.

Export is built (`ontology/export.py`). `export <name> --to <file>` writes the combined graph
with rdflib in the format named by the file ending, reads the file back, and keeps it only if it
gives the same records.

Blocks are built, read-only (`blocks/`, `cli_block.py`). A block is a recorded piece of an
ontology: everything about one thing, the statements elsewhere that mention it, one statement, a
span of lines of the file, a query result, or a combination. `fetch_block` carries out the
recipe, gives the block an id derived from the ontology name and the recipe, and keeps every
version of its content as a JSON file under the workspace's `blocks/` folder. A version's
fingerprint is rdflib's digest of what the statements say, so it does not change when a file is
merely read again. The `block get`, `combine`, `show`, `list` and `refresh` commands expose this.
The full design is in [semantic-agent-blocks-design.md](semantic-agent-blocks-design.md).

The removed list is built (`ontology/removals.py`). `<name>.removed.json` next to the original
names statements that have been taken out: plain statements, formulas (matched by what they say,
since nameless nodes have no stable identity), and memberships of free-standing groups.
`load_graph` now combines three files: the original, minus the removed list, plus the overlay.
Because every reader goes through `load_graph`, the records, the Python classes, blocks, the
export and the endpoint all see the removals. The fingerprint covers all three files.

Proposals are built (`proposals/`, `ontology/changes.py`, `cli_proposal.py`). There are three
ways to change an ontology: `propose add` (new statements as Turtle), `propose remove` (the
statements of a block; deleting a thing that is still referred to is refused unless `--cascade`
is given) and `propose replace` (a block and a rewritten version of it are compared unit by
unit, and only the difference is recorded). A proposal stores the exact removed-list entries
and the exact Turtle to add, and is tried on a copy of the ontology before it is saved.
`proposal accept` checks that the blocks it was based on still have the same version, writes
the overlay and the removed list, loads the ontology again and compares it with what was
intended, and puts the files back if they differ. `proposal reject` only records the decision.
Both add a line to `history/changes.jsonl`. The original file is never modified.

The toolbox is built (`tools/`, `cli_tool.py`). A `ToolRegistry` holds seventeen tools in four
groups: looking at an ontology, taking blocks, proposing changes, and reading long-term memory
(the table in §5). `tool
list`, `tool show` and `tool run` let a person see and run them exactly as an agent would. The
text a tool returns for a block or a proposal is the text the `block` and `proposal` commands
print (`blocks/show.py`, `proposals/show.py`). Errors meant for the user share one base class,
`SemanticAgentError`, which is what the tool runner turns into an explanation for the model.
Every tool call loads the ontology afresh; a cache keyed by fingerprint is a later addition.

Long-term memory is built (`memory/`, `blocks/verify.py`, `cli_memory.py`). Blocks are the
short-term memory: working material in files. The endpoint is the long-term memory: next to
the ontologies it holds the block versions a person has verified with `block verify`, each as
a named graph of its own, described in the graph `urn:semantic-agent:memory:records` with a
small vocabulary that is loaded alongside. `sync_memory` asks the endpoint which version
graphs it holds, adds the missing ones in one N-Quads upload, removes those no longer
verified, and replaces the records graph; `endpoint up` runs it after loading the ontologies.
`memory query` and the `query_memory` tool send reading queries only: the query is parsed
first, and updates and `SERVICE` are refused. The driver gained `load_dataset`, `drop_graph`
and `query`. The block files stay the truth, and a test deletes the store and rebuilds it.
The design, and what comes next (written blocks), is in
[semantic-agent-agents-design.md](semantic-agent-agents-design.md).

Not built yet: following `owl:imports`, refreshing a running endpoint when a proposal is
accepted (run `endpoint up` again), undo, and the agents themselves (LLM providers, the agent
loop, the agent registry). This section is updated as each stage lands.

## 13. Open questions

- **Imports.** `owl:imports` is recorded but not followed, so an ontology that extends another
  (CRM-ACA on CIDOC-CRM) must have both declared in the manifest. Whether to fetch imports
  automatically, and from where, is undecided.
- **Converter gaps.** py-horned-owl's RDF writer drops part of an n-ary `DisjointClasses`
  statement; we restore it for named classes. Other gaps may exist for rarer constructs. It can
  also only write RDF as RDF/XML, so an ontology in an OWL-only format that has a property whose
  IRI ends in a name XML does not allow (for example `.../property/123`) fails to convert, with
  an error. Files already in an RDF format are not affected.
- **Default graph.** Whether the server should treat the union of all named graphs as the default
  graph, so that queries without a `GRAPH` clause see every ontology.
- **Class core coverage.** How often real ontologies (CIDOC-CRM in particular) force the flat
  fallback, and whether fields should come from domains, from restrictions, or both.
- **Trial checks.** What a trial snapshot should verify beyond "loads and builds" before a
  reasoner is available.
