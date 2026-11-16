# Semantic Agent

**Semantic Agent** (`semantic-agent`) is a framework for agents that work on OWL, RDFS and SKOS
ontologies: several specialist agents share one toolbox, query a SPARQL endpoint the tool starts
itself, and hand work to each other through reviewable artifacts.

The design is in [semantic-agent-v0.4-design.md](semantic-agent-v0.4-design.md). The planned way of
changing ontologies, through recorded *blocks*, is in
[semantic-agent-blocks-design.md](semantic-agent-blocks-design.md).

What works today:

- create and check a workspace (`init`, `status`);
- read OWL 1 and OWL 2 ontologies in every common file format (`inspect`);
- build a Python class, with a JSON Schema, for every ontology class (`schema`);
- write an ontology and its accepted changes as one OWL file (`export`);
- take, keep and list blocks, the recorded pieces of an ontology (`block`);
- start a SPARQL endpoint and load the ontologies into it (`endpoint up`).

Not built yet: proposing and accepting changes, and the agents themselves.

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

Create a workspace and check its manifest:

```bash
uv run semantic-agent init --workspace my-workspace
uv run semantic-agent status --workspace my-workspace
```

`init` writes a starter `semantic-agent.toml` and refuses to replace an existing one unless
`--force` is given. `status` validates the manifest, lists the declared ontologies and endpoints,
and exits with status 1 if the manifest is invalid or an ontology file is missing. Both commands
default to the current directory.

List the classes and properties found in a declared ontology (no endpoint needed):

```bash
uv run semantic-agent inspect people --workspace my-workspace
```

Show the JSON Schema of the Python class that is generated for one ontology class:

```bash
uv run semantic-agent schema people Author --workspace my-workspace
```

Start the workspace's SPARQL endpoint, query it, and stop it:

```bash
uv run semantic-agent endpoint up --workspace my-workspace
curl -H 'Accept: application/sparql-results+json' \
     --data-urlencode 'query=SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }' \
     http://127.0.0.1:7878/query
uv run semantic-agent endpoint status --workspace my-workspace
uv run semantic-agent endpoint down --workspace my-workspace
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
files next to it:

| File | Holds |
|---|---|
| `ontologies/people.owl` | the original; never modified |
| `ontologies/people.accepted.ttl` | the *overlay*: statements that were added, as Turtle |
| `ontologies/people.removed.json` | the *removed list*: statements that were taken out |

Every command reads the ontology as the original, minus the removed list, plus the overlay, and
the fingerprint shown by `inspect` covers all three files. Deleting the two extra files undoes
every change.

The commands that propose and accept changes are not built yet, so for now these files only
exist if you write them by hand. A removed list that takes out one statement looks like this:

```json
{
  "removals": [
    {
      "kind": "statement",
      "subject": "http://example.org/people#Author",
      "predicate": "http://www.w3.org/2000/01/rdf-schema#subClassOf",
      "object": "http://example.org/people#Person"
    }
  ]
}
```

## Blocks

A block is a recorded piece of an ontology: something small enough to read, cite and, later,
rewrite. Take one in any of four ways:

```bash
uv run semantic-agent block get people --about Author       --workspace my-workspace
uv run semantic-agent block get people --mentions Author    --workspace my-workspace
uv run semantic-agent block get people --lines 12-20        --workspace my-workspace
uv run semantic-agent block get people --query "SELECT ..." --workspace my-workspace
```

`--about` gives everything the ontology says about one thing, `--mentions` the statements
elsewhere that refer to it, `--lines` a span of the ontology's file, and `--query` the result of
a SPARQL query. Each block is printed and kept as a file in `my-workspace/blocks/`, with an id
such as `b-0d0162bffa`. The same request always gives the same id.

```bash
uv run semantic-agent block list             --workspace my-workspace
uv run semantic-agent block show b-0d0162bffa --workspace my-workspace
uv run semantic-agent block refresh b-0d0162bffa --workspace my-workspace
uv run semantic-agent block combine b-0d0162bffa b-1843dad7b1 --workspace my-workspace
```

`refresh` fetches a block again; if the ontology now says something different, the new content is
added as a new version and the old one is kept. These commands only read the ontology. Keep the
`blocks/` folder under version control together with the workspace.

## Export

To get the ontology and its accepted changes as one OWL file, for Protégé or to share:

```bash
uv run semantic-agent export people --to people-full.ttl --workspace my-workspace
```

The format follows the file ending: `.ttl` (Turtle), `.owl` or `.rdf` (RDF/XML), `.nt`, `.jsonld`.
The file is written with rdflib and then read back to confirm it holds the same ontology. Its
content is complete, but its layout is rdflib's: comments and the order of statements in the
original file are not kept. An existing file is only replaced with `--force`, and the ontology's
own files are never written over. Prefer `.ttl`: RDF/XML cannot hold a property whose IRI ends in
something that is not a legal XML name (for example `.../property/123`).

## The endpoint

The endpoint is an [Oxigraph](https://github.com/oxigraph/oxigraph) server, installed by
`uv sync`. It keeps running after `endpoint up` returns. Its store, pid file and log live in
`my-workspace/.semantic-agent/endpoints/<name>/`, and the store is kept when the endpoint stops.
Linux and macOS only.

## Develop

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

Run these from the project root; `pytest` only finds the tests from there.

Commit `uv.lock` together with any change to `pyproject.toml`.

## Code style

The code is written to be read. Every file starts by saying what it is for and how its parts fit
together, each step has a comment explaining what it does and why, and the obvious construct is
preferred over the compact one. Please keep new code in the same style.

A good reading order: `workspace.py`, `cli.py`, then the `ontology/` folder (`records.py`,
`formats.py`, `graph.py`, `loader.py`, `expressions.py`, `classes.py`, `snapshot.py`,
`export.py`, `formulas.py`, `removals.py`), then the `blocks/` folder (`model.py`, `select.py`, `fetch.py`, `store.py`),
then the `endpoints/` folder (`driver.py`,
`oxigraph.py`, `process.py`).
