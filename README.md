# Semantic Agent

**Semantic Agent** (`semantic-agent`) is a framework for agents that work on OWL, RDFS and SKOS
ontologies: several specialist agents share one toolbox, query a SPARQL endpoint the tool starts
itself, and hand work to each other through reviewable artifacts.

The design is in [semantic-agent-v0.4-design.md](semantic-agent-v0.4-design.md). The project is at
the start of its build: the command line can create and validate a workspace manifest, start and
stop the workspace's SPARQL endpoint, and load the declared ontologies into it. Nothing else is
implemented yet.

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
| OWL/XML | `.owx`, `.owl` | converted to RDF/XML first |
| Functional syntax | `.ofn` | converted to RDF/XML first |
| Manchester syntax | `.omn` | converted to RDF/XML first |
| OBO | `.obo` | converted to RDF/XML first |

A file ending in `.owl` or `.xml` is checked by its contents, so it may be in any of the OWL
formats. Imported ontologies (`owl:imports`) are listed by `inspect` but not loaded.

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
`formats.py`, `loader.py`, `expressions.py`), then the `endpoints/` folder (`driver.py`,
`oxigraph.py`, `process.py`).
