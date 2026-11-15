# Semantic Agent

**Semantic Agent** (`semantic-agent`) is a framework for agents that work on OWL, RDFS and SKOS
ontologies: several specialist agents share one toolbox, query a SPARQL endpoint the tool starts
itself, and hand work to each other through reviewable artifacts.

The design is in [semantic-agent-v0.4-design.md](semantic-agent-v0.4-design.md). The project is at
the start of its build: the package installs, and the command line can create and validate a
workspace manifest. Nothing else is implemented yet.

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

## Develop

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

Commit `uv.lock` together with any change to `pyproject.toml`.
