# Semantic-Agent

[![Test](https://github.com/Semantic-Agent/Semantic-Agent/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Semantic-Agent/Semantic-Agent/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/semantic-agent)](https://pypi.org/project/semantic-agent/)
[![Python versions](https://img.shields.io/pypi/pyversions/semantic-agent)](https://pypi.org/project/semantic-agent/)
[![Licence](https://img.shields.io/pypi/l/semantic-agent)](https://github.com/Semantic-Agent/Semantic-Agent/blob/main/LICENSE)
[![arXiv 2612.47277](https://img.shields.io/badge/arXiv-2612.47277-b31b1b)](https://arxiv.org/abs/2612.47277)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://semantic-agent.github.io/Semantic-Agent/)

[Paper](https://arxiv.org/abs/2612.47277) ·
[Source code](https://github.com/Semantic-Agent/Semantic-Agent) ·
[Evaluation datasets](https://github.com/Semantic-Agent/semantic-agent-eval) ·
[Supplementary figures](https://semantic-agent.github.io) ·
[Raw evaluation results](https://github.com/Semantic-Agent/semantic-agent-benchmark-result)

`semantic-agent` is a command-line tool in which language models work on OWL, RDFS and SKOS
ontologies. With it you can ask questions about an ontology, change it, match it with another
one, and find out where a new concept belongs.

The tool never edits your ontology files. A change is first a *proposal* that shows which
statements would go in and which would come out, and you accept or reject it. Every run of a
model is recorded, so you can read later what it looked at and why it decided as it did.

It works with Claude, with models at OpenAI, and with a model on a server of your own, such as
vLLM. Much of it needs no model at all.

This is a beta (0.1.0b2): commands and file formats may still change.

## What you can do with it

| You want to | Use | Needs a model |
|---|---|---|
| look into an ontology | `search`, `describe`, `tree`, `inspect` | no |
| talk about your ontologies, and have them changed | `chat` | yes |
| give one task, from a script or another program | `-p "..."` | yes |
| change an ontology by hand, with a record of every change | `propose`, `proposal` | no |
| match two ontologies | `alignment`, and the agents `matcher` and `large-matcher` | only for pairs whose names differ |
| find subclass statements an ontology may lack | `subsumption` | to judge what it finds |
| find where a new concept belongs | the agent `placer` | yes |
| ask in SPARQL | `endpoint`, `memory` | no |
| use all this from Claude Code or Claude Desktop | `mcp` | that program's own |

## Install

You need Linux and [uv](https://docs.astral.sh/uv/getting-started/installation/), which brings
the right Python (3.12 or newer) if you do not have it.

```bash
uv tool install "semantic-agent[anthropic,openai,mcp]"
semantic-agent --version
```

The words in the square brackets are optional parts. Take those you need:

| Part | For |
|---|---|
| `anthropic` | Claude, with a key for Anthropic's API |
| `openai` | a model at OpenAI, or on a server of your own that speaks OpenAI's protocol |
| `mcp` | using the tools from Claude Code, and using the `claude` or `codex` program as the model |
| `chatgpt` | a model of your ChatGPT plan |

To add a part later, run the same command with that part in the brackets. `uv tool upgrade
semantic-agent` brings a newer version.

## First steps

None of these steps needs a model or a key.

**1. Make a folder your project.** Put an ontology into a new folder, here a very small one:

```bash
mkdir my-project && cd my-project
cat > library.ttl <<'END'
@prefix :     <http://example.org/library#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://example.org/library> a owl:Ontology .
:Person a owl:Class ; rdfs:label "Person"@en .
:Author a owl:Class ; rdfs:label "Author"@en ; rdfs:subClassOf :Person .
:Work a owl:Class ; rdfs:label "Work"@en .
:Book a owl:Class ; rdfs:label "Book"@en ; rdfs:subClassOf :Work .
:writtenBy a owl:ObjectProperty ; rdfs:label "written by"@en ; rdfs:domain :Work ; rdfs:range :Author .
END
semantic-agent init
semantic-agent add library.ttl
```

`init` makes one hidden folder, `.semantic-space/`, where the tool keeps its own files. `add`
copies your ontology into it. From then on the tool works from its copy.

**2. Look at the ontology.**

```bash
semantic-agent tree library
```

```
Person
  Author
Work
  Book
```

`semantic-agent describe library Author` says what it holds about one class, and `semantic-agent
search library author` finds things by the words of their names.

**3. Propose a change.** Write the new statements into a file, and propose to add them:

```bash
echo ':Essay a owl:Class ; rdfs:label "Essay"@en ; rdfs:subClassOf :Work .' > essay.ttl
semantic-agent propose add library essay.ttl
```

```
Proposal p-07ed63445a  (proposed)
  ontology: library
  change:   add new statements
  ...
Nothing has been changed yet.
  to accept: semantic-agent proposal accept p-07ed63445a
  to reject: semantic-agent proposal reject p-07ed63445a
```

**4. Accept it, and write the result to a new file.** Your proposal has another id; use that one:

```bash
semantic-agent proposal accept p-07ed63445a
semantic-agent export library --to library-new.ttl
```

`library-new.ttl` has the class Essay. `library.ttl` is as it was.

## Choose a model

Claude is used unless you say otherwise. Put your key into your shell; never write it into a
file of the project:

```bash
export ANTHROPIC_API_KEY=...     # or OPENAI_API_KEY for a model at OpenAI
semantic-agent models            # the models you can use, and whether each can be reached
```

For a model on your own server, say where it is in the project's file
`.semantic-space/models.toml`, which `init` has written. It has a table for this already:

```toml
[models.local]
provider = "openai-compatible"
base_url = "http://localhost:8000/v1"
model = "the-name-the-server-uses"
```

Then make it the usual model of the project, in `.semantic-space/config.toml`:

```toml
[agents]
model = "local"
```

`--model NAME` names another model for one command. The same two files in `~/.semantic-agent/`
hold for all your projects; what a project says itself wins.

**To keep everything on your own server,** make it the usual model, as above. For one run of an
agent, `--model local` is enough too: if the agent asks for a second opinion, it asks the same model.
Only if your settings name another model for that (`judge_model`) does a question go there, and a
line says so before the run starts.

You can also use a [ChatGPT plan](https://github.com/Semantic-Agent/Semantic-Agent/blob/main/MANUAL.md#use-your-chatgpt-plan-in-the-terminal), or the
[`claude` or `codex` program](https://github.com/Semantic-Agent/Semantic-Agent/blob/main/MANUAL.md#use-the-claude-or-the-codex-program-as-the-model) on your
machine. Check first that the terms of your plan allow it.

## Work with a model

**Talk with the assistant.** It looks things up, answers, and proposes changes. Each proposal is
put to you in the chat: accept, reject, or later.

```bash
semantic-agent chat
```

**Give it one task.** It works by itself and ends with an answer. Nothing is accepted in this mode:

```bash
semantic-agent -p "Which classes of library describe people?"
```

**Run an agent.** Each is made for one kind of work:

| Agent | What it does | Example |
|---|---|---|
| `explorer` | answers a question | `semantic-agent agent run explorer "What can be written by an author?"` |
| `editor` | turns a wish into proposals | `semantic-agent agent run editor "Add a class for poems, below Work."` |
| `placer` | finds where a new concept belongs, and proposes it there | `semantic-agent agent run placer "Place 'Novel' in library."` |
| `matcher` | matches two ontologies | `semantic-agent agent run matcher "Match library with shop."` |
| `large-matcher` | matches two large ontologies, a part at a time, and keeps notes | `semantic-agent agent run large-matcher "Match mouse with human."` |

`semantic-agent run list` shows the runs, and `semantic-agent run show ID` one of them, step by
step.

**From Claude Code.** Register your project once, then ask in Claude Code (this needs the part
`mcp`):

```bash
claude mcp add semantic-agent -- semantic-agent mcp --project /full/path/to/my-project
```

## Match two ontologies

The result is an *alignment*: a list of pairs, each with its relation (the same, narrower,
broader), how it was found, and how sure that is. Which way to take depends on your ontologies:

| Your case | Command |
|---|---|
| equal names are enough, no model | `semantic-agent alignment match A B --method words` |
| two small ontologies | `semantic-agent agent run matcher "Match A with B." --max-steps 80 --max-seconds 1800` |
| one or both have thousands of classes | `semantic-agent agent run large-matcher "Match A with B."` |
| the same fixed steps each time, no agent | `semantic-agent alignment match A B --method judgments`, or `--method grouped` for large ones |

`A` and `B` are the names of two ontologies in your project. Tell an agent in its task if you want
pairs that mean the same and no others. Then look at the pairs, take out what is wrong, and write
the file:

```bash
semantic-agent alignment list
semantic-agent alignment show a-8190207774
semantic-agent alignment remove a-8190207774 2             # the pair with number 2
semantic-agent alignment export a-8190207774 --to pairs.rdf
```

The ending of the file chooses its format: `.rdf` for the Alignment format that the Ontology
Alignment Evaluation Initiative (OAEI) uses, `.sssom.tsv` for an
[SSSOM](https://w3id.org/sssom/spec) table. That format asks for the licence of your pairs: add
`--license` with the address of its text.

## What happens to your data

- **Your ontology files are only read.** The tool works on a copy. It writes an ontology only where
  you tell it to, with `export`.
- **You decide.** In a chat you are asked before a proposal is accepted or a file of yours is
  changed. With `-p`, in an agent's run and through Claude Code, the tools that decide are not
  there. (Claude Code can also type commands itself; whether it may is for its own permission
  questions.)
- **Unless you say otherwise.** `chat --mode auto` lets the assistant do most of this at its own
  judgement, for that one chat. Each such decision is shown and recorded with its reason.
- **Files in the project folder.** The assistant may read the text files there, and write a new one,
  such as a report, without asking. It never writes over one that is there. For a file anywhere else
  it asks.
- **What a model is sent.** The names, labels and definitions it works on, whatever the tools
  return, and the files you attach or let it read. The command says first which model that is and
  which service it goes to.
- **Keys stay in your shell.** The tool writes no key into a file or a log, and the assistant never
  reads files that usually hold secrets, such as `.env` or those in `.ssh/`.
- **Everything is written down.** Proposals, decisions, alignments and runs are plain files in
  `.semantic-space/`, which you can keep under version control.

## Ontology files it reads

RDF/XML, Turtle, N-Triples, JSON-LD, OWL/XML, functional syntax, Manchester syntax and OBO.
Imported ontologies (`owl:imports`) are listed and not loaded.

## Known limits

- **Linux only for now.** It has not been tried on macOS, and it does not work on Windows.
- **Two runs can differ.** A language model may find other pairs, or answer in other words, when it
  is given the same task again. Look at what it found before you use it.
- **No reasoner.** The hierarchy is read from what the file states, not from what follows by logic.
- **Pairs cannot be accepted one by one yet.** Take the wrong ones out with `alignment remove`.
- **Two agents are not finished.** `agent list` also shows `builder` (tables and text into
  instances) and `querent` (questions to a database); they cannot run yet.
- **An ontology is known by its name.** If you take one out with `remove`, add the next under
  another name: proposals that were still open for the old one would count for the new one.

## More

- **[MANUAL.md](https://github.com/Semantic-Agent/Semantic-Agent/blob/main/MANUAL.md)** has every command with its options and examples.
- **[CHANGELOG.md](https://github.com/Semantic-Agent/Semantic-Agent/blob/main/CHANGELOG.md)** says what changed in each version.
- `semantic-agent --help`, and `--help` after any command, explain it in the terminal.
- Something is wrong? `semantic-agent --debug COMMAND` shows what the command does and where it
  stopped. Tell us in the [issues](https://github.com/Semantic-Agent/Semantic-Agent/issues). Read
  the log before you share it: it can hold names from your project.

## Cite

If you use Semantic-Agent in your work, please cite the paper:

```bibtex
@misc{wang_semantic-agent_2026,
  title = {Semantic-{Agent}: {A} {Framework} for {Ontology} {Engineering} with {LLM}-based {Agents}},
  shorttitle = {Semantic-{Agent}},
  url = {https://arxiv.org/abs/2612.47277},
  doi = {10.48550/arXiv.2612.47277},
  publisher = {arXiv},
  author = {Wang, Puyu and Lu, Yishun and Dong, Hang and Kurtz, Donna and De Roure, David},
  month = dec,
  year = {2026},
  note = {arXiv:2612.47277 [cs.AI]},
  keywords = {Computer Science - Artificial Intelligence, Computer Science - Computation and Language, Computer Science - Digital Libraries},
}
```

## Work on the code

```bash
git clone https://github.com/Semantic-Agent/Semantic-Agent
cd Semantic-Agent
uv sync
uv run semantic-agent --help
```

Run the four checks from the project's folder before you send a change:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The code is written to be read: each file starts by saying what it is for, and comments say what a
step does and why. Please keep it that way. The tests never ask a real model.
