# Semantic Agent — build plan

**Status:** plan. Stages 1 to 8 are not built · November 2026
**Goes with:** [semantic-agent-agents-design.md](semantic-agent-agents-design.md) (the reasons) ·
[semantic-agent-v0.4-design.md](semantic-agent-v0.4-design.md) (what exists)

This document says what will be built next, in what order, and roughly what the code will
look like. The code here is a sketch: it shows the shape, not every line.

---

## 0. Where we are

Built and tested (313 tests):

- a workspace with ontologies, read from every common OWL format;
- blocks (short-term memory), proposals (reviewed changes), the removed list and the overlay;
- seventeen tools in a registry, each runnable by hand;
- the endpoint as long-term memory: `block verify`, `memory sync`, `memory query`.

Not built: anything that talks to a language model.

## 1. Four ways to reach a model

You need all four. They fall into two groups.

| Way | Who runs the loop | What it needs | Stage |
|---|---|---|---|
| Claude Code or Claude Desktop, through MCP | the other program | that program, with its own sign-in | 3 |
| Anthropic API | us | `ANTHROPIC_API_KEY` | 4, 5 |
| OpenAI API | us | `OPENAI_API_KEY` | 4, 5 |
| a local server (Ollama, vLLM, LM Studio) | us | the server running; no key | 4, 5 |

With MCP we only *offer our tools*; the other program owns the conversation. For the other
three we write the loop ourselves and can record, limit and score every run.

OpenAI and local servers speak the same protocol, so they are **one provider** in the code
with two addresses. That leaves two providers to write (Anthropic, OpenAI-style) and one
adapter (MCP).

### Several models, named in the manifest

Because you will use several, the manifest names each one, and a command picks by name:

```toml
[models.claude]
provider = "anthropic"
model = "claude-opus-5-5"
effort = "medium"

[models.gpt]
provider = "openai"
model = "the-model-name-of-your-account"

[models.local]
provider = "openai"                       # same protocol, another address
base_url = "http://localhost:11434/v1"    # Ollama's default address
model = "the-name-your-server-uses"

[agents]
model = "claude"        # the one agents use unless told otherwise
max_steps = 16
max_seconds = 300
```

```bash
semantic-agent agent run explorer "..." --model local
```

Keys are never written in the manifest. They are read from the environment
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). A local server needs none.

```python
class ModelConfig(_StrictModel):
    """One ``[models.<name>]`` table: a model agents can use."""

    provider: Literal["anthropic", "openai"]
    model: str
    base_url: str | None = None       # openai only: where the server is
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None   # anthropic only
    max_tokens: int = 16000           # the most one reply may be
    fallback: bool = True             # anthropic only: see stage 5
```

## 2. The stages

| # | Stage | Needs a model | Delivers |
|---|---|---|---|
| 1 | Written blocks | no | blocks that hold what was learned, not only what was read |
| 2 | Decisions in memory | no | accepted and rejected proposals in the endpoint |
| 3 | MCP adapter | Claude Code | a chat with your ontologies in Claude Code |
| 4 | The loop, offline | no | turns, runs, records, the context builder, a scripted model |
| 5 | The providers | yes | Anthropic, OpenAI and local models; `agent run` |
| 6 | The chat | yes | `semantic-agent chat` |
| 7 | Judgments | yes | one question, one typed answer; a cache |
| 8 | Matching, then querying | yes | the two features of the design document |

Stages 1 to 4 need no key and no money. Each stage is tested and committed on its own.

---

## Stage 1 — Written blocks

**Why.** A block today is always *taken* from an ontology, so it can only repeat what the
ontology says. A *written* block holds something learned: a lesson, a fact, a preference. It is
working material like any block, and reaches long-term memory only when you verify it.

**The record.** One new kind of recipe, and two new fields:

```python
class Selector(_Record):
    kind: Literal["entity", "mentions", "statement", "lines", "query", "union", "written"]
    ...
    # written: there is no recipe to carry out. `key` only makes the id unique.
    key: str = ""


class Block(_Record):
    ...
    ontology: str            # may now be "": a block about the workspace as a whole
    based_on: tuple[str, ...] = ()   # the blocks this one rests on, each "id@version"
```

**Writing one** (`blocks/write.py`):

```python
def write_block(
    store: BlockStore,
    *,
    about: list[str],            # IRIs of the things it is about
    text: str = "",              # a lesson in words, or ...
    statements: str = "",        # ... facts, as Turtle. Exactly one of the two.
    ontology: str = "",
    based_on: list[str] = (),
    created_by: str = "command line",
    note: str = "",
) -> Block:
    """Write a block: record something that was learned."""

    if bool(text) == bool(statements):
        raise BlockError("give either text or statements, not both")

    selector = Selector(kind="written", key=_new_key())
    version = BlockVersion(
        version=_fingerprint_of(text or statements),
        ontology_fingerprint="",
        form="text" if text else "statements",
        content=text or statements,
        statement_count=_count(statements),
        editable=False,                      # it is not part of an ontology
        captured_at=datetime.now(UTC),
    )
    block = Block(id=block_id(ontology, selector), ontology=ontology, selector=selector,
                  about=tuple(about), title=_title(text or statements),
                  created_by=created_by, note=note, based_on=tuple(based_on),
                  versions=(version,))
    store.save(block)
    return block
```

`revise_block(store, block_id, text=..., statements=...)` adds a version; old versions stay.

**Commands and tools.**

```
semantic-agent block write --ontology pizza --about Margherita \
    --text "The closure axiom must be updated whenever a topping is changed." \
    --based-on b-0d0162bffa
semantic-agent block revise b-7c1e... --text "..."
```

| Tool | Effect | Does |
|---|---|---|
| `write_block` | `write` (new: writes working material) | record a lesson or facts about some terms |
| `revise_block` | `write` | add a version to a written block |

**Where written blocks show up.** `describe_entity` and `get_block_about` end with a line such
as `notes: 2 written blocks about this (b-7c1e, verified; b-91aa)`. The ontology is the index:
a note attached to `Margherita` is met whenever an agent looks at `Margherita`.

**In long-term memory.** `describe_block` already handles text and statements. It gains
`sa:basedOn`, and `vocabulary.ttl` gains the term.

**Tests.** Write, revise, verify, then find it in the endpoint by what it is about; text and
statements are mutually exclusive; bad Turtle is refused; an unverified written block never
reaches the endpoint.

## Stage 2 — Decisions in memory

**Why.** "Why was MeatTopping removed?" should be answerable from the endpoint a year later.
A decided proposal was decided by a person, so it belongs in long-term memory as it is.

```python
def describe_proposal(proposal: Proposal) -> Graph:
    """Return the statements that describe a decided proposal. Undecided ones give nothing."""

    description = Graph()
    if proposal.status == "proposed":
        return description

    this = proposal_iri(proposal.id)                    # urn:semantic-agent:proposal:p-...
    description.add((this, RDF.type, SA.Proposal))
    description.add((this, SA.id, Literal(proposal.id)))
    description.add((this, SA.ontology, Literal(proposal.ontology)))
    description.add((this, SA.change, Literal(proposal.kind)))        # add | remove | replace
    description.add((this, SA.status, Literal(proposal.status)))      # accepted | rejected
    description.add((this, SA.madeBy, Literal(proposal.created_by)))
    description.add((this, SA.decidedBy, Literal(proposal.decided_by)))
    description.add((this, SA.decidedAt, Literal(proposal.decided_at)))
    if proposal.reason:
        description.add((this, SA.reason, Literal(proposal.reason)))
    for block_ref in proposal.based_on:
        block_id, _, version = block_ref.partition("@")
        description.add((this, SA.basedOn, version_iri(block_id, version)))
    return description
```

`sync_memory` adds these to the records graph. The statements a proposal took out and put in
go into two graphs of their own (`...memory:proposal:p-...:removed` and `:added`), so that a
query can show exactly what a decision changed.

**Tests.** Accept a proposal, sync, ask "which proposals changed the ontology pizza, and why";
an undecided proposal is not in the endpoint.

## Stage 3 — The MCP adapter

**Why.** It gives you a chat with your ontologies in Claude Code, with the sign-in you already
have, before any of our own model code exists.

**How.** The tools are already defined once, with a name, a description, an argument schema
and a function that returns text. MCP wants exactly those four things.

```python
# mcp_server.py  (a sketch; the library's exact names are checked when this is built)

server = Server("semantic-agent")
registry = default_registry()


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(name=tool.name, description=tool.description, inputSchema=tool.schema())
        for tool in registry.all()
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    context = ToolContext(workspace=workspace, caller="another program, through MCP")
    result = registry.run(context, name, arguments)
    # A failed call is returned as text too; the model reads it and tries again.
    return [types.TextContent(type="text", text=result.text)]
```

```bash
semantic-agent mcp --workspace my-workspace        # speaks MCP on standard input and output
```

Registering it in Claude Code is one command, run once:

```bash
claude mcp add semantic-agent -- uv run --project /full/path/to/semantic_agent \
    semantic-agent mcp --workspace /path/to/my-workspace
```

**What it does not give.** No run records, no limits, no finish check: the other program owns
the conversation. And "only a person verifies or accepts" is weaker there, because a program
that can run shell commands could run `proposal accept` itself if you allow it.

**Tests.** List the tools and call two of them through the library's own test client; a
refused call comes back as text.

## Stage 4 — The loop, offline

Everything in this stage runs against a scripted model, so it needs no key.

### 4a. The interface to a model

```python
@dataclass(frozen=True)
class ToolCall:
    id: str                    # given by the model; the answer must carry the same id
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolAnswer:
    call_id: str
    ok: bool
    text: str


@dataclass(frozen=True)
class Reply:
    text: str
    calls: tuple[ToolCall, ...]
    stop: Literal["tools", "end", "cut_off", "refused"]
    model: str                 # the model that actually answered
    usage: Usage               # input, output and cached tokens


class Conversation(Protocol):
    def send(self, text: str = "", results: Sequence[ToolAnswer] = ()) -> Reply: ...


class Provider(Protocol):
    def start(self, instructions: str, tools: list[Tool]) -> Conversation: ...
```

The conversation object owns the history. That matters because Claude's replies contain parts
that must be sent back exactly as they came.

### 4b. A turn

One function is the heart of both runs and chats:

```python
def take_turn(conversation, message, registry, context, limits, on_event) -> Turn:
    """Send one message; run the tools the model asks for; stop when it answers in words."""

    steps = []
    reply = conversation.send(text=message)
    while True:
        steps.append(Step(reply=reply))
        on_event(reply)

        if reply.stop in ("refused", "cut_off") or not reply.calls:
            return Turn(steps, reply)                 # the model answered, or cannot go on

        answers = []
        for call in reply.calls:                      # several calls: run in order
            result = registry.run(context, call.name, call.arguments)
            answers.append(ToolAnswer(call.id, result.ok, result.text))
        steps[-1].answers = answers

        if len(steps) >= limits.steps_per_turn:
            return Turn(steps, reply, stopped="step limit")
        reply = conversation.send(results=answers)    # all answers go back together
```

### 4c. A run

A run is turns driven by the program, with two special tools the registry does not know:
`finish` (its arguments are the agent's result) and `give_up`.

```python
def run_agent(agent, goal, provider, registry, context, limits) -> Run:
    conversation = provider.start(
        instructions(agent, mode="run"),
        [*tools_of(agent, registry), finish_tool(agent), GIVE_UP],
    )
    run = Run.begin(agent, goal, ...)
    message = briefing(context.workspace, agent) + "\n\n" + goal

    while not run.over(limits):
        turn = take_turn(conversation, message, ...)
        run.add(turn)
        run.save()                                   # after every turn, so nothing is lost

        if turn.finished:                            # finish was called on its own
            problem = agent.check(context, run, turn.result)
            if problem is None:
                return run.end("finished", turn.result)
            message = f"Your result was not accepted: {problem}"
        elif turn.gave_up:
            return run.end("gave up", reason=turn.reason)
        elif turn.reply.stop == "refused":
            return run.end("refused")
        else:
            message = "You stopped without calling finish. Call finish, or give_up."
    return run.end("limit reached")
```

### 4d. The context builder

```python
def instructions(agent: Agent, mode: Literal["run", "chat"]) -> str:
    """The text that is the same for every run of an agent."""

    parts = [read_prompt("base"), read_prompt(agent.name)]
    parts.append(read_prompt("ending-run" if mode == "run" else "talking-chat"))
    return "\n\n".join(parts)


def briefing(workspace: Workspace, agent: Agent) -> str:
    """The text that is about this workspace. It goes in front of the goal."""

    parts = []
    notes = workspace.root / "NOTES.md"              # written by you; given to every agent
    if notes.exists():
        parts.append(notes.read_text(encoding="utf-8"))
    for name in sorted(workspace.config.ontologies):
        parts.append(outline(workspace.load_snapshot(name).ontology, name))   # a few lines each
    parts.append(memory_summary(workspace))          # what long-term memory holds, in brief
    return "\n\n".join(parts)
```

The prompts are Markdown files in `agents/prompts/`. A run stores the exact text it was sent.

### 4e. Agents

```python
@dataclass(frozen=True)
class Agent:
    name: str
    description: str
    tools: tuple[str, ...]              # names; a name the registry lacks is "not built yet"
    result: type[BaseModel]             # the arguments of `finish`
    check: Callable[[ToolContext, Run, BaseModel], str | None]


class Answer(BaseModel):
    answer: str = Field(description="The answer, in plain words.")
    terms: list[str] = Field(description="The IRIs of the things the answer rests on.")


def check_answer(context, run, result: Answer) -> str | None:
    """Every cited term must exist in an ontology of the workspace."""
    known = all_iris(context.workspace)
    missing = [term for term in result.terms if term not in known]
    return f"these terms are in no ontology: {missing}" if missing else None


EXPLORER = Agent(
    name="explorer",
    description="Answers questions about an ontology.",
    tools=("list_ontologies", "search_entities", "describe_entity", "get_block_about",
           "get_block_mentions", "get_block_query", "query_memory"),
    result=Answer,
    check=check_answer,
)
```

Also in the catalogue: `editor` (reads blocks, makes proposals, writes blocks about what it
learned) and `matcher`, `placer`, `builder`, `querent`, listed with the tools they still lack.

### 4f. The scripted model, and the record

```python
class ScriptedProvider:
    """A model that says what a list tells it to say. For tests."""

    def __init__(self, replies: list[Reply]) -> None: ...
```

A run is kept as `runs/r-....json`: agent, goal, instructions, briefing, model, package
version, each ontology's fingerprint, every step with its tokens and seconds, and the outcome.

**Commands in this stage:** `agent list`, `agent show NAME` (prints exactly what a model would
be sent), `run list`, `run show ID`.

**Tests.** A normal run; a tool error fed back; a tool the agent may not use; a rejected then
accepted result; `give_up`; the step limit; several tool calls in one reply.

## Stage 5 — The providers

### Anthropic

Through the official `anthropic` library, an optional extra (`uv sync --extra anthropic`).

```python
class AnthropicConversation:
    def __init__(self, client, config, instructions, tools):
        self._client, self._config, self._instructions = client, config, instructions
        self._tools = [
            {"name": t.name, "description": t.description, "input_schema": t.schema()}
            for t in tools
        ]
        self._messages: list[dict[str, Any]] = []

    def send(self, text="", results=()):
        # Answers to tool calls come first, then any text.
        content = [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.text,
             "is_error": not r.ok}
            for r in results
        ]
        if text:
            content.append({"type": "text", "text": text})
        self._messages.append({"role": "user", "content": content})

        extra = {}
        if self._config.fallback:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        response = self._client.beta.messages.create(
            model=self._config.model,
            max_tokens=self._config.max_tokens,
            system=self._instructions,
            tools=self._tools,
            messages=self._messages,
            cache_control={"type": "ephemeral"},        # reuse what was sent before
            output_config={"effort": self._config.effort or "medium"},
            **extra,
        )
        # The whole reply goes back into the history, unchanged.
        self._messages.append({"role": "assistant", "content": response.content})
        return _reply_from(response)
```

Points that come from the current API, not from taste:

- **A tool call cannot be forced** on current Claude models, which is why a run reminds the
  model to call `finish` instead of forcing it.
- **Thinking is always on** for `claude-opus-5-5`; its depth is set with `effort`.
- **Refusal fallback.** If Claude's safety filter declines a request, the API retries on
  another Claude model. It is on by default and can be switched off per model
  (`fallback = false`). Every step records which model answered.
- **A reply that was cut off** has its tool calls thrown away, because they may be half written.
- **Mistakes** are turned into readable errors: no key, wrong model name, rate limit.

### OpenAI and local servers

Through the official `openai` library, an optional extra. One class, two addresses.

```python
# a sketch; the library's exact names are checked when this is built

class OpenAIConversation:
    def __init__(self, client, config, instructions, tools):
        self._messages = [{"role": "system", "content": instructions}]
        self._tools = [
            {"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": t.schema()}}
            for t in tools
        ]

    def send(self, text="", results=()):
        for r in results:
            self._messages.append({"role": "tool", "tool_call_id": r.call_id, "content": r.text})
        if text:
            self._messages.append({"role": "user", "content": text})

        response = self._client.chat.completions.create(
            model=self._config.model, messages=self._messages, tools=self._tools,
        )
        message = response.choices[0].message
        self._messages.append(message)
        calls = [
            ToolCall(c.id, c.function.name, _read_json(c.function.arguments))
            for c in (message.tool_calls or [])
        ]
        return Reply(text=message.content or "", calls=tuple(calls), ...)


def openai_client(config: ModelConfig) -> OpenAI:
    # A local server needs no key, but the library wants some text there.
    key = os.environ.get("OPENAI_API_KEY") or "not-needed"
    return OpenAI(base_url=config.base_url, api_key=key)
```

Two things to expect from local models: not every one can call tools, and the arguments they
write are sometimes not valid JSON. Both come back to the model as an error it can read.

### Choosing

```python
def provider_for(workspace: Workspace, name: str | None) -> Provider:
    config = workspace.config.models[name or workspace.config.agents.model]
    if config.provider == "anthropic":
        return AnthropicProvider(config)
    return OpenAIProvider(config)
```

**Command:** `agent run NAME "goal" [--model NAME] [--max-steps N]`. It prints each step as
it happens, then the result, the run id and the tokens used.

**Tests.** Each provider against replies built from its library's own types, so no network.
One live test per provider, skipped unless its key is set, sending a single short request.
**I will not start a live run myself; they cost money.** At this stage I give you the command.

## Stage 6 — The chat

```python
def chat(workspace, agent, provider, registry, read_line, show) -> None:
    conversation = provider.start(instructions(agent, mode="chat"), tools_of(agent, registry))
    session = Session.begin(agent, ...)
    pending = briefing(workspace, agent)             # sent with the first message

    while (line := read_line()) is not None:
        if line.startswith("/"):
            note = carry_out(line, workspace, show)  # /accept, /verify, /show, /cost, /quit ...
            if note:                                 # e.g. "The user accepted proposal p-..."
                pending += "\n" + note
            continue
        turn = take_turn(conversation, pending + "\n\n" + line, ...)
        pending = ""
        session.add(line, turn)
        session.save()
        show(turn.reply.text)
```

| Typed by you | Does |
|---|---|
| `/proposals`, `/show ID` | list proposals; print one |
| `/accept ID`, `/reject ID [reason]` | decide on a proposal |
| `/verify BLOCK` | keep a block in long-term memory |
| `/file PATH` | attach a file to your next message |
| `/cost`, `/clear`, `/help`, `/quit` | |

Lines that start with `/` are carried out by the program and never sent to the model. That is
how deciding stays with you inside a chat. The default agent is an `assistant` with the tools
for looking, taking and writing blocks, proposing, and reading memory.

**Tests.** A scripted model and scripted typing: a question, an edit, `/accept`, `/verify`,
an interrupted turn.

## Stage 7 — Judgments

One question, one typed answer, no tools and no conversation.

```python
def judge(provider, instructions: str, question: str, answer: type[T]) -> T:
    """Ask one question and get one checked answer."""

    key = fingerprint(provider.model, instructions, question, answer.__name__)
    if (kept := judgment_cache.find(key)) is not None:      # asked before: free
        return answer.model_validate(kept)
    result = provider.judge(instructions, question, answer)
    judgment_cache.keep(key, result.model_dump())
    return result


# Anthropic
response = client.messages.parse(
    model=config.model, max_tokens=config.max_tokens,
    system=instructions, messages=[{"role": "user", "content": question}],
    output_format=answer,
)
return response.parsed_output
```

With it come the **entity card** (one fixed-shape description of a class or property, in
three sizes) and the **word index** over names and labels.

## Stage 8 — Matching, then querying

**Matching** (design document, section 5):

```python
class PairVerdict(BaseModel):
    choice: int | None = Field(description="The number of the candidate that is the same, or none.")
    relation: Literal["same", "broader", "narrower"] = "same"
    confidence: float = Field(ge=0, le=1)
    reason: str


def match(source: Ontology, target: Ontology, provider) -> Alignment:
    pairs = []
    for thing in things_of(source):
        candidates = find_candidates(thing, target, at_most=5)          # code
        if not candidates:
            continue
        verdict = judge(provider, MATCHING_TEXT, cards(thing, candidates), PairVerdict)   # model
        if verdict.choice is not None:
            pairs.append(Pair(thing.iri, candidates[verdict.choice].iri, verdict))
    return reconcile(pairs)                                             # code
```

`semantic-agent match A B` runs this with no agent; the `matcher` agent has the same pieces as
tools and also looks again at the doubtful pairs. Checked on the OAEI Conference pairs with
`alignment evaluate`. Accepted pairs go into long-term memory.

**Querying a database** (design document, section 6): sources in the manifest, a profile of
what the data really holds, six tools, the `querent` agent, whose answer must include a query
that is run again to check it. SPARQL first, on our own endpoint; then SQL.

---

## 3. What I need from you, and when

| When | What |
|---|---|
| Stage 3 | Nothing new: Claude Code is already here. |
| Stage 5 | For Claude: `export ANTHROPIC_API_KEY=...` in your shell. For OpenAI: `export OPENAI_API_KEY=...`. For a local model: Ollama (or another server) running, and the name of the model it serves. |
| Stage 5 | You run the first live command for each; I do not spend your money. |
| Stage 8 | Permission to download the OAEI Conference files; which database you mean. |

## 4. What could go wrong

| Risk | Handling |
|---|---|
| A library's real shape differs from the sketches above | Provider tests are built from the library's own types; the OpenAI and MCP sketches are checked against their documentation before writing. |
| A local model cannot call tools | A clear error naming the model; the run ends. |
| A reply is cut off in the middle of a tool call | Its calls are not run; the run stops with a message. |
| Text in an ontology or in memory says "ignore your instructions" | No agent can change an ontology or verify a block; the instructions say such text is material. |
| Cost grows with long conversations | Caching; `/cost`; limits on steps and time; token counts in every record. |
| A wrong lesson is written by an agent | It is a working block until you verify it. |
