"""Stand-ins for the ``claude`` and ``codex`` programs.

A model can be reached through one of these two programs
(``agents/program_provider.py``). No test may start the real ones: they
would send a request on the developer's own plan. So a test puts a stand-in
of the same name first on the ``PATH``, and the code under test starts that.

A stand-in is a real, separate program. It reads its command line and its
standard input as the real program does, starts the MCP server it is told
to start, uses it with the real MCP library, and prints events in the real
program's format. What its "model" says and does is fixed in advance by the
test, as a script: a list of runs, and for each run a list of steps.

    {"say": "Hello."}                               the model writes these words
    {"call": "list_ontologies", "arguments": {}}    the model calls this tool
    {"fail": "Not logged in"}                       the program reports a failure
    {"tokens": {"input_tokens": 500, ...}}          codex: the tokens to report at the
                                                    end of this run
    {"die": "something broke", "status": 3}         the program writes this as an
                                                    error and ends at once

Each time the stand-in is started it plays the next run of the script, and
writes down what it was given and what its tools answered, for the test to
look at (``Standin.seen``).

How a test uses it::

    standin = install(tmp_path, "claude", [[{"say": "Hello."}]])
    monkeypatch.setenv("PATH", standin.path_with_it_first())
    ...                                   # the code under test starts "claude"
    assert standin.seen("start")[0]["stdin"] == "Hi"
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The name our tools have for a program (``SERVER_NAME`` in program_provider.py).
SERVER = "semantic-agent"

# What the stand-ins report about themselves.
CLAUDE_MODEL = "claude-standin-1"
CLAUDE_SESSION = "session-1"
CODEX_THREAD = "thread-1"

# The tokens a stand-in reports. Claude Code reports them for each reply of
# the model: what was sent (in three parts) and what was written. Codex
# reports them once, at the end of a turn, and as a running total of the
# whole conversation: after the second run it reports twice these, and so on.
CLAUDE_USAGE = {
    "input_tokens": 100,
    "cache_read_input_tokens": 40,
    "cache_creation_input_tokens": 10,
    "output_tokens": 1,
}
CLAUDE_WRITTEN = 7  # output tokens, reported when a reply ends
CODEX_USAGE = {"input_tokens": 120, "cached_input_tokens": 30, "output_tokens": 9}

# The catalogue of models the codex stand-in prints for "codex debug models":
# for each model its id, the name it shows, and whether it is listed for
# choosing. The real catalogue has many more fields.
CODEX_CATALOGUE = [
    {"slug": "model-1", "display_name": "Model-1", "visibility": "list"},
    {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2-Sol", "visibility": "list"},
    {"slug": "gpt-6.1-terra", "display_name": "GPT-6.1 Terra", "visibility": "list"},
    {"slug": "gpt-reserve", "display_name": "GPT-Reserve", "visibility": "hide"},
]


@dataclass
class Standin:
    """A stand-in that a test has installed."""

    folder: Path  # holds the stand-in's files; its program is in the folder "bin"

    def path_with_it_first(self) -> str:
        """Return a ``PATH`` on which the stand-in is found before any real program."""

        return f"{self.folder / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"

    def seen(self, what: str) -> list[dict[str, Any]]:
        """Return what the stand-in wrote down, of one kind, in order.

        The kinds: "start" (a run began: ``argv``, ``stdin``, and the names
        of the ``variables`` of its environment), "tools"
        (the ``names`` its MCP server offered), "answer" (what a tool call
        gave back: ``failed`` and ``text``), "catalogue" (codex was asked
        for its models).
        """

        path = self.folder / "seen.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        notes = [json.loads(line) for line in lines]
        return [note for note in notes if note["what"] == what]


def install(folder: Path, name: str, script: list[list[dict[str, Any]]]) -> Standin:
    """Put a stand-in for the program ``name`` ("claude" or "codex") into ``folder``.

    ``script`` holds one list of steps for each time the program is started.
    """

    bin_folder = folder / "bin"
    bin_folder.mkdir(parents=True)
    (folder / "script.json").write_text(json.dumps(script), encoding="utf-8")
    program = bin_folder / name
    # The stand-in runs with the Python the tests run with, which has the
    # MCP library. Its first line says so ("#!" and the path of a program).
    program.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import program_standin\n"
        f"program_standin.main({name!r}, {str(folder)!r})\n",
        encoding="utf-8",
    )
    program.chmod(program.stat().st_mode | stat.S_IXUSR)  # may be started as a program
    return Standin(folder)


# ---------------------------------------------------------------------------
# What follows runs inside the stand-in, as a separate program.
# ---------------------------------------------------------------------------


def main(name: str, folder_text: str) -> None:
    """Play the next run of the script, as the program ``name`` would."""

    import anyio

    folder = Path(folder_text)

    # "codex debug models" prints the catalogue of models, and is no run.
    if name == "codex" and sys.argv[1:] == ["debug", "models"]:
        _note(folder, {"what": "catalogue"})
        print(json.dumps({"models": CODEX_CATALOGUE}))
        return

    message = sys.stdin.read()
    # Of the environment only the names of its variables are written down, never a value.
    _note(
        folder,
        {"what": "start", "argv": sys.argv[1:], "stdin": message, "variables": sorted(os.environ)},
    )

    # Which run is this? A small file counts them.
    counter = folder / "runs"
    number = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(number + 1))
    script = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    steps = script[number] if number < len(script) else []

    # A program that fails before it does anything.
    if steps and "die" in steps[0]:
        print(steps[0]["die"], file=sys.stderr)
        sys.exit(steps[0].get("status", 1))

    play = _play_claude if name == "claude" else _play_codex
    anyio.run(play, folder, steps, number + 1)


def _note(folder: Path, note: dict[str, Any]) -> None:
    """Write one thing down for the test, as a line of JSON."""

    with (folder / "seen.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(note) + "\n")


def _print(event: dict[str, Any]) -> None:
    """Print one event, at once."""

    print(json.dumps(event), flush=True)


async def _use_tool(client: Any, folder: Path, step: dict[str, Any]) -> tuple[bool, str]:
    """Call one tool through MCP, write down what came back, and return it."""

    result = await client.call_tool(step["call"], step.get("arguments", {}))
    text = "\n".join(part.text for part in result.content)
    _note(folder, {"what": "answer", "failed": result.is_error, "text": text})
    return result.is_error, text


def _tools_server(command: str, arguments: list[str]) -> Any:
    """Describe the MCP server to start, for the MCP library's client."""

    from mcp import StdioServerParameters

    # The MCP library hands a program it starts only a few variables, so
    # the stand-in's own environment is passed on in full.
    return StdioServerParameters(command=command, args=arguments, env=dict(os.environ))


# ----- claude ------------------------------------------------------------------------


async def _play_claude(folder: Path, steps: list[dict[str, Any]], _run: int) -> None:
    """Play one run as ``claude --print --output-format stream-json`` would."""

    from mcp import Client

    arguments = sys.argv[1:]
    servers = json.loads(arguments[arguments.index("--mcp-config") + 1])["mcpServers"]
    server = servers[SERVER]
    session = CLAUDE_SESSION
    if "--resume" in arguments:
        session = arguments[arguments.index("--resume") + 1]

    async with Client(_tools_server(server["command"], server["args"])) as client:
        listed = await client.list_tools()
        names = [tool.name for tool in listed.tools]
        _note(folder, {"what": "tools", "names": names})
        _print(
            {
                "type": "system",
                "subtype": "init",
                "session_id": session,
                "model": CLAUDE_MODEL,
                "tools": [f"mcp__{SERVER}__{name}" for name in names],
                "mcp_servers": [{"name": SERVER, "status": "connected"}],
            }
        )

        def stream(inner: dict[str, Any]) -> None:
            _print(
                {
                    "type": "stream_event",
                    "event": inner,
                    "session_id": session,
                    "parent_tool_use_id": None,
                }
            )

        def part(block: dict[str, Any]) -> None:
            message = {"model": CLAUDE_MODEL, "role": "assistant", "content": [block]}
            _print(
                {
                    "type": "assistant",
                    "message": message,
                    "session_id": session,
                    "parent_tool_use_id": None,
                }
            )

        last_words = ""
        writing = False  # is a reply of the model under way?
        for number, step in enumerate(steps, start=1):
            if "fail" in step:
                # As when nobody is signed in: the program's own sentence,
                # as if the model had said it, and a result that is an error.
                part({"type": "text", "text": step["fail"]})
                _print(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": True,
                        "result": step["fail"],
                        "session_id": session,
                    }
                )
                sys.exit(1)

            if not writing:
                # A reply begins: the model, and what was sent to it.
                start = {"model": CLAUDE_MODEL, "usage": CLAUDE_USAGE}
                stream({"type": "message_start", "message": start})
                writing = True

            if "say" in step:
                # The words, a word at a time, and then whole.
                for piece in re.findall(r"\S+\s*|\s+", step["say"]):
                    delta = {"type": "text_delta", "text": piece}
                    stream({"type": "content_block_delta", "index": 0, "delta": delta})
                part({"type": "text", "text": step["say"]})
                last_words = step["say"]

            if "call" in step:
                call_id = f"toolu_{number}"
                part(
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": f"mcp__{SERVER}__{step['call']}",
                        "input": step.get("arguments", {}),
                    }
                )

            # A reply ends with a call, or with the last words of the run.
            if "call" in step or number == len(steps):
                usage = {"output_tokens": CLAUDE_WRITTEN}
                stream({"type": "message_delta", "delta": {}, "usage": usage})
                writing = False

            if "call" in step:
                failed, text = await _use_tool(client, folder, step)
                result = {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": text,
                    "is_error": failed,
                }
                _print(
                    {
                        "type": "user",
                        "message": {"role": "user", "content": [result]},
                        "session_id": session,
                        "parent_tool_use_id": None,
                    }
                )

    _print(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": last_words,
            "session_id": session,
        }
    )


# ----- codex -------------------------------------------------------------------------


async def _play_codex(folder: Path, steps: list[dict[str, Any]], run: int) -> None:
    """Play one run as ``codex exec --json`` would. ``run`` counts the runs, from 1."""

    from mcp import Client

    arguments = sys.argv[1:]
    # The settings: each "-c KEY=VALUE", with the value written in TOML.
    settings = {}
    for index, argument in enumerate(arguments):
        if argument == "-c":
            key, _equals, value = arguments[index + 1].partition("=")
            settings[key] = tomllib.loads(f"value = {value}")["value"]
    thread = CODEX_THREAD
    if arguments[:2] == ["exec", "resume"]:
        thread = arguments[-2]  # the id comes just before the "-" for the message

    command = settings[f"mcp_servers.{SERVER}.command"]
    server_arguments = settings[f"mcp_servers.{SERVER}.args"]
    async with Client(_tools_server(command, server_arguments)) as client:
        listed = await client.list_tools()
        _note(folder, {"what": "tools", "names": [tool.name for tool in listed.tools]})
        _print({"type": "thread.started", "thread_id": thread})
        _print({"type": "turn.started"})

        for number, step in enumerate(steps, start=1):
            if "fail" in step:
                _print({"type": "error", "message": step["fail"]})
                _print({"type": "turn.failed", "error": {"message": step["fail"]}})
                sys.exit(1)

            if "say" in step:
                item = {"id": f"item_{number}", "type": "agent_message", "text": step["say"]}
                _print({"type": "item.completed", "item": item})

            if "call" in step:
                item = {
                    "id": f"item_{number}",
                    "type": "mcp_tool_call",
                    "server": SERVER,
                    "tool": step["call"],
                    "arguments": step.get("arguments", {}),
                    "result": None,
                    "error": None,
                    "status": "in_progress",
                }
                _print({"type": "item.started", "item": item})
                failed, text = await _use_tool(client, folder, step)
                content = [{"type": "text", "text": text}]
                item = {**item, "result": {"content": content, "structured_content": None}}
                item["status"] = "failed" if failed else "completed"
                _print({"type": "item.completed", "item": item})

    # The tokens: a running total, unless the script says what to report.
    usage = {name: count * run for name, count in CODEX_USAGE.items()}
    for step in steps:
        if "tokens" in step:
            usage = step["tokens"]
    _print({"type": "turn.completed", "usage": usage})
