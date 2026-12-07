"""The tools of one conversation, offered to a program such as ``claude`` or ``codex``.

When the model is reached through such a program (see
``program_provider.py``), the program is told to start this file as its MCP
server. (MCP, the Model Context Protocol, is the standard way for a chat
program to use tools from outside; see ``mcp_server.py``.) It is started as
a separate program, by the other program and not by a person::

    python -m semantic_agent.agents.program_tools /tmp/semantic-agent-abc/tools

This server carries out no tool itself. It is a door: every call the model
makes is passed on to the ``semantic-agent`` program that holds the
conversation, which runs the tool in its own loop and sends the answer back.
So the limits, the record and the checks of the loop hold here as for every
other model.

The two programs talk through a socket file, whose path is the one
argument. Each line they exchange is one JSON object:

1. ``semantic-agent`` sends, once: ``{"tools": [{"name": ..., "description":
   ..., "schema": ...}, ...]}``, the tools the model may use;
2. for each call this server sends ``{"name": ..., "arguments": {...}}``
   and waits for ``{"ok": true or false, "text": ...}``.

Standard input and output carry the conversation with the other program in
MCP. Nothing else may be printed there.
"""

from __future__ import annotations

import json
import socket
import sys
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from semantic_agent import __version__

# What the model is told when ``semantic-agent`` no longer answers: the
# conversation was stopped there, or the program has ended.
_NOBODY_LISTENS = (
    "Not carried out: semantic-agent no longer answers. Stop here, and tell the person so."
)


def serve(address: str) -> None:
    """Offer the tools that ``semantic-agent`` names, until the other program closes us.

    ``address`` is the path of the socket file ``semantic-agent`` listens on.

    Raises:
        OSError: if nobody listens there.
    """

    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.connect(address)
    # Two file objects on the one connection: lines in, lines out.
    reader = connection.makefile("r", encoding="utf-8")
    writer = connection.makefile("w", encoding="utf-8")

    # The first line names the tools.
    offered: list[dict[str, Any]] = json.loads(reader.readline())["tools"]

    def ask(name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        """Pass one call on to ``semantic-agent``, and wait for its answer."""

        try:
            writer.write(json.dumps({"name": name, "arguments": arguments}) + "\n")
            writer.flush()
            line = reader.readline()
        except OSError:
            return False, _NOBODY_LISTENS
        if not line:  # the connection was closed
            return False, _NOBODY_LISTENS
        answer = json.loads(line)
        return bool(answer["ok"]), str(answer["text"])

    # A model may ask for several tools at the same moment. The connection
    # carries one question and its answer at a time, so the calls take
    # turns: whoever holds the lock asks, the others wait.
    one_at_a_time = anyio.Lock()

    # The MCP library calls these two functions: one when the other program
    # asks which tools exist, one each time the model wants to use a tool.
    # (`async def` functions can wait for something without blocking the
    # program; the library requires its handlers to be written this way.)

    async def list_tools(_request: Any, _params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool["name"],
                    description=tool["description"],
                    input_schema=tool["schema"],
                )
                for tool in offered
            ]
        )

    async def call_tool(_request: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        # Asking waits for the answer, so it runs in a worker thread and the
        # server stays able to answer the other program meanwhile.
        # `abandon_on_cancel` lets the server end when the other program
        # closes it, even while a call still waits for its answer.
        async with one_at_a_time:
            ok, text = await anyio.to_thread.run_sync(
                ask, params.name, params.arguments or {}, abandon_on_cancel=True
            )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            # `is_error` tells the other program that the call failed. The
            # text is still shown to the model, which can then try again.
            is_error=not ok,
        )

    server: Server[Any] = Server(
        "semantic-agent",
        version=__version__,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )

    async def run() -> None:
        # `stdio_server` connects the server to standard input and output.
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m semantic_agent.agents.program_tools SOCKET-FILE")
    try:
        serve(sys.argv[1])
    except OSError as error:
        # The other program shows this line when it says that its MCP server
        # could not be started.
        sys.exit(f"semantic-agent is not listening at {sys.argv[1]}: {error.strerror or error}")
