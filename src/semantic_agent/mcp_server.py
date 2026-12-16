"""Offer the tools to other chat programs, through MCP.

MCP (the Model Context Protocol) is a standard way for a chat program, such
as Claude Code or Claude Desktop, to use tools from outside. This file is a
small adapter: it offers the tools of the registry (``tools/``) through
that standard. A person can then talk to their ontologies inside a chat
program they already use, with that program's own access to a model.

Every tool is offered but those named in ``NOT_OFFERED``, which are about
a chat of our own and have nothing to say in another program's.

What the adapter does is short, because a tool already has the four things
MCP asks for: a name, a description, the schema of its arguments, and a
function that returns text.

What it does not do: the other program owns the conversation, so there is
no record of the session here, no limit on steps, and no check of results.
For those, see the agent loop (``agents/loop.py``) and the chat
(``agents/chat.py``).

How it is started::

    semantic-agent mcp --project my-project

The server then speaks MCP on standard input and standard output. Nothing
else may be printed there, or the chat program could not read the answers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from semantic_agent import __version__
from semantic_agent.prompts import read_prompt
from semantic_agent.switches import switches_of
from semantic_agent.tools import ToolContext, ToolRegistry, default_registry
from semantic_agent.tools.levels import level_of

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# Who is written into the records (blocks, proposals) that tools create here.
CALLER = "a chat program, through MCP"

# The tools that a chat program is not offered. `show_cost` counts the
# tokens of the chat it is called in, from that chat's record. The other
# program owns its conversation and keeps its own count: here the tool
# could only answer that it was not called in a chat.
#
# `judge_candidates`, `judge_pairs`, `judge_subsumption`, `judge_new_concept`
# and `propose_subsumptions` ask one of the user's models, which costs their
# money or their plan. Inside the tool that is started by the user, or by a
# run they said yes to. Here a program that is not theirs would start it.
#
# `write_file` and `edit_file` put a file on the user's disk, in the
# project folder, or change one there. A program that is not theirs gets no
# way to do that. `add_note` is for the notes of a run of the large matcher,
# and no chat program is in one.
NOT_OFFERED = frozenset(
    {
        "show_cost",
        "write_file",
        "edit_file",
        "add_note",
        "judge_candidates",
        "judge_pairs",
        "judge_subsumption",
        "judge_new_concept",
        "propose_subsumptions",
    }
)


def build_server(workspace: Workspace, registry: ToolRegistry | None = None) -> Server[Any]:
    """Build an MCP server that offers the tools for one workspace.

    ``registry`` holds the tools to offer; by default, every tool of the
    program. Those named in ``NOT_OFFERED`` are left out: the chat program
    is not shown them, and a call to one is answered as a call to a tool
    that does not exist. The same goes for a tool that the project's
    switches turn off (see ``switches.py``).

    Raises:
        SwitchesError: if a file of switches has a mistake, or the profile
            that is named is not there.
    """

    every_tool = registry if registry is not None else default_registry()
    # Through MCP this program cannot ask the chat program's user anything.
    # So the tools are run as in the -p mode, in which a tool that decides,
    # or reaches outside the project, is not run (see tools/levels.py). Such
    # a tool is not offered at all: a model is not shown what it can never use.
    # The same goes for a tool that the project's settings make "ask" or
    # "never" (the table [levels]).
    # And a tool that the project switches off is given to no model.
    switches = switches_of(workspace)
    tools = ToolRegistry(
        tool
        for tool in every_tool.all()
        if tool.name not in NOT_OFFERED
        and level_of(tool, "-p", workspace.config.levels) != "never"
        and switches.tool_is_on(tool.name)
    )
    # In debug mode: which tools were held back by a switch, and by which file.
    for file in switches.files:
        held_back = [
            tool.name
            for tool in every_tool.all()
            if file.contents.says("tools", tool.name) == "off"
        ]
        if held_back:
            log.debug(
                "not offered through MCP: %s (switched off in %s)", ", ".join(held_back), file.path
            )
    context = ToolContext(
        workspace=workspace, caller=CALLER, mode="-p", treated_like_p=True, through_mcp=True
    )

    # A chat program may ask for several tools at the same moment. Two tools
    # writing the same record file at once could spoil it, so they take
    # turns: whoever holds the lock runs, the others wait.
    one_at_a_time = anyio.Lock()

    # The MCP library calls these two functions: one when the chat program
    # asks which tools exist, one each time the model wants to use a tool.
    # (`async def` functions can wait for something without blocking the
    # program; the library requires its handlers to be written this way.)

    async def list_tools(_request: Any, _params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(name=tool.name, description=tool.description, input_schema=tool.schema())
                for tool in tools.all()
            ]
        )

    async def call_tool(_request: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        # `registry.run` never raises for something the caller got wrong: an
        # unknown tool, bad arguments and a refused request all come back as
        # a result with `ok` set to False and an explanation.
        # A tool may take a moment (it reads the ontology), so it runs in a
        # worker thread and the server stays able to answer meanwhile.
        async with one_at_a_time:
            result = await anyio.to_thread.run_sync(
                tools.run, context, params.name, params.arguments or {}
            )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=result.text)],
            # `is_error` tells the chat program that the call failed. The
            # text is still shown to the model, which can then try again.
            is_error=not result.ok,
        )

    return Server(
        "semantic-agent",
        version=__version__,
        instructions=instructions_for(workspace),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def instructions_for(workspace: Workspace) -> str:
    """Return the text that tells the model how to work with this workspace.

    A chat program shows a server's instructions to its model. Ours are the
    base text every model gets, the part about deciding, and the names of
    the workspace's ontologies.
    """

    names = ", ".join(sorted(workspace.config.ontologies)) or "none yet"
    return "\n\n".join(
        [
            read_prompt("base"),
            read_prompt("mcp"),
            f"The ontologies of this workspace: {names}.",
        ]
    )


def serve(workspace: Workspace) -> None:
    """Run the MCP server on standard input and output until the chat program closes it."""

    server = build_server(workspace)
    # Standard output carries the conversation with the chat program; the
    # debug lines go to the error stream and to the log file, as always.
    log.debug("offering the tools to a chat program through MCP, on standard input and output")

    async def run() -> None:
        # `stdio_server` connects the server to standard input and output.
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(run)
