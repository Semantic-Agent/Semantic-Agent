"""Claude, reached through the ``claude`` program (Claude Code) on this machine.

For somebody who has a Claude plan and uses it through Claude Code. They
install Claude Code and sign in to it themselves (start ``claude``, type
``/login``); ``semantic-agent`` starts the program for each message and
never sees a key or a token. A key in ``ANTHROPIC_API_KEY`` is not handed
to the program either, which would use it in place of the plan
(``not_handed_on``). How a program is used as a model at all is
explained in ``program_provider.py``; this file holds only what is
particular to ``claude``:

* ``command``  the command line of one run, in the program's print mode
  (``claude --print``), which answers one message and ends;
* ``hear``     what each event the program prints means;
* ``offered``  the short names it takes for a model.

In the settings::

    [models.claude-code]
    provider = "claude-code"
    model = "sonnet"            # as 'claude --model' takes it; left out, the
                                # program uses its own usual model

A model called ``claude-code`` is there without this table, with the
program's usual model (``PROGRAM_MODELS`` in ``settings.py``).

What the program is told, and why:

=============================  ==============================================
``--print``                    answer one message, then end
``--output-format stream-json``  print events as lines of JSON, as they
``--verbose``                  happen (the format needs ``--verbose``)
``--include-partial-messages``  include the words while they are written
``--model``                    the model, if the settings name one
``--effort``                   how hard it thinks, if the settings say so
``--system-prompt``            our instructions, in place of the program's own
``--tools ""``                 none of the program's own tools: no shell, no
                               reading or writing of files, no web
``--mcp-config``               one MCP server, ours (``program_tools.py``)
``--strict-mcp-config``        and no other, whatever the person has set up
``--allowedTools``             our tools may be used without asking
``--resume ID``                go on with the conversation of the run before
=============================  ==============================================

The events are those of the Claude Agent SDK. The ones read here::

    {"type": "system", "subtype": "init", "session_id": ..., "mcp_servers": [...]}
    {"type": "stream_event", "event": {...}}     one event of Anthropic's API, as it streams
    {"type": "assistant", "message": {...}}      one complete part of a reply
    {"type": "result", "is_error": ..., "result": ..., "session_id": ...}

The command line and the events are written from Anthropic's documentation
and tested against a stand-in (``tests/program_standin.py``). Tried with the
real program once, on 7 December 2026 (Claude Code 2.1.336): a chat in which
the model answered and used tools.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from semantic_agent.agents.program_provider import (
    SERVER_NAME,
    Heard,
    dict_of,
    list_of,
    number_of,
    text_of,
)
from semantic_agent.agents.provider import ToolSpec, Usage

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence


class ClaudeCode:
    """What is particular to the ``claude`` program (see ``Program``)."""

    name = "claude"
    sign_in = "If it says that you are not signed in: start 'claude', type /login, and try again."
    # With this variable in its environment, `claude --print` uses the key
    # and not the plan the person is signed in to: "In non-interactive mode
    # (-p), the key is always used when present" (Claude Code's
    # documentation, its page on environment variables, read on 1 January 2027).
    not_handed_on: tuple[str, ...] = ("ANTHROPIC_API_KEY",)

    def command(
        self,
        path: str,
        model: str,
        effort: str,
        instructions: str,
        tools: Sequence[ToolSpec],
        tools_command: Sequence[str],
        session: str,
    ) -> list[str]:
        """Return the command line for one run (the table at the top says why each part)."""

        servers = {
            "mcpServers": {
                SERVER_NAME: {"command": tools_command[0], "args": list(tools_command[1:])}
            }
        }
        # Claude Code names a tool of an MCP server "mcp__SERVER__TOOL".
        allowed = ",".join(f"mcp__{SERVER_NAME}__{tool.name}" for tool in tools)
        command = [
            path,
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--system-prompt",
            instructions,
            "--tools",
            "",
            "--mcp-config",
            json.dumps(servers),
            "--strict-mcp-config",
        ]
        if model:
            command += ["--model", model]
        if effort:
            command += ["--effort", effort]
        if allowed:
            command += ["--allowedTools", allowed]
        if session:
            command += ["--resume", session]
        return command

    def offered(self, _path: str) -> list[tuple[str, str]]:
        """Return the short names Claude Code takes for a model.

        The program has no list to ask for. These are the short names its
        documentation gives; it also takes a model's full name.
        """

        return [("sonnet", "Sonnet"), ("opus", "Opus"), ("haiku", "Haiku"), ("fable", "Fable")]

    def hear(self, event: dict[str, Any]) -> Heard:
        """Say what one event tells us.

        An event comes from another program, so nothing about its shape is
        taken for granted: a part that is missing, or of another kind than
        expected, is read as empty.
        """

        kind = event.get("type")
        session = text_of(event.get("session_id"))

        if kind == "system" and event.get("subtype") == "init":
            # The first event of a run. It lists the MCP servers; if ours
            # could not be started the model has no tools, which is a failure.
            for server in list_of(event.get("mcp_servers")):
                if isinstance(server, dict) and server.get("status") == "failed":
                    problem = f"it could not start the tools of {SERVER_NAME}"
                    return Heard(session=session, problem=problem)
            return Heard(session=session)

        # Events that belong to a helper the model started carry the id of
        # the call that started it. With the program's own tools off there
        # are none; if one came, it would not be the model's own words.
        if event.get("parent_tool_use_id") is not None:
            return Heard()

        if kind == "stream_event":
            return self._hear_stream(dict_of(event.get("event")))

        if kind == "assistant":
            # One complete part of a reply. Its text is kept; a tool call in
            # it reaches us at the door, and is not read here.
            message = dict_of(event.get("message"))
            texts = [
                text_of(block.get("text"))
                for block in list_of(message.get("content"))
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            return Heard(words="\n\n".join(text for text in texts if text), session=session)

        if kind == "result":
            # The last event of a run: the turn is over, well or badly.
            if event.get("is_error"):
                errors = "; ".join(text_of(error) for error in list_of(event.get("errors")))
                problem = text_of(event.get("result")) or errors or text_of(event.get("subtype"))
                return Heard(session=session, finished=True, problem=problem or "an error")
            return Heard(session=session, finished=True)

        return Heard()

    def _hear_stream(self, inner: dict[str, Any]) -> Heard:
        """Say what one event of Anthropic's API tells us, as Claude Code passes it on."""

        kind = inner.get("type")

        if kind == "content_block_delta":
            # A piece of what the model writes. Only its words are shown;
            # its thinking and the arguments of a tool call are other kinds.
            delta = dict_of(inner.get("delta"))
            if delta.get("type") == "text_delta":
                return Heard(piece=text_of(delta.get("text")))
            return Heard()

        if kind == "message_start":
            # A reply begins: which model answers, and what was sent to it.
            # The API counts the cached part separately; we report the whole.
            message = dict_of(inner.get("message"))
            usage = dict_of(message.get("usage"))
            cache_read = number_of(usage.get("cache_read_input_tokens"))
            cache_written = number_of(usage.get("cache_creation_input_tokens"))
            sent = number_of(usage.get("input_tokens")) + cache_read + cache_written
            return Heard(
                model=text_of(message.get("model")),
                usage=Usage(input_tokens=sent, cached_tokens=cache_read),
            )

        if kind == "message_delta":
            # A reply ends: how much the model wrote.
            usage = dict_of(inner.get("usage"))
            return Heard(usage=Usage(output_tokens=number_of(usage.get("output_tokens"))))

        return Heard()
