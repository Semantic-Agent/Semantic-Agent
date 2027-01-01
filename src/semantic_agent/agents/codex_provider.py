"""A model of OpenAI, reached through the ``codex`` program on this machine.

For somebody who has a ChatGPT plan and uses it through Codex. They install
Codex and sign in to it themselves (``codex login``); ``semantic-agent``
starts the program for each message and never sees a key or a token. How a
program is used as a model at all is explained in ``program_provider.py``;
this file holds only what is particular to ``codex``:

* ``command``  the command line of one run, in the program's mode without a
  person (``codex exec``), which answers one message and ends;
* ``hear``     what each event the program prints means;
* ``offered``  the models it lists, asked from the program itself.

In the settings::

    [models.codex]
    provider = "codex"
    model = "MODEL-ID"          # as 'codex --model' takes it; left out, the
                                # program uses its own usual model

A model called ``codex`` is there without this table, with the program's
usual model (``PROGRAM_MODELS`` in ``settings.py``).

What the program is told, and why. Codex takes most of it as settings, each
written ``-c KEY=VALUE`` with the value in TOML:

=======================================  ====================================
``exec`` / ``exec resume ID``            a new conversation / go on with one
``--json``                               print events as lines of JSON
``--skip-git-repo-check``                the folder need not be a git repository
``--model``                              the model, if the settings name one
``-`` (last)                             the message comes on standard input
``sandbox_mode = "read-only"``           whatever the program runs itself may
                                         change no file
``features.shell_tool = false``          no shell of its own
``web_search = "disabled"``              no web search of its own
``developer_instructions``               our instructions, added to its own
``model_reasoning_effort``               how hard the model thinks, if the
                                         settings say so
``mcp_servers.semantic-agent.command``   one more MCP server, ours
``... .args``                            (``program_tools.py``)
``... .required = true``                 a run without our tools is a failure
``... .default_tools_approval_mode``     ``"approve"``: our tools may be used
                                         without asking; nobody could answer
=======================================  ====================================

The events read here (the others are passed over)::

    {"type": "thread.started", "thread_id": ...}
    {"type": "item.completed", "item": {"type": "agent_message", "text": ...}}
    {"type": "turn.completed", "usage": {"input_tokens": ..., ...}}
    {"type": "turn.failed", "error": {"message": ...}}
    {"type": "error", "message": ...}

Three differences from ``claude``, for whoever reads a record:

* the words of the model arrive whole, not while they are written;
* the program's own instructions stay, and ours are added to them;
* the tokens are reported once, at the end of a turn, and as a running total
  of the conversation: what a turn used is the difference to the total
  before it (``ProgramConversation`` works that out).

The command line and the events are written from OpenAI's documentation
and the program's source, and tested against a stand-in
(``tests/program_standin.py``). Tried with the real program once, on
7 December 2026 (codex-cli 0.173.0): a chat in which the model answered and
used tools. It is not proven that the settings above take the program's
own shell away.
"""

from __future__ import annotations

import json
import subprocess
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


class Codex:
    """What is particular to the ``codex`` program (see ``Program``)."""

    name = "codex"
    sign_in = "If it says that you are not signed in: run 'codex login', and try again."
    # The program is handed the shell's variables whole.
    not_handed_on: tuple[str, ...] = ()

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
        """Return the command line for one run (the table at the top says why each part).

        ``tools`` is not used: Codex learns the tools from our MCP server.
        """

        server = f"mcp_servers.{SERVER_NAME}"
        arguments = "[" + ", ".join(_toml(argument) for argument in tools_command[1:]) + "]"
        settings = [
            'sandbox_mode="read-only"',
            "features.shell_tool=false",
            'web_search="disabled"',
            f"developer_instructions={_toml(instructions)}",
            f"{server}.command={_toml(tools_command[0])}",
            f"{server}.args={arguments}",
            f"{server}.required=true",
            f'{server}.default_tools_approval_mode="approve"',
        ]
        if effort:
            settings.append(f"model_reasoning_effort={_toml(effort)}")

        command = [path, "exec"]
        if session:
            command.append("resume")
        command += ["--json", "--skip-git-repo-check"]
        if model:
            command += ["--model", model]
        for setting in settings:
            command += ["-c", setting]
        if session:
            command.append(session)
        command.append("-")  # the message is read from standard input
        return command

    def offered(self, path: str) -> list[tuple[str, str]]:
        """Return the models Codex lists for choosing: each id, and the name it shows.

        ``codex debug models`` prints the program's catalogue of models as
        JSON; it sends nothing to a model. Each entry has a ``slug`` (the id
        that ``--model`` takes), a ``display_name`` and a ``visibility``,
        which is "list" for the models Codex offers to a person. If the
        catalogue cannot be had, the list is empty.
        """

        try:
            done = subprocess.run(
                [path, "debug", "models"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
            catalogue = json.loads(done.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return []

        models = []
        for entry in list_of(dict_of(catalogue).get("models")):
            listed = dict_of(entry)
            if listed.get("visibility") == "list" and text_of(listed.get("slug")):
                models.append((text_of(listed.get("slug")), text_of(listed.get("display_name"))))
        return models

    def hear(self, event: dict[str, Any]) -> Heard:
        """Say what one event tells us.

        An event comes from another program, so nothing about its shape is
        taken for granted: a part that is missing, or of another kind than
        expected, is read as empty.
        """

        kind = event.get("type")

        if kind == "thread.started":
            # The first event of a run: the id of the conversation.
            return Heard(session=text_of(event.get("thread_id")))

        if kind == "item.completed":
            # Something the model did is complete. Only its words are read
            # here; a call of one of our tools reaches us at the door.
            item = dict_of(event.get("item"))
            if item.get("type") == "agent_message":
                return Heard(words=text_of(item.get("text")))
            return Heard()

        if kind == "turn.completed":
            # The turn is over. The tokens Codex reports here are those of
            # the whole conversation so far, not of this turn, so they are
            # handed on as a running total. `input_tokens` holds the cached
            # part too.
            usage = dict_of(event.get("usage"))
            return Heard(
                finished=True,
                total=Usage(
                    input_tokens=number_of(usage.get("input_tokens")),
                    output_tokens=number_of(usage.get("output_tokens")),
                    cached_tokens=number_of(usage.get("cached_input_tokens")),
                ),
            )

        if kind == "turn.failed":
            problem = text_of(dict_of(event.get("error")).get("message"))
            return Heard(problem=problem or "the turn failed")

        if kind == "error":
            return Heard(problem=text_of(event.get("message")) or "an error")

        return Heard()


def _toml(text: str) -> str:
    """Write ``text`` as a string in TOML, the format of Codex's settings.

    Example: ``say "hi"`` becomes ``"say \\"hi\\""``.

    A string in TOML is written as in JSON, with two differences that
    matter here: a character outside ASCII is written as itself, and the
    one control character that JSON leaves as it is (DEL) must be escaped.
    """

    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")
