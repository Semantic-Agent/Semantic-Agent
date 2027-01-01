"""A model reached through a program on this machine, such as ``claude`` or ``codex``.

Some people have a plan with Anthropic or OpenAI and may use it only through
the company's own program: Claude Code (``claude``) or Codex (``codex``).
This file lets such a program be the model of a chat or a run. The person
installs the program and signs in to it themselves; ``semantic-agent`` only
starts it, and never sees a key or a token.

Such a program is not a bare model. It keeps the conversation itself, and
it wants to carry out tools itself. We let it do neither more than needed:

* **One run of the program for each message.** The message goes to the
  program's standard input; what the model writes comes back as lines of
  JSON on its standard output, one event per line. The program keeps the
  conversation under an id, and the next run names that id to go on.
* **The tools stay ours.** The program is told to switch its own tools off
  and to start one MCP server, ``program_tools.py``. That server carries
  out nothing: it passes each call of the model on to us, through a socket
  file, and waits. ``send`` hands the call to the agent loop as a ``Reply``
  with one tool call, exactly as any other model's; the loop runs the tool
  and calls ``send`` again with the answer, which goes back through the
  socket. So the limits on steps and time, the record of every call and the
  checks of a result are those of the loop (``loop.py``), unchanged.

What differs between the two programs is small and lives in two files,
``claude_code_provider.py`` and ``codex_provider.py``: the command line,
what each event means, and which variables of the shell the program is not
handed (for ``claude``, a key that it would use in place of the plan). The
classes here:

* ``Program``              what such a file must provide
* ``Heard``                what one event of a program tells us
* ``find_program``         where a program is, if it is installed
* ``ProgramProvider``      the provider (see ``provider.py``)
* ``ProgramConversation``  one conversation
* ``_Run``                 one run of the program: its process and its events
* ``_Door``                the socket file where the model's tool calls arrive
* ``_meant``               the model a name written by a person most likely means
* ``dict_of`` and three more: small readers for the files that read events

One rule of ``Conversation.send`` cannot be kept in full. If a run fails
half-way, the program has already written the message, and what the model
did until then, into its own copy of the conversation. The message can
still be sent again; the model then sees it twice.

A conversation that is handed over from before (a chat that is reopened, or
that goes on with another model) cannot be given to a program in its own
form. It is written out as text and put in front of the first message.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import weakref
from dataclasses import dataclass
from typing import IO, TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from semantic_agent.agents.provider import (
    Exchange,
    ProviderError,
    Reply,
    ToolAnswer,
    ToolCall,
    ToolSpec,
    Usage,
    holds_a_key,
)
from semantic_agent.debug import DETAIL, as_json, in_one_line
from semantic_agent.errors import how_to_add_a_part
from semantic_agent.settings import USUAL_MODEL

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The name under which a program knows our tools: the name of the MCP server
# it is told to start.
SERVER_NAME = "semantic-agent"

# What arrives while a program runs, in the order it arrives. Each item is a
# pair of a word and a value:
#   ("event", {...})              one event the program printed
#   ("call", (connection, {...})) one tool call of the model, and the
#                                 connection its answer must go back on
#   ("end", None)                 the program printed its last line
_Arrivals = queue.Queue[tuple[str, Any]]


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class Heard:
    """What one event of a program tells us. Most events fill one field, many none."""

    piece: str = ""  # a piece of the model's words, while it writes them
    words: str = ""  # words of the model that are complete
    session: str = ""  # the id under which the program keeps this conversation
    model: str = ""  # the model that is answering
    usage: Usage | None = None  # tokens that were used since the program last said
    # The tokens of the whole conversation so far, from a program that
    # reports a running total and not what each turn used (``codex``).
    total: Usage | None = None
    finished: bool = False  # the program says that the model's turn is over
    problem: str = ""  # the program says what went wrong


# A `Protocol` is a checklist. Any class that has these two attributes and
# two methods counts as a Program; it does not need to inherit.
class Program(Protocol):
    """What differs from one program to the next."""

    # The program's name, as it is typed in a terminal: "claude".
    name: str
    # What to do when the program says that nobody is signed in.
    sign_in: str
    # The variables of the shell that the program is not handed: with one of
    # them it would use something else than its own sign-in (``ProgramProvider.start``).
    not_handed_on: tuple[str, ...]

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
        """Return the command line for one run of the program.

        ``path`` is where the program is. ``model`` is the model to ask
        for, or "" for the one the program uses by itself. ``effort`` is
        how hard the model is to think, or "" for the program's own
        setting. ``tools_command``
        is the command that starts the MCP server with our tools. ``session`` is the id of
        the conversation to go on with, or "" for a new one. The message is
        not part of the command: it is written to the program's standard
        input.
        """
        ...

    def hear(self, event: dict[str, Any]) -> Heard:
        """Say what one event the program printed tells us."""
        ...

    def offered(self, path: str) -> list[tuple[str, str]]:
        """Return the names of models the program takes, as far as it can say.

        Each is a pair: the name to ask for, and the name as the program
        shows it to a person, which may be written differently. An empty
        list if the program cannot say.
        """
        ...


def find_program(name: str) -> str | None:
    """Return where the program ``name`` is, or ``None`` if it is not installed.

    It is looked for as a terminal would look for it, in the folders of
    the ``PATH``. (A function of its own, so that the tests can keep the
    real programs from being found: see ``tests/conftest.py``.)
    """

    return shutil.which(name)


class ProgramProvider:
    """Reaches a model through a program on this machine."""

    def __init__(
        self,
        program: Program,
        model: str,
        effort: str | None = None,
        report: Callable[[str], None] | None = None,
    ) -> None:
        """Remember the program, the model and the effort. Nothing is started yet.

        ``model`` is the model as the settings name it. If they name none
        (``USUAL_MODEL``), the program is asked for none and uses its own.
        ``effort`` is the level the settings set for the model; without
        one the program is handed none, and its own setting holds.
        ``report`` shows the person a line of text (see ``start``).
        """

        self.program = program
        self.model = model
        self.effort = effort
        self.report = report

    def start(
        self,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
    ) -> ProgramConversation:
        """Begin a conversation. The program is first started when a message is sent.

        A key in the shell that the program is not handed is said here, once
        for the conversation: to the person, if there is a way to show them
        a line, and to the debug log. The program is started for every
        message, and is not handed the key at any of those starts.
        """

        for variable in self.program.not_handed_on:
            if not holds_a_key(variable):
                continue
            log.debug(
                "%s is not handed to the %s program: with it the program would use the key "
                "and not its own sign-in",
                variable,
                self.program.name,
            )
            if self.report is not None:
                self.report(
                    f"{variable} is set in this shell. It is not handed to the "
                    f"{self.program.name} program, which uses its own sign-in: your plan is "
                    "used, not the key."
                )
        return ProgramConversation(
            self.program, self.model, instructions, tools, history, effort=self.effort
        )


class ProgramConversation:
    """One conversation with a model that is reached through a program."""

    def __init__(
        self,
        program: Program,
        model: str,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
        *,
        effort: str | None = None,
    ) -> None:
        # How hard the model is to think: the level the settings set, or ""
        # if they set none. The program is then handed none.
        self._effort = effort or ""
        # The model the program is asked for: the one the settings name,
        # or "" if they name none. And the model that answers, as the
        # program reports it (it may write the same model with a longer
        # name; a program that reports none leaves the settings' words).
        self._model_asked = "" if model == USUAL_MODEL else model
        self.model = model
        self._program = program
        self._instructions = instructions
        self._tools = list(tools)
        # An earlier conversation to go on from, written out as text. It
        # goes in front of the first message the program receives.
        self._earlier = _as_written(history)
        # The id under which the program keeps this conversation; "" until
        # the program has named it, in its first run.
        self._session = ""
        # The run of the program that is under way, if one is.
        self._run: _Run | None = None
        # Stops that run when this conversation is no longer used, or when
        # the whole program ends (see ``_begin``).
        self._at_the_end: weakref.finalize[Any, Any] | None = None
        # The calls handed to the loop: each by its id, and for those still
        # waiting for their answer, the connection the answer goes back on.
        self._calls: dict[str, ToolCall] = {}
        self._waiting: dict[str, socket.socket] = {}
        # The earlier conversation may end with calls whose answers are
        # still to come, with the first message. They are known here, so
        # that those answers can name the call they belong to.
        if history:
            for call in history[-1].calls:
                self._calls[call.id] = call
        # The running total of tokens the program reported last, if it
        # reports one (see ``Heard.total``).
        self._total = Usage()
        # Where the program is, and the names of models it takes; both are
        # found out when the program is first needed.
        self._path = ""
        self._offered: list[tuple[str, str]] | None = None

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Say the next thing to the model and return its reply.

        A message (``text``) starts a new run of the program. Answers on
        their own belong to the run that is under way: they go back to the
        model, which is waiting for them.

        A reply holds at most one tool call: the program passes the calls of
        the model on one at a time.

        Raises:
            ProviderError: if the program is not installed, could not be
                started, or ended without an answer.
        """

        try:
            if text or self._run is None:
                self._begin(text, answers)
            else:
                self._hand_over(answers)
            return self._listen(on_text)
        except BaseException:
            # An error, or Ctrl-C. The program must not go on by itself.
            self._stop()
            raise

    # ----- starting and stopping the program ------------------------------------

    def _begin(self, text: str, answers: Sequence[ToolAnswer]) -> None:
        """Start a run of the program with a new message."""

        # A run that is still under way was left in the middle of the
        # model's turn: a limit was reached, or the person stopped it.
        self._stop()

        parts = []
        if not self._session and self._earlier:
            parts.append(self._earlier)
        if answers:
            # Answers that never reached the model. Its turn is over, so
            # they can no longer go back as answers: they are told in words.
            parts.append(self._answers_in_words(answers))
        if text:
            parts.append(text)
        if not parts:
            msg = "there is nothing to send to the model"
            raise ProviderError(msg)
        message = "\n\n".join(parts)

        name = self._program.name
        path = find_program(name)
        if path is None:
            msg = (
                f"the {name} program was not found; install it, sign in to it, and see "
                f"that '{name}' can be started in this terminal"
            )
            raise ProviderError(msg)
        # The program is given our tools through MCP (see program_tools.py).
        # The library for it is an optional extra.
        if importlib.util.find_spec("mcp") is None:
            msg = how_to_add_a_part("the MCP library is", "mcp")
            raise ProviderError(msg)
        self._path = path

        # A person may have written the model's name as the program shows
        # it, "GPT-6.2-Sol", where the program takes only "gpt-6.2-sol". The
        # first time, the name is set right from the names the program takes.
        if self._model_asked and self._offered is None:
            meant = _meant(self._model_asked, self._names_offered())
            if meant != self._model_asked:
                log.debug(
                    "the model '%s' of the settings is taken as '%s', which the %s program lists",
                    self._model_asked,
                    meant,
                    name,
                )
                self._model_asked = meant
                self.model = meant

        arrivals: _Arrivals = queue.Queue()
        try:
            door = _Door(self._tools, arrivals)
        except OSError as error:
            # For example: the folder for temporary files cannot be written.
            msg = (
                f"cannot make the socket file through which the {name} program reaches the "
                f"tools, in {tempfile.gettempdir()}: {error.strerror or error}"
            )
            raise ProviderError(msg) from error
        tools_command = [sys.executable, "-m", "semantic_agent.agents.program_tools", door.address]
        command = self._program.command(
            path,
            self._model_asked,
            self._effort,
            self._instructions,
            self._tools,
            tools_command,
            self._session,
        )
        log.debug(
            "starting the %s program for the model %s, %s, %s: %d tool(s), a message of %d "
            "character(s)",
            name,
            self._model_asked or USUAL_MODEL,
            f"effort {self._effort}" if self._effort else "its own effort",
            f"to go on with its conversation {self._session}" if self._session else "anew",
            len(self._tools),
            len(message),
        )
        log.log(DETAIL, "the command in full:\n%s", as_json(command))
        log.log(DETAIL, "the message in full:\n%s", message)

        # The shell's variables, without those this program is not handed.
        left_out = self._program.not_handed_on
        environment = {
            variable: value for variable, value in os.environ.items() if variable not in left_out
        }
        self._run = _Run(name, command, message, door, arrivals, environment)
        # `weakref.finalize` calls the function when this conversation is
        # thrown away, or when the whole program ends, whichever is first.
        self._at_the_end = weakref.finalize(self, self._run.stop)

    def _names_offered(self) -> list[tuple[str, str]]:
        """Return the names of models the program takes; it is asked once."""

        if self._offered is None:
            self._offered = self._program.offered(self._path)
        return self._offered

    def _stop(self) -> None:
        """Stop the run that is under way, if one is."""

        if self._run is not None:
            self._run.stop()
            self._run = None
        if self._at_the_end is not None:
            self._at_the_end.detach()  # nothing is left to stop
            self._at_the_end = None
        self._waiting.clear()

    # ----- during a run -----------------------------------------------------------

    def _hand_over(self, answers: Sequence[ToolAnswer]) -> None:
        """Give the model the answers to its calls: it is waiting for them."""

        for answer in answers:
            connection = self._waiting.pop(answer.call_id, None)
            if connection is None:
                continue  # not a call of this run
            line = json.dumps({"ok": answer.ok, "text": answer.text}) + "\n"
            try:
                connection.sendall(line.encode("utf-8"))
            except OSError:
                # The program has ended meanwhile, and nobody reads the
                # answer. That it ended is said by ``_listen``.
                pass

    def _listen(self, on_text: Callable[[str], None] | None) -> Reply:
        """Follow the run until the model calls a tool, or its turn is over."""

        run = self._run
        if run is None:  # cannot happen: ``send`` has just started or kept one
            msg = "the program is not running"
            raise ProviderError(msg)

        words: list[str] = []  # the model's words in this reply, part by part
        shown_as_pieces = False  # were the words now being written shown piece by piece?
        usage = Usage()

        while True:
            kind, item = run.arrivals.get()

            if kind == "call":
                # The model asks for a tool. The loop carries it out; until
                # it sends the answer, the program waits.
                connection, asked = item
                arguments = asked.get("arguments")
                call = ToolCall(
                    id="call_" + uuid4().hex[:12],
                    name=str(asked.get("name", "")),
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
                self._calls[call.id] = call
                self._waiting[call.id] = connection
                return Reply("\n\n".join(words), (call,), "tools", self.model, usage)

            if kind == "end":
                # The program printed its last line. Was the turn complete?
                # It ends by itself a moment later; it is given that moment,
                # so that it can save its copy of the conversation.
                try:
                    status: int | None = run.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    status = None  # still running: ``_stop`` ends it
                errors = run.errors()
                self._stop()
                log.debug("the %s program ended (exit status %s)", self._program.name, status)
                if run.finished and not run.problem:
                    return Reply("\n\n".join(words), (), "end", self.model, usage)
                raise ProviderError(self._explained(run.problem, errors, status))

            # One event the program printed.
            log.log(DETAIL, "the %s program printed:\n%s", self._program.name, as_json(item))
            heard = self._program.hear(item)
            if heard.session:
                self._session = heard.session
            if heard.model:
                self.model = heard.model
            if heard.usage is not None:
                usage = _together(usage, heard.usage)
            if heard.total is not None:
                # A running total: what was used since the total before it
                # is the difference of the two.
                usage = _together(usage, _since(self._total, heard.total))
                self._total = heard.total
            if heard.piece:
                shown_as_pieces = True
                if on_text is not None:
                    on_text(heard.piece)
            if heard.words:
                # Words that are complete. If they were not shown while they
                # were written, they are shown now, in one piece.
                if not shown_as_pieces and on_text is not None:
                    on_text(("\n\n" if words else "") + heard.words)
                words.append(heard.words)
                shown_as_pieces = False
            if heard.problem:
                run.problem = heard.problem
            if heard.finished:
                # What a program says at the end of a turn counts: a problem
                # it met on the way and got over is forgotten.
                run.finished = True
                run.problem = heard.problem

    def _answers_in_words(self, answers: Sequence[ToolAnswer]) -> str:
        """Write answers that never reached the model as a note in front of a message."""

        lines = [
            "[Note from the program: your last turn was stopped before the results of "
            "these tool calls reached you.",
        ]
        for answer in answers:
            call = self._calls.get(answer.call_id)
            made = f"{call.name} {json.dumps(call.arguments)}" if call is not None else "a tool"
            lines.append("")
            lines.append(f"You called {made}. It {'answered' if answer.ok else 'failed'}:")
            lines.append(answer.text)
        return "\n".join(lines) + "]"

    def _explained(self, problem: str, errors: str, status: int | None) -> str:
        """Say why a run gave no answer, in words for the person.

        ``status`` is the exit status of the program; ``None`` if it printed
        its last line and then did not end.
        """

        name = self._program.name
        if problem:
            # The program's own words. Its sentence may end with a full
            # stop of its own.
            said = in_one_line(problem).rstrip(".")
            names = ", ".join(taken for taken, _shown in self._names_offered())
            if "model" in said.lower() and names:
                # It is about the model: say which names the program takes.
                return f"the {name} program reported: {said}. Names of models it takes: {names}."
            # Else, what to do if it is about signing in.
            return f"the {name} program reported: {said}. {self._program.sign_in}"
        if status is None:
            how = f"the {name} program gave no answer and had to be stopped"
        else:
            how = f"the {name} program ended without an answer (exit status {status})"
        # The last line the program wrote about errors says most.
        lines = [line.strip() for line in errors.splitlines() if line.strip()]
        if lines:
            return f"{how}: {in_one_line(lines[-1])}"
        return f"{how}; start '{name}' by hand to see whether it works"


class _Run:
    """One run of a program: from a message of ours to the end of the model's turn."""

    def __init__(
        self,
        name: str,
        command: list[str],
        message: str,
        door: _Door,
        arrivals: _Arrivals,
        environment: dict[str, str],
    ) -> None:
        """Start the program, give it the message, and begin to read what it prints.

        ``environment`` holds the variables the program is started with.

        Raises:
            ProviderError: if the program cannot be started.
        """

        self.arrivals = arrivals
        self.door = door
        self.finished = False  # has the program said that the turn is over?
        self.problem = ""  # what the program said went wrong, if anything
        self._stopped = False

        # What the program writes about errors, line by line (see ``errors``).
        self._error_lines: list[str] = []

        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",  # a byte that is not UTF-8 must not end the reading
                env=environment,
            )
        except OSError as error:
            door.close()
            msg = f"the {name} program could not be started: {error.strerror or error}"
            raise ProviderError(msg) from error

        # Two threads read what the program writes: one its events, one what
        # it says about errors. They are threads of their own because the
        # tool calls arrive elsewhere (at the door), and ``_listen`` waits
        # for events and calls alike; and because a program whose error
        # output nobody reads may come to a halt.
        # (`daemon=True`: a thread does not keep the whole program alive.)
        self._readers = [
            threading.Thread(target=_read_errors, args=(self.process.stderr, self._error_lines)),
            threading.Thread(target=_read_events, args=(self.process.stdout, arrivals)),
        ]
        for reader in self._readers:
            reader.daemon = True
            reader.start()

        # The message goes to standard input, which is then closed: that is
        # how the program knows the message is complete.
        if self.process.stdin is not None:
            try:
                self.process.stdin.write(message)
                self.process.stdin.close()
            except OSError:
                # The program has ended already and cannot be written to.
                # That it ended is said by ``_listen``.
                pass

    def errors(self) -> str:
        """Return what the program wrote about errors. Call it when the events have ended."""

        # The errors are complete once their reader has ended; it is given
        # a moment for that.
        self._readers[0].join(timeout=5)
        return "".join(self._error_lines)

    def stop(self) -> None:
        """End the program if it still runs, and close everything that belongs to the run.

        Stopping twice does no harm.
        """

        if self._stopped:
            return
        self._stopped = True

        if self.process.poll() is None:  # still running
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()  # it did not end when asked: end it for good
                self.process.wait()
        # The door is closed next. The MCP server the program started may
        # still wait there for an answer; with the door closed it ends, and
        # lets go of the program's error output, which it shares.
        self.door.close()
        # The readers end by themselves when the program's output ends. They
        # are waited for, so that no output is closed while it is read.
        for reader in self._readers:
            reader.join(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except (OSError, ValueError):
                pass  # closed already, or its reader has not let go of it


def _read_events(output: IO[str] | None, arrivals: _Arrivals) -> None:
    """Read what a program prints, line by line, until it prints no more.

    Each line that is a JSON object is one event. Any other line is passed
    over: a program may print a notice in between.
    """

    try:
        for line in output or ():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                arrivals.put(("event", event))
    except (OSError, ValueError):
        pass  # the output was closed under us: the run was stopped
    arrivals.put(("end", None))


def _read_errors(output: IO[str] | None, lines: list[str]) -> None:
    """Read what a program writes about errors, and keep every line."""

    try:
        for line in output or ():
            lines.append(line)
    except (OSError, ValueError):
        pass  # the output was closed under us: the run was stopped


class _Door:
    """The socket file at which the tool calls of a model arrive.

    The MCP server that the program starts (``program_tools.py``) connects
    here. It is first told which tools exist, and then sends each call of
    the model. The socket file lies in a folder of its own that only this
    user can open, so no other user of the machine can connect.
    """

    def __init__(self, tools: Sequence[ToolSpec], arrivals: _Arrivals) -> None:
        self._arrivals = arrivals
        # The first line every connection is sent: the tools the model may use.
        offered = [
            {"name": tool.name, "description": tool.description, "schema": tool.schema}
            for tool in tools
        ]
        self._first_line = (json.dumps({"tools": offered}) + "\n").encode("utf-8")

        # `mkdtemp` makes a new folder that only this user can read.
        self.folder = tempfile.mkdtemp(prefix="semantic-agent-")
        self.address = os.path.join(self.folder, "tools")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self.address)
        self._listener.listen()
        self._connections: list[socket.socket] = []
        threading.Thread(target=self._let_in, daemon=True).start()

    def _let_in(self) -> None:
        """Wait for connections, and start to read from each."""

        while True:
            try:
                connection, _address = self._listener.accept()
            except OSError:
                return  # the door was closed
            self._connections.append(connection)
            threading.Thread(target=self._read, args=(connection,), daemon=True).start()

    def _read(self, connection: socket.socket) -> None:
        """Tell one connection the tools, then pass on every call it sends."""

        try:
            connection.sendall(self._first_line)
            for line in connection.makefile("r", encoding="utf-8"):
                asked = json.loads(line)
                if isinstance(asked, dict):
                    self._arrivals.put(("call", (connection, asked)))
        except (OSError, ValueError):
            return  # the connection was closed, or what came was not a call

    def close(self) -> None:
        """Stop listening, close every connection, and delete the folder."""

        for open_socket in [self._listener, *self._connections]:
            try:
                # `shutdown` wakes a thread that waits on the socket.
                open_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # a socket that was never connected refuses it; no matter
            open_socket.close()
        shutil.rmtree(self.folder, ignore_errors=True)


def _meant(asked: str, offered: Sequence[tuple[str, str]]) -> str:
    """Return the name of the model that ``asked`` most likely means.

    ``offered`` holds the names a program takes, each with the name as the
    program shows it (see ``Program.offered``). A name that the program
    takes is returned as it is. Otherwise it is compared with both names of
    each pair, letters in small and capital alike and without spaces and
    hyphens: "GPT-6.1 Terra" means "gpt-6.1-terra". If exactly one pair
    fits, its name is returned; if none or several do, ``asked`` is returned
    unchanged, and the program says what it thinks of it.
    """

    if any(asked == taken for taken, _shown in offered):
        return asked
    fitting = {taken for taken, shown in offered if _plain(asked) in (_plain(taken), _plain(shown))}
    if len(fitting) == 1:
        return fitting.pop()
    return asked


def _plain(name: str) -> str:
    """Return ``name`` in small letters, with only its letters, digits and dots."""

    return "".join(letter for letter in name.lower() if letter.isalnum() or letter == ".")


def _together(first: Usage, second: Usage) -> Usage:
    """Add two counts of tokens."""

    return Usage(
        first.input_tokens + second.input_tokens,
        first.output_tokens + second.output_tokens,
        first.cached_tokens + second.cached_tokens,
    )


def _since(before: Usage, now: Usage) -> Usage:
    """Return what was used between two running totals of one conversation.

    Example: a total of 18,748 tokens sent, and later one of 37,527, means
    that 18,779 were sent in between.

    A total can only grow. If ``now`` is below ``before`` in any count, it
    is not a later total of the same conversation (the program began a new
    one), and ``now`` is itself what was used.
    """

    used = Usage(
        now.input_tokens - before.input_tokens,
        now.output_tokens - before.output_tokens,
        now.cached_tokens - before.cached_tokens,
    )
    if min(used.input_tokens, used.output_tokens, used.cached_tokens) < 0:
        return now
    return used


def _as_written(history: Sequence[Exchange]) -> str:
    """Write an earlier conversation out as text, for a program to read.

    Returns "" if there is none.
    """

    if not history:
        return ""
    lines = [
        "[Note from the program: this conversation began earlier, with you or with "
        "another model. What follows is everything that was said and done in it, in "
        "order. Go on from where it ends.",
    ]
    for exchange in history:
        for answer in exchange.answers:
            lines.append("")
            lines.append(f"The tool {'answered' if answer.ok else 'failed'}:")
            lines.append(answer.text)
        if exchange.text:
            lines.append("")
            lines.append("You were told:")
            lines.append(exchange.text)
        if exchange.reply:
            lines.append("")
            lines.append("You said:")
            lines.append(exchange.reply)
        for call in exchange.calls:
            lines.append("")
            lines.append(f"You called the tool {call.name} {json.dumps(call.arguments)}")
    lines.append("")
    lines.append("End of the earlier conversation.]")
    return "\n".join(lines)


# ----- reading a value that may not be what is expected ------------------------------
#
# An event comes from another program. The files that read events use these
# four functions, so that an event of another shape than expected is read as
# empty and does not end the conversation with a traceback.


def dict_of(value: object) -> dict[str, Any]:
    """Return ``value`` if it is a JSON object, else an empty one."""

    return value if isinstance(value, dict) else {}


def list_of(value: object) -> list[Any]:
    """Return ``value`` if it is a list, else an empty one."""

    return value if isinstance(value, list) else []


def text_of(value: object) -> str:
    """Return ``value`` if it is text, else ""."""

    return value if isinstance(value, str) else ""


def number_of(value: object) -> int:
    """Return ``value`` if it is a whole number, else 0."""

    # (`True` and `False` count as numbers in Python; they are not meant here.)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
