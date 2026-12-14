"""The command line: what happens when you type ``semantic-agent ...``.

This file only deals with the command line itself: which commands exist,
which options they take, what they print, and which exit code they return.
The real work is done by other modules (``workspace.py``, ``ontology/``,
``endpoints/``, ``blocks/``, ``proposals/``). Helpers shared with the other
command files are in ``cli_common.py``.

Commands defined here::

    semantic-agent --version
    semantic-agent --debug COMMAND ...   write down what the command does (see debug.py)
    semantic-agent --debug-all COMMAND ...   the same, with every detail
    semantic-agent init                  make a folder a project, with a starter manifest
    semantic-agent add FILE              take an ontology file of yours into the project
    semantic-agent status                check the manifest and list its contents
    semantic-agent check                 check that the files say what the records say
    semantic-agent ontologies            list the ontologies of the project
    semantic-agent inspect NAME          list the classes and properties of an ontology
    semantic-agent search NAME WORD...   find things by words in their names and labels
    semantic-agent describe NAME THING   say what an ontology holds about one thing
    semantic-agent tree NAME             draw the class hierarchy
    semantic-agent subsumption NAME X Y  say what one class is to another: subclass,
                                         superclass, equivalent, or neither
    semantic-agent schema NAME CLASS     show the JSON Schema generated for one class
    semantic-agent export NAME --to FILE write an ontology and its accepted changes as one file
    semantic-agent endpoint up [NAME]    start endpoints and load the ontologies
    semantic-agent endpoint down [NAME]  stop endpoints
    semantic-agent endpoint status [NAME]
    semantic-agent block ...             take, show and list blocks (see cli_block.py)
    semantic-agent propose ...           propose a change to an ontology (see cli_proposal.py)
    semantic-agent proposal ...          show, accept and reject proposals (see cli_proposal.py)
    semantic-agent tool ...              list the tools agents use; run one (see cli_tool.py)
    semantic-agent memory ...            sync and query long-term memory (see cli_memory.py)
    semantic-agent mcp                   offer the tools to a chat program such as Claude Code
    semantic-agent agent ...             list the agents, show what they are told, run one
                                         (see cli_agent.py)
    semantic-agent run ...               read the records of agent runs (see cli_agent.py)
    semantic-agent chat                  talk with the assistant (see cli_chat.py)
    semantic-agent -p "..."              give the assistant one task (see cli_p.py)
    semantic-agent config                show the settings in use (see cli_config.py)
    semantic-agent switches              which tools and agents are switched on, and the
                                         profiles of switches (see cli_switches.py)
    semantic-agent chatgpt login         connect your ChatGPT plan (see cli_login.py)
    semantic-agent chatgpt logout        disconnect it on this computer

We use the Typer library. With Typer, each command is an ordinary Python
function, and the function's parameters become the command's options.

Exit codes: 0 means success, 1 means something went wrong.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

import typer
from typer.core import TyperGroup

from semantic_agent import __version__, debug
from semantic_agent.alignments import AlignmentStore
from semantic_agent.blocks import BlockStore
from semantic_agent.cli_agent import agent_app, run_app
from semantic_agent.cli_alignment import alignment_app
from semantic_agent.cli_block import block_app
from semantic_agent.cli_chat import chat
from semantic_agent.cli_common import (
    ProfileOfTheRun,
    ProjectDir,
    fail,
    load_workspace,
    person_name,
    run_tool,
    run_tool_as,
)
from semantic_agent.cli_config import config
from semantic_agent.cli_login import chatgpt_app
from semantic_agent.cli_memory import memory_app
from semantic_agent.cli_models import models_app
from semantic_agent.cli_p import p_mode
from semantic_agent.cli_proposal import proposal_app, propose_app
from semantic_agent.cli_switches import switches
from semantic_agent.cli_tool import tool_app
from semantic_agent.endpoints import driver_for
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import LockError
from semantic_agent.memory import drop_graphs_of_removed_ontologies
from semantic_agent.models_file import models_file_beside
from semantic_agent.ontology.card import SIZES
from semantic_agent.proposals import ProposalStore
from semantic_agent.state import remove_ontology, shown_path
from semantic_agent.switches import SwitchesError
from semantic_agent.system import SystemConfigError, create_system_files
from semantic_agent.workspace import (
    ManifestError,
    Workspace,
    create_manifest,
    create_models_file,
)

# Under this name the words typed after "semantic-agent" are kept for the
# debug mode (see `_CommandsThatKeepTheWords` and `main`).
_WORDS_TYPED = "semantic_agent.words_typed"


class _CommandsThatKeepTheWords(TyperGroup):
    """The program's commands, which also keep the words that were typed.

    Typer builds the program as a *group*: an object that holds the commands
    and reads the command line. Its method ``parse_args`` is handed every
    word typed after "semantic-agent". This class is Typer's own group with
    one addition: before reading the words, it puts a copy of them aside.

    The debug mode needs them, for the first line of its log and for the
    log file's name. Nothing else tells them to the function that runs
    before the command (``main``).
    """

    # `ctx` is the context of the command line, the same object that `main`
    # receives as a `typer.Context`. It is typed `Any` here because the
    # class Typer names in its own method has no public name.
    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        # `ctx.meta` is a place the library offers for a program's own notes.
        ctx.meta[_WORDS_TYPED] = list(args)

        # "-p" is a command of the program: `semantic-agent -p "..."` (see
        # cli_p.py). It looks like an option, and would be read as one. So
        # if "-p" is the first word after the program's own options, "--"
        # is put in front of it: the sign that no option follows, and that
        # the next word names a command.
        position = _where_the_command_begins(args)
        if args[position : position + 1] == ["-p"]:
            args = [*args[:position], "--", *args[position:]]
        return super().parse_args(ctx, args)


def _where_the_command_begins(words: list[str]) -> int:
    """Return the place of the first word after the options of the program itself.

    The program's own options, such as --debug, stand before the command
    and take no value. "-p" is not one of them: it is a command.
    """

    position = 0
    while position < len(words) and words[position].startswith("-") and words[position] != "-p":
        position += 1
    return position


# The main application. Commands are attached to it with `@app.command()`.
app = typer.Typer(
    name="semantic-agent",
    help="Agents that work on OWL ontologies through a shared toolbox.",
    no_args_is_help=True,  # typing just "semantic-agent" shows the help text
    add_completion=False,  # do not add Typer's shell-completion options to the help
    cls=_CommandsThatKeepTheWords,  # Typer's group, which also keeps the words typed
    # The traceback of a bug never shows the values of local variables: some
    # hold a token or a sign-in code. Written out so as not to depend on
    # what Typer does by default.
    pretty_exceptions_show_locals=False,
)

# A group of sub-commands: "semantic-agent endpoint up", "... endpoint down", etc.
endpoint_app = typer.Typer(
    help="Start, stop and inspect the workspace's managed SPARQL endpoints.",
    no_args_is_help=True,
)
app.add_typer(endpoint_app, name="endpoint")

# The "semantic-agent block ..." commands are defined in cli_block.py.
app.add_typer(block_app, name="block")

# "semantic-agent propose ..." and "semantic-agent proposal ..." are defined
# in cli_proposal.py.
app.add_typer(propose_app, name="propose")
app.add_typer(proposal_app, name="proposal")

# The "semantic-agent alignment ..." commands are defined in cli_alignment.py.
app.add_typer(alignment_app, name="alignment")

# The "semantic-agent tool ..." commands are defined in cli_tool.py.
app.add_typer(tool_app, name="tool")

# The "semantic-agent memory ..." commands are defined in cli_memory.py.
app.add_typer(memory_app, name="memory")

# "semantic-agent agent ..." and "semantic-agent run ..." are defined in cli_agent.py.
app.add_typer(agent_app, name="agent")
app.add_typer(run_app, name="run")

# "semantic-agent chat" is defined in cli_chat.py.
app.command()(chat)

# "semantic-agent -p" is defined in cli_p.py. Its name looks like an option:
# the group of commands above tells the two apart.
app.command("-p")(p_mode)

# "semantic-agent config" is defined in cli_config.py.
app.command()(config)

# "semantic-agent models" and "... models init" are defined in cli_models.py.
app.add_typer(models_app, name="models")

# "semantic-agent switches" is defined in cli_switches.py.
app.command()(switches)

# "semantic-agent chatgpt login" and "... chatgpt logout" are defined in cli_login.py.
app.add_typer(chatgpt_app, name="chatgpt")


# ---------------------------------------------------------------------------
# An argument shared by the endpoint commands
# ---------------------------------------------------------------------------

# NAME : an optional endpoint name. `typer.Argument` means it is given
# without a "--flag", e.g. "semantic-agent endpoint up workspace".
EndpointName = Annotated[
    str | None,
    typer.Argument(help="Endpoint to act on. All declared endpoints when omitted."),
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _print_version(requested: bool) -> None:
    """Called by Typer for the --version option (see `main` below)."""

    if requested:
        typer.echo(f"semantic-agent {__version__}")
        raise typer.Exit  # stop here, successfully, without running a command


# ---------------------------------------------------------------------------
# Top-level options and commands
# ---------------------------------------------------------------------------


def _command_typed(ctx: typer.Context, words: list[str]) -> tuple[str, list[str]]:
    """Find the command among the words typed after "semantic-agent".

    Returns:
        The command's name for a log file, and the words from the command on.
        For ``--debug block verify b-0d0162bffa`` that is "block-verify" and
        ``["block", "verify", "b-0d0162bffa"]``.
    """

    # Options of the program itself, such as --debug, stand before the command.
    start = _where_the_command_begins(words)

    # Follow the words down the groups of commands: "block" is a group,
    # "verify" a command in it, and what comes after are its arguments.
    names = []
    command = ctx.command
    for word in words[start:]:
        if not isinstance(command, TyperGroup):
            break  # a command was reached; the other words are its arguments
        found = command.get_command(ctx, word)
        if found is None:
            break  # not a command of this group
        names.append(word)
        command = found

    # (The command "-p" is named "p" in a log file's name.)
    return "-".join(names).lstrip("-") or "semantic-agent", words[start:]


# A "callback" in Typer is a function that runs before any command. We use it
# for the options of the program itself: --version and --debug.
@app.callback()
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,  # run this function when --version is given
            is_eager=True,  # handle it first, before anything else is checked
            help="Show the installed version and exit.",
        ),
    ] = False,
    debug_mode: Annotated[
        bool,
        typer.Option(
            "--debug",
            help="Write down what the command does: into a log file and, dimmed, on the "
            "screen. An error then also shows where in the code it came from. "
            f"{debug.DEBUG_VARIABLE}=1 does the same for every command.",
        ),
    ] = False,
    debug_all: Annotated[
        bool,
        typer.Option(
            "--debug-all",
            help="As --debug, with every detail: each file read, each request to the "
            f"endpoint, each query in full. {debug.DEBUG_VARIABLE}=2 does the same for "
            "every command.",
        ),
    ] = False,
) -> None:
    """Run and manage Semantic Agent workspaces."""

    # The value itself is not needed here: `_print_version` has done the work.
    del version

    # The debug mode: 0 is off, 1 the less detailed level, 2 the detailed one.
    # The variable sets it for every command; an option can only raise it.
    in_the_variable = os.environ.get(debug.DEBUG_VARIABLE)
    level = debug.level_from_the_variable(in_the_variable)
    if level is None:
        fail(
            f"{debug.DEBUG_VARIABLE} is '{in_the_variable}'. Set it to 1 for the debug mode, "
            "to 2 for the debug mode with every detail, or take it away"
        )
    if debug_mode:
        level = max(level, 1)
    if debug_all:
        level = 2

    if level > 0:
        name, words = _command_typed(ctx, ctx.meta.get(_WORDS_TYPED, []))
        # In a chat the lines go to the log file only: on the screen they
        # would tear the display of the conversation.
        # The same holds for a run in -p mode, whose output is the result.
        in_a_conversation = ctx.invoked_subcommand in ("chat", "-p")
        debug.start(words, name, on_screen=not in_a_conversation, detailed=level == 2)
    # Typer calls this when the command is over, however it ended. It is
    # asked for every command: a chat can switch the mode on while it runs
    # (/debug on). While the mode is off, `debug.end` does nothing.
    ctx.call_on_close(debug.end)


@app.command()
def init(
    workspace: ProjectDir = None,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing manifest.")] = False,
) -> None:
    """Make a folder a project: create its hidden workspace, with a starter manifest.

    Your own files in the folder are not touched. Everything Semantic Agent
    records about the project goes into the hidden folder .semantic-space/.

    Three more files are written where they are missing, and never replaced:
    the project's models file, and the system's settings file and models
    file, which count for all your work.
    """

    # Without --project: the folder the command is run in, written ".".
    root = workspace or Path(".")
    try:
        manifest = create_manifest(root, force=force)
        typer.echo(f"Created {manifest}")
        # The models of the project.
        if create_models_file(root):
            typer.echo(f"Created {models_file_beside(manifest)}")
        # The system's two files.
        for path in create_system_files():
            typer.echo(f"Created {path}")
    except (ManifestError, SystemConfigError, LockError) as error:
        fail(str(error))
    typer.echo("Take an ontology file of yours into the project with: semantic-agent add FILE")


@app.command()
def add(
    file: Annotated[
        Path,
        typer.Argument(dir_okay=False, help="An ontology file of yours, in any common OWL format."),
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", help="What to call the ontology. Without it: from the file's name."),
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """Take an ontology file of yours into the project.

    The tool copies the file into the project's workspace and works from
    that copy. Your file is only read: it stays yours, and you can edit,
    move or delete it without changing the project.
    """

    # The work is the tool's (see tools/ontology_tools.py). The file is read
    # as the terminal reads it, from the folder you are in.
    run_tool(load_workspace(workspace), "add_ontology", file=str(file), name=name)


@app.command()
def remove(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    workspace: ProjectDir = None,
) -> None:
    """Take an ontology out of the project. Nothing is deleted.

    The other half of 'add'. The ontology leaves the manifest. What the
    project kept of it (the tool's copy, and the changes accepted on it) is
    moved to .semantic-space/removed/, and your own file is not touched.
    Blocks, proposals and alignments that name the ontology stay, as records.
    """

    ws = load_workspace(workspace)
    try:
        # Counted first: a record that cannot be read stops the command
        # before anything is changed.
        blocks = [block for block in BlockStore(ws.blocks_dir).all() if block.ontology == name]
        proposals = [
            proposal
            for proposal in ProposalStore(ws.proposals_dir).all()
            if proposal.ontology == name
        ]
        alignments = [
            alignment
            for alignment in AlignmentStore(ws.alignments_dir).all()
            if name in (alignment.source, alignment.target)
        ]
        removed = remove_ontology(ws, name)
        ws = Workspace.load(ws.root)
        # The ontology's graph leaves an endpoint that is running. One that
        # is stopped loses it at its next start (see 'endpoint up').
        for endpoint in sorted(ws.config.endpoints):
            driver = driver_for(ws, endpoint)
            if driver.status().running:
                drop_graphs_of_removed_ontologies(ws, driver)
    except SemanticAgentError as error:
        fail(str(error))

    typer.echo(f"Removed ontology '{name}' from the project.")
    if removed.kept is not None:
        accepted = f"{removed.changes} accepted change(s)"
        holds = f"the tool's copy, and {accepted}" if removed.has_copy else accepted
        typer.echo(f"  kept:      {shown_path(removed.kept, ws)}  ({holds})")
    typer.echo(f"  your file: {shown_path(removed.your_file, ws)}  (not touched)")
    if alignments:
        typer.echo(
            f"  {len(blocks)} block(s), {len(proposals)} proposal(s) and "
            f"{len(alignments)} alignment(s) that name '{name}' stay in the project, as records."
        )
    elif blocks or proposals:
        typer.echo(
            f"  {len(blocks)} block(s) and {len(proposals)} proposal(s) that name "
            f"'{name}' stay in the project, as records."
        )


@app.command()
def status(workspace: ProjectDir = None) -> None:
    """Validate the workspace manifest and list what it declares.

    Exits with status 1 if the manifest is invalid or an ontology file is missing.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/project_tools.py). A missing file is
    # printed as an error after the listing, so the user still sees the full
    # listing, and ends the command with status 1.
    run_tool(ws, "show_status")


@app.command()
def check(workspace: ProjectDir = None) -> None:
    """Check that every ontology's files say what the project's records say.

    For each ontology, every accepted proposal is carried out again in
    memory, starting from the file the ontology is read from, and the
    result is compared with the removed list and the overlay on disk, and
    with state.json. Nothing is changed.

    Exits with status 1 if something differs.
    """

    # Every other command stops when state.json cannot be read. This one
    # goes on, and reports the file as a problem beside what else it finds.
    ws = load_workspace(workspace, state_must_be_readable=False)

    # The work is the tool's (see tools/project_tools.py). A problem is
    # printed as an error after the listing, and ends the command with status 1.
    run_tool(ws, "check_project")


@app.command()
def inspect(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    workspace: ProjectDir = None,
) -> None:
    """Read one ontology and list the classes and properties found in it.

    This reads the file directly; the endpoint does not need to be running.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/ontology_tools.py). A name that is
    # not an ontology of the project, and a file that cannot be read, are
    # printed as an error and end the command with status 1.
    run_tool(ws, "inspect_ontology", ontology=name)


@app.command()
def schema(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    class_name: Annotated[
        str,
        typer.Argument(metavar="CLASS", help="A class: its IRI, short name or label."),
    ],
    workspace: ProjectDir = None,
) -> None:
    """Print the JSON Schema of the Python class generated for an ontology class.

    The schema lists the fields an object of that class may have and the type
    of each. It is what a language model is given so that it answers in the
    right shape.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/ontology_tools.py). A name that no
    # class has, or that several have, is printed as an error and ends the
    # command with status 1.
    run_tool(ws, "class_schema", ontology=name, class_name=class_name)


@app.command()
def ontologies(workspace: ProjectDir = None) -> None:
    """List the ontologies of the project, one per line, with their size."""

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/ontology_tools.py).
    run_tool(ws, "list_ontologies")


@app.command()
def search(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    words: Annotated[
        list[str],
        typer.Argument(
            metavar="WORD...",
            help=(
                "One or more words. A thing is found if its name or a label shares a word "
                "with them; the beginning of a word counts too, at half."
            ),
        ),
    ],
    limit: Annotated[int, typer.Option("--limit", help="At most this many results.")] = 20,
    workspace: ProjectDir = None,
) -> None:
    """Find classes, properties and individuals by the words of their name or labels.

    Every word after the ontology's name is a search word; no quotes are
    needed. Names are taken apart into words (ConferenceMember: conference,
    member), so their order and the way they are written do not matter.

    One line per thing found, the best first, with a score from 0 to 1 in
    front: 1 means the same words. A thing is listed if it shares at least
    one word.
    """

    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if not 1 <= limit <= 200:
        fail("--limit must be between 1 and 200")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/ontology_tools.py), which takes the
    # words as one text.
    run_tool(ws, "search_entities", ontology=name, text=" ".join(words), limit=limit)


@app.command()
def subsumption(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    first: Annotated[
        str,
        typer.Argument(metavar="X", help="A class: its IRI, short name or label."),
    ],
    second: Annotated[
        str,
        typer.Argument(metavar="Y", help="Another class of the same ontology."),
    ],
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="One of the declared models, by name, or NAME:MODEL-ID, to make the "
            "judgment. Without it: the line judge_model under [agents] in the settings, "
            "or else the model of agents.",
        ),
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            metavar="LEVEL",
            help="How hard that model thinks: one of the levels it takes, such as low, "
            "medium or high. Without it: the line judge_effort under [agents], or else "
            "the level of the model's table.",
        ),
    ] = None,
    anew: Annotated[
        bool,
        typer.Option("--anew", help="Ask the model again, also where an answer is kept already."),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Say what the class X is to the class Y: subclass, superclass, equivalent, or neither.

    What the ontology states is answered from it, also through classes in
    between and for classes it declares disjoint. Anything else is put to
    a model, which is shown both classes in full: that sends their names,
    labels and definitions to the model's service. The answer is kept, so
    a second call sends nothing. Nothing is proposed and nothing is changed.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/subsumption_tools.py), which takes
    # a list of pairs: the command gives it one. A judgment says who asked
    # for it: the person named in the settings.
    run_tool_as(
        person_name(ws, None),
        ws,
        "judge_subsumption",
        ontology=name,
        pairs=[{"entity": first, "other": second}],
        model=model,
        effort=effort,
        anew=anew,
    )


@app.command()
def describe(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    thing: Annotated[
        str,
        typer.Argument(
            metavar="THING",
            help="A class, property or individual: its IRI, short name or label.",
        ),
    ],
    size: Annotated[
        str,
        typer.Option(
            "--size",
            metavar="SIZE",
            help=(
                "How much to say: line (one line), paragraph (a few lines) or "
                "full (everything the records hold)."
            ),
        ),
    ] = "full",
    workspace: ProjectDir = None,
) -> None:
    """Say what an ontology holds about one class, property or individual.

    In full, unless --size says otherwise. Below a full description stand
    the blocks that were written about the thing, if any.
    """

    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if size not in SIZES:
        fail("--size must be line, paragraph or full")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/ontology_tools.py). A name that
    # nothing has, or that several things have, is printed as an error and
    # ends the command with status 1.
    run_tool(ws, "describe_entity", ontology=name, entity=thing, size=size)


@app.command()
def tree(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    root: Annotated[
        str | None,
        typer.Option(
            "--root",
            metavar="CLASS",
            help="Only the part under this class: its IRI, short name or label.",
        ),
    ] = None,
    levels: Annotated[
        int | None, typer.Option("--levels", help="At most this many levels. Left out: all.")
    ] = None,
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            help="At most this many lines of tree, and names of classes that stand alone.",
        ),
    ] = 300,
    workspace: ProjectDir = None,
) -> None:
    """Draw the class hierarchy of an ontology, or the part under one class, as a tree.

    Classes with no parent and nothing below them have no line in the tree;
    they are named below it.
    """

    # (The tool would refuse these too, in words about its arguments; here
    # it is said in the words of the command.)
    if levels is not None and levels < 1:
        fail("--levels must be 1 or more")
    if not 1 <= limit <= 3000:
        fail("--limit must be between 1 and 3000")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/ontology_tools.py).
    run_tool(ws, "class_tree", ontology=name, root=root or "", levels=levels, limit=limit)


@app.command()
def export(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    to: Annotated[
        Path,
        typer.Option(
            "--to",
            dir_okay=False,  # it must be a file, not a folder
            help="File to write: .ttl (Turtle), .owl, .rdf or .xml (RDF/XML), .nt or .jsonld.",
        ),
    ],
    force: Annotated[bool, typer.Option("--force", help="Replace the file if it exists.")] = False,
    workspace: ProjectDir = None,
) -> None:
    """Write an ontology, together with its accepted changes, as one OWL file.

    The original ontology file is never changed; the export goes to a new file.
    """

    # The work is the tool's (see tools/ontology_tools.py): the refusals
    # (your own file of an ontology, a file that exists and is not to be
    # replaced, an ending that names no format) and the export itself. The
    # file is read as the terminal reads it, from the folder you are in.
    run_tool(load_workspace(workspace), "export_ontology", ontology=name, to=str(to), force=force)


@app.command()
def mcp(profile: ProfileOfTheRun = None, workspace: ProjectDir = None) -> None:
    """Offer the tools to a chat program, such as Claude Code, through MCP.

    This command is not meant to be typed by hand. A chat program starts it
    and talks to it over standard input and output. To register it in
    Claude Code, run once:

        claude mcp add semantic-agent -- semantic-agent mcp --project FOLDER

    The tools offered are those that the project's switches leave on (see
    'semantic-agent switches'); --profile names a profile for this server only.
    """

    ws = load_workspace(workspace, profile=profile)
    try:
        # Imported here, not at the top of the file, because the MCP library
        # is an optional extra: the other commands must work without it.
        from semantic_agent.mcp_server import serve
    except ImportError:
        fail("the MCP library is not installed; run 'uv sync --extra mcp'")
    try:
        serve(ws)
    except SwitchesError as error:
        # A file of switches has a mistake, or the profile is not there.
        fail(str(error))


# ---------------------------------------------------------------------------
# "semantic-agent endpoint ..." commands
# ---------------------------------------------------------------------------


@endpoint_app.command("up")
def endpoint_up(name: EndpointName = None, workspace: ProjectDir = None) -> None:
    """Start managed endpoints and load every declared ontology into them.

    Each ontology goes into its own named graph, replacing what a previous run
    loaded there.
    """

    # The work is the tool's (see tools/endpoint_tools.py). If an endpoint
    # cannot be started or loaded, what was done before is printed, then
    # the error, and the command ends with status 1.
    run_tool(load_workspace(workspace), "start_endpoint", endpoint=name)


@endpoint_app.command("down")
def endpoint_down(name: EndpointName = None, workspace: ProjectDir = None) -> None:
    """Stop managed endpoints. Their stored data is kept."""

    # The work is the tool's (see tools/endpoint_tools.py).
    run_tool(load_workspace(workspace), "stop_endpoint", endpoint=name)


@endpoint_app.command("status")
def endpoint_status(name: EndpointName = None, workspace: ProjectDir = None) -> None:
    """Show whether managed endpoints are running."""

    # The work is the tool's (see tools/endpoint_tools.py). An endpoint that
    # is not declared, or none at all, is printed as an error with status 1.
    run_tool(load_workspace(workspace), "endpoint_status", endpoint=name)
