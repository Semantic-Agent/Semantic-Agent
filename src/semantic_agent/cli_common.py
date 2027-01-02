"""Pieces that every group of commands needs.

The commands are spread over several files: ``cli.py`` for the main ones,
and one file for each group, such as ``cli_block.py`` for the ``block``
commands and ``cli_agent.py`` for ``agent`` and ``run``. This file holds what they
share: the ``--project`` and ``--by`` options, finding and loading the
project's workspace, the helpers that stop the program with a readable
error, and ``run_tool``, with which a command that has a tool runs it.

Two places here speak to the debug mode (``debug.py``): ``load_workspace``
tells it which project the command works on, and writes the lines every
command's log begins with (the project, and the settings at a glance);
``fail`` lets it write down where an error came from. While the mode is
off, neither does anything.
"""

import logging
from dataclasses import replace
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from semantic_agent import debug
from semantic_agent.debug import DETAIL
from semantic_agent.settings import NO_NAME_SET, describe_model, settings_in_force, table_of
from semantic_agent.state import StateError, state_problems
from semantic_agent.system import SystemConfigError, system_config_path
from semantic_agent.terminal import echo
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import (
    SPACE_DIR_NAME,
    ManifestError,
    Workspace,
    find_project,
    manifest_in_short,
)

# What this file writes down in debug mode (see debug.py). The list of the
# settings in force is written as the part "settings", like everything else
# that is said about settings.
log = logging.getLogger(__name__)
settings_log = logging.getLogger("semantic_agent.settings")

# In Typer, `Annotated[<type>, typer.Option(...)]` describes a command-line
# option: its Python type first, then how it appears on the command line.
#
# --project : which project to work on. Used by every command. The value is
# None when the option is not given; the project is then found from the
# folder the command is run in (see `load_workspace`).
#
# The option has no short form. "-p" is kept for one thing only, the mode
# in which the program is given one message and ends, and no command may
# take it for anything else.
ProjectDir = Annotated[
    Path | None,
    typer.Option(
        "--project",
        file_okay=False,  # it must be a folder, not a file
        help="The project folder (the one holding .semantic-space/). "
        "Without it: the folder you are in, or the nearest folder above it that is a project.",
    ),
]

# --profile : the profile of switches for this one run. Used by the commands
# that start an agent: chat, -p, "agent run" and mcp. (It is never written
# short: "-p" is the mode, see above.)
ProfileOfTheRun = Annotated[
    str | None,
    typer.Option(
        "--profile",
        help="Use this profile of switches for this run only: it says which tools and "
        "agents are on. Without it: the profile the project uses, if any. "
        "See 'semantic-agent switches'.",
    ),
]

# --by : who is at the keyboard. Used by the commands that record a decision.
ByName = Annotated[
    str | None,
    typer.Option(
        "--by",
        help="Your name, written into what you accept, reject and verify. "
        "Without it: the name under [you] in the manifest or the system settings file.",
    ),
]


def fail(message: str) -> NoReturn:
    """Print an error message and stop the program with exit code 1.

    `NoReturn` tells readers and the type checker that this function never
    returns normally: it always raises.
    """

    echo(f"Error: {message}", err=True)  # err=True prints to the error stream
    # In debug mode, the place in the code the error came from follows.
    debug.where_an_error_came_from(message)
    raise typer.Exit(code=1)


def load_workspace(
    folder: Path | None, *, state_must_be_readable: bool = True, profile: str | None = None
) -> Workspace:
    """Load the workspace of a project, or stop with a readable error.

    ``folder`` is what ``--project`` named. Without it, the project is the
    folder the command is run in, or the nearest folder above it that is a
    project. ``profile`` is what ``--profile`` named: the profile of
    switches for this one run (see ``switches.py``).

    Two files are read: the workspace's manifest, and the system settings file.
    Then the ontologies are compared with the summary of where the tool left
    them; a difference is printed as a warning.

    If that summary, ``state.json``, cannot be read, the command stops here.
    Only ``check`` passes ``state_must_be_readable=False`` and goes on: it
    is the command that looks at the project's files and says what is wrong
    with them, this file included.
    """

    if folder is None:
        here = Path.cwd()  # the folder the command is run in
        folder = find_project(here)
        if folder is None:
            fail(
                f"{here} is not inside a project: there is no {SPACE_DIR_NAME}/ here "
                "or in any folder above. Run 'semantic-agent init' to make this folder "
                "a project, or name one with --project FOLDER"
            )

    try:
        workspace = Workspace.load(folder, profile=profile)
        # In debug mode: the project is known now, so the command's log
        # file can be made in the project's cache folder.
        debug.log_into(workspace.cache_dir)
        if debug.is_on():
            # What every command's log begins with: the project and what it
            # declares, and the settings at a glance. (Asking first keeps
            # these texts from being made when nobody reads them.)
            log.debug("project: %s; %s", workspace.root, manifest_in_short(workspace.config))
            settings_log.debug("%s", _settings_at_a_glance(workspace))
            # At the detailed level: every setting in use, and which of the
            # two files it comes from.
            settings_log.log(
                DETAIL,
                "the settings in force, and where each comes from:\n%s",
                settings_in_force(workspace.settings),
            )
        # Is every ontology as the tool left it? (See `state.py`.)
        problems = state_problems(workspace)
    except (ManifestError, SystemConfigError) as error:
        fail(str(error))
    except StateError as error:
        # state.json cannot be read, so there is nothing to compare with.
        if state_must_be_readable:
            fail(str(error))
        problems = []  # 'check' reports the file itself, as one of its findings

    # Say so before anything else is done. The command still runs: reading
    # is harmless, and 'check' is the command that looks closer.
    for problem in problems:
        echo(f"Warning: {problem}.", err=True)  # err=True: to the error stream
    if problems:
        echo("  'semantic-agent check' says what differs.", err=True)
    return workspace


def run_tool(workspace: Workspace, name: str, /, **arguments: object) -> None:
    """Run the tool called ``name`` for the person at the terminal, and print what it gives.

    (The "/" says that the project and the tool's name are given by their
    place, never as ``name=...``. So a tool may have an argument that is
    itself called ``name``, as ``add_ontology`` has.)

    A terminal command that has a tool does no work of its own. It turns
    what was typed into the tool's arguments and calls this function, as
    ``semantic-agent check`` does::

        run_tool(workspace, "check_project")

    So the command and the tool cannot come to differ: there is only the
    tool. (An assistant is given the same tool; see ``tools/registry.py``.)

    What is printed, and how the command ends:

    * the tool's text, with full paths and whole however long it is;
    * if the tool found something that is not in order, that problem as an
      error after the text, and exit code 1;
    * if the tool could not do what was asked, what went wrong as an error,
      and exit code 1.
    """

    _run_and_print(ToolContext(workspace=workspace), name, arguments)


def run_tool_as(person: str, workspace: Workspace, name: str, /, **arguments: object) -> None:
    """Do what ``run_tool`` does, for a tool that records who decided.

    ``person`` is the name of whoever typed the command (see
    ``person_name``): the tool writes it into the decision.
    """

    _run_and_print(ToolContext(workspace=workspace, person=person), name, arguments)


def _run_and_print(context: ToolContext, name: str, arguments: dict[str, object]) -> None:
    """Run a tool for the person at the terminal, and print what it gives.

    A tool that takes a while may show lines while it works (see
    ``ToolContext.show_line``). They are printed as they come. If the text
    the tool returns at the end begins with those same lines, as that of
    ``start_endpoint`` does, they are not printed a second time.
    """

    context, shown = printing_as_it_works(context)
    result = default_registry().run_for_a_person(context, name, arguments)
    if not result.ok:
        fail(result.text)

    text = without_what_was_shown(result.text, shown)
    if text:
        echo(text)
    # A problem is reported at the very end, so the user still sees the full text.
    if result.problem:
        fail(result.problem)


def printing_as_it_works(context: ToolContext) -> tuple[ToolContext, list[str]]:
    """Return ``context`` with a way to show lines at the terminal, and the list they are kept in.

    A tool run with the context that is returned prints each line it shows
    while it works (``ToolContext.show_line``), as it comes. The same lines
    are added to the list, so that the caller knows afterwards what the
    person has seen already (see ``without_what_was_shown``).
    """

    shown: list[str] = []

    def print_now(line: str) -> None:
        echo(line)
        shown.append(line)

    return replace(context, show=print_now), shown


def without_what_was_shown(text: str, shown: list[str]) -> str:
    """Return the text of a tool without the lines that were printed while it worked.

    If the text a tool returns at the end begins with the lines it showed,
    as that of ``start_endpoint`` does, they are left out, with the line
    break after them: no line is printed twice. Any other text is returned
    as it is.
    """

    already = "\n".join(shown)
    if shown and text.startswith(already):
        return text[len(already) :].removeprefix("\n")
    return text


def _settings_at_a_glance(workspace: Workspace) -> str:
    """Say in one line what most often explains how a command behaves.

    That is which model is used when none is named, with the file that
    declares it, and whether a system settings file counts for the project.
    Written into the debug log. Example::

        usual model: local = qwen, at http://localhost:8000/v1 (system);
        system settings file: /home/ann/.semantic-agent/config.toml
    """

    settings = workspace.settings
    usual = workspace.usual_model_name()
    # (The usual model may be named as NAME:MODEL-ID: its table is NAME.)
    table = table_of(usual) if usual is not None else None
    if table in settings.left_out:
        # [agents] names it, and its table is wrong (see ``LeftOut``).
        model = f"usual model: {usual}, which cannot be used: its table was left out"
    elif usual is None and not settings.chosen_from():
        left_out = ", ".join(sorted(settings.left_out))
        model = f"no usual model: the only one declared was left out ({left_out})"
    elif usual is None:
        declared = ", ".join(sorted(settings.chosen_from()))
        model = f"no usual model: several are declared ({declared}) and [agents] names none"
    else:
        _name, config = workspace.model(usual)
        model = f"usual model: {usual} = {describe_model(config)} "
        model += f"({settings.origins[f'models.{table}']})"

    if not workspace.uses_system:
        system = "the system workspace is not used by this project"
    elif system_config_path().exists():
        system = f"system settings file: {system_config_path()}"
    else:
        system = "no system settings file"
    return f"{model}; {system}"


def project_option(folder: Path | None) -> str:
    """Return the words that name the project in a command we suggest to the user.

    If the user named the project with ``--project``, a command we print
    for them to run next must name it too; otherwise it must not.
    Example: ``" --project /data/coins"``, or ``""``.
    """

    if folder is None:
        return ""
    return f" --project {folder}"


def person_name(workspace: Workspace, by: str | None) -> str:
    """Return the name to record for the person at the keyboard.

    It is looked for in this order: what ``--by`` says; then ``[you] name``
    in the project's manifest; then ``[you] name`` in the system settings
    file. If none of them is set, the name is "User". (The name the person
    is logged in with is not used: it belongs to their machine, and a
    record may be shared.)
    """

    return by or workspace.settings.your_name or NO_NAME_SET


def require_declared_ontology(workspace: Workspace, name: str) -> None:
    """Stop with a readable error unless ``name`` is an ontology in the manifest."""

    try:
        workspace.require_ontology(name)
    except ManifestError as error:
        fail(str(error))
