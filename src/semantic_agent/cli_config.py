"""The ``semantic-agent config`` command: the settings in use, and where each comes from.

Settings can be written in two files: the system settings file, for all your
work, and a workspace's manifest, for one project. Beside each lies a models
file, which declares the models (see ``models_file.py``). What the project
says wins; what neither says is built in (see ``settings.py``). A project
that has turned the system workspace off has its own two files only. With
three possible sources it is easy to lose track, so this command prints
every setting with its source::

    semantic-agent config              show the settings in use
    semantic-agent config --create     write the system's settings file and its
                                       models file, where they are missing

It also works in a folder that is not in a project. Then it shows what the
system settings file and the built-in values give.

The listing itself is written in one place, ``config_as_text`` in
``workspace.py``. In a project the command gets it by running the tool
``show_config`` (``run_tool`` in ``cli_common.py``), which an assistant can
call as well. Outside any project there is no workspace, and so no tool to
run: there the command calls ``config_as_text`` itself. ``--create`` belongs
to the command alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from semantic_agent.agents.providers import what_models_need
from semantic_agent.cli_common import ProjectDir, fail, load_workspace, run_tool
from semantic_agent.lock import LockError
from semantic_agent.settings import SettingsTables, layer_settings
from semantic_agent.system import (
    SystemConfigError,
    create_system_files,
    load_system_config,
    system_config_path,
    system_models_path,
)
from semantic_agent.workspace import config_as_text, find_project, manifest_path


def config(
    create: Annotated[
        bool,
        typer.Option(
            "--create",
            help="Write the system's settings file and models file where missing, then stop.",
        ),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Show the settings in use, and which file each one comes from."""

    if create:
        # The system's settings file and its models file: each is written
        # where it is missing, and neither is ever replaced.
        try:
            written = create_system_files()
        except (SystemConfigError, LockError) as error:
            fail(str(error))
        if not written:
            fail(
                f"{system_config_path()} and {system_models_path()} already exist; "
                "open them in an editor to change your settings"
            )
        for path in written:
            typer.echo(f"Created {path}")
        typer.echo("Open a file in an editor to change what it sets.")
        typer.echo(
            "A key is never written there: set ANTHROPIC_API_KEY or OPENAI_API_KEY in your shell."
        )
        return

    # Which project? The one --project names; without it, the one the
    # current folder belongs to, if any.
    here = Path.cwd()
    project = workspace or find_project(here)

    # In a project, both files count, unless the project has turned the
    # system workspace off. The listing is the tool's work there (see
    # tools/project_tools.py).
    if project is not None and manifest_path(project).exists():
        ws = load_workspace(project)
        run_tool(ws, "show_config")
        return

    # Anywhere else there is no workspace, and so no tool to run. There are
    # the system's settings only.
    try:
        system = load_system_config()
    except SystemConfigError as error:
        fail(str(error))
    # An empty set of tables stands for "no project says anything".
    settings = layer_settings(system, SettingsTables())

    # The listing is written by the function that the tool calls as well, so
    # it reads the same in a project and outside one.
    text = config_as_text(
        settings,
        manifest=None,
        uses_system=True,
        folder=workspace or here,
        # Under each model: whether its key, sign-in or program is there.
        needs=what_models_need(settings.models),
    )
    typer.echo(text)
