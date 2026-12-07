"""The ``semantic-agent config`` command: the settings in use, and where each comes from.

Settings can be written in two files: the system settings file, for all your
work, and a workspace's manifest, for one project. What the manifest says
wins; what neither says is built in (see ``settings.py``). A project that
has turned the system workspace off has its manifest only. With three
possible sources it is easy to lose track, so this command prints every
setting with its source::

    semantic-agent config              show the settings in use
    semantic-agent config --create     write a starter system settings file

It also works in a folder that is not in a project. Then it shows what the
system settings file and the built-in values give.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.cli_common import ProjectDir, fail, load_workspace
from semantic_agent.lock import LockError
from semantic_agent.settings import BUILT_IN, SettingsTables, describe_model, layer_settings
from semantic_agent.system import (
    SystemConfigError,
    create_system_config,
    load_system_config,
    system_config_path,
)
from semantic_agent.workspace import find_project, manifest_path

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.settings import Settings

# One line of the listing: the setting's name, its value, and where it comes from.
Row = tuple[str, str, str]


def config(
    create: Annotated[
        bool,
        typer.Option("--create", help="Write a starter system settings file, then stop."),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Show the settings in use, and which file each one comes from."""

    if create:
        try:
            path = create_system_config()
        except (SystemConfigError, LockError) as error:
            fail(str(error))
        typer.echo(f"Created {path}")
        typer.echo("It sets nothing yet: open it in an editor and remove the # of what you want.")
        return

    # Which project? The one --project names; without it, the one the
    # current folder belongs to, if any.
    here = Path.cwd()
    project = workspace or find_project(here)

    # Read the settings. In a project, both files count, unless the project
    # has turned the system workspace off. Anywhere else, there are the
    # system's settings only.
    uses_system = True
    if project is not None and manifest_path(project).exists():
        ws = load_workspace(project)
        settings = ws.settings
        manifest = ws.manifest
        uses_system = ws.uses_system
    else:
        manifest = None
        try:
            system = load_system_config()
        except SystemConfigError as error:
            fail(str(error))
        # An empty set of tables stands for "no project says anything".
        settings = layer_settings(system, SettingsTables())

    # The two files.
    typer.echo("Settings files")
    system_path = system_config_path()
    if not uses_system:
        typer.echo("  system   turned off for this project (system_workspace = false)")
    elif system_path.exists():
        typer.echo(f"  system   {system_path}")
    else:
        typer.echo(f"  system   {system_path}  (not there yet; 'config --create' makes it)")
    if manifest is not None:
        typer.echo(f"  project  {manifest.resolve()}")
    else:
        typer.echo(f"  project  none: {(workspace or here).resolve()} is not in a project")
    typer.echo("What the project says wins over the system; what neither says is built in.")

    # The settings, in three groups.
    groups = {
        "You": _rows_about_you(settings),
        "Models": _rows_about_models(settings),
        "Agents": _rows_about_agents(settings),
    }
    # Every value is padded to the width of the longest one, so that the
    # sources line up in one column.
    width = max(len(value) for rows in groups.values() for _name, value, _origin in rows)
    for title, rows in groups.items():
        typer.echo("")
        typer.echo(title)
        for name, value, origin in rows:
            typer.echo(f"  {name:<16} {value:<{width}}  {origin}")


def _rows_about_you(settings: Settings) -> list[Row]:
    """The ``[you]`` table: your name."""

    if settings.your_name is not None:
        return [("name", settings.your_name, settings.origins["you.name"])]
    return [("name", "not set (--by says who you are)", BUILT_IN)]


def _rows_about_models(settings: Settings) -> list[Row]:
    """Every model that can be used, in order of name."""

    return [
        (name, describe_model(settings.models[name]), settings.origins[f"models.{name}"])
        for name in sorted(settings.models)
    ]


def _rows_about_agents(settings: Settings) -> list[Row]:
    """The ``[agents]`` table: the model agents use, and the limits of a run."""

    agents = settings.agents

    # Which model agents use. If no file names one, say what happens then.
    if agents.model is not None:
        model = agents.model
    elif len(settings.chosen_from()) == 1:
        # (The models built in for the two programs are not chosen by themselves.)
        only = settings.chosen_from()[0]
        model = f"not set ({only} is used)"
    else:
        model = "not set (choose with --model)"

    return [
        ("model", model, settings.origins["agents.model"]),
        ("max_steps", str(agents.max_steps), settings.origins["agents.max_steps"]),
        # `:g` writes 600.0 as "600".
        ("max_seconds", f"{agents.max_seconds:g}", settings.origins["agents.max_seconds"]),
        (
            "outline_classes",
            str(agents.outline_classes),
            settings.origins["agents.outline_classes"],
        ),
    ]
