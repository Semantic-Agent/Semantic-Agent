"""The ``semantic-agent models`` command: the models, and a file to declare them in.

Two commands, and both are small::

    semantic-agent models                the models that can be used, whether each can
                                         be reached, and the files they are declared in
    semantic-agent models init           write a starter models file for the project
    semantic-agent models init --force   the same, replacing the file that is there

A model is declared by hand, in a models file: a table of three or four
lines (see ``models_file.py``). ``models init`` writes such a file for one
project, with three models in it, for the person to change in an editor.
The system's models file, for all your work, is written by 'semantic-agent
config --create', and by 'semantic-agent init' where it is missing.

Neither is the chat's ``/model``, which goes on with another model in a
chat. In a chat the listing is typed as ``/models``; ``models init`` cannot
be run there, because it could replace the models file of the project the
chat is working on (``cli_chat.py``).

How the parts fit together: nothing is decided here. The listing is
``config_as_text`` (``workspace.py``), the same text that ``config``
prints, with the group of models alone; the file is written by
``create_models_file`` (``workspace.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from semantic_agent.agents.providers import what_models_need
from semantic_agent.cli_common import ProjectDir, fail, load_workspace
from semantic_agent.lock import LockError
from semantic_agent.models_file import models_file_beside
from semantic_agent.settings import SettingsTables, layer_settings
from semantic_agent.system import SystemConfigError, load_system_config
from semantic_agent.workspace import (
    SPACE_DIR_NAME,
    ManifestError,
    config_as_text,
    create_models_file,
    find_project,
    manifest_path,
)

# A group of commands: "semantic-agent models" and "semantic-agent models init".
# `invoke_without_command=True` lets "models" by itself do something: the
# function `models` below runs first, whatever follows.
models_app = typer.Typer(
    help="List the models and whether each can be reached; write a project's models file.",
    invoke_without_command=True,
)

# What "models" says under its listing.
HOW_TO_CHANGE = (
    "To add or change a model, edit a models file above by hand. "
    "'semantic-agent models init' writes one for a project."
)


@models_app.callback()
def models(context: typer.Context, workspace: ProjectDir = None) -> None:
    """List the models that can be used, and whether each can be reached."""

    if context.invoked_subcommand is not None:
        return  # "models init": that command does the work

    # Which project? The one --project names; without it, the one the
    # current folder belongs to, if any. Outside any project there are the
    # system's settings only.
    here = Path.cwd()
    project = workspace or find_project(here)
    if project is not None and manifest_path(project).exists():
        ws = load_workspace(project)
        settings, manifest, uses_system, folder = ws.settings, ws.manifest, ws.uses_system, ws.root
    else:
        try:
            system = load_system_config()
        except SystemConfigError as error:
            fail(str(error))
        # An empty set of tables stands for "no project says anything".
        settings = layer_settings(system, SettingsTables())
        manifest, uses_system, folder = None, True, workspace or here

    typer.echo(
        config_as_text(
            settings,
            manifest=manifest,
            uses_system=uses_system,
            folder=folder,
            # Under each model: whether its key, sign-in or program is there.
            needs=what_models_need(settings.models),
            only_models=True,
        )
    )
    typer.echo("")
    typer.echo(HOW_TO_CHANGE)


@models_app.command("init")
def models_init(
    context: typer.Context,
    workspace: ProjectDir = None,
    force: Annotated[
        bool, typer.Option("--force", help="Replace an existing models file.")
    ] = False,
) -> None:
    """Write a starter models file for the project, to change by hand."""

    # "--project" may stand before "init" as well: "models --project FOLDER
    # init". There it is an option of the group (the function `models`
    # above), and this command would not see it: it would write into the
    # project of the folder one is in, which is another one. So the group's
    # is looked at here. (`context.parent` is the group as it was typed.)
    before_init: Path | None = None
    if context.parent is not None:
        # (The group's options are kept as they were typed: as text.)
        typed = context.parent.params.get("workspace")
        before_init = Path(typed) if typed is not None else None
    if (
        workspace is not None
        and before_init is not None
        and workspace.resolve() != before_init.resolve()
    ):
        fail(
            f"--project is given twice, with two folders: {before_init} and {workspace}. "
            "Give it once"
        )

    # Which project? The one --project names; without it, the one the
    # current folder belongs to. The project's files are not read here: a
    # models file with a mistake in it can then still be replaced.
    here = Path.cwd()
    project = workspace or before_init or find_project(here)
    if project is None:
        fail(
            f"{here} is not inside a project: there is no {SPACE_DIR_NAME}/ here "
            "or in any folder above. Run 'semantic-agent init' to make this folder "
            "a project, or name one with --project FOLDER"
        )
    if not manifest_path(project).exists():
        fail(
            f"{project.resolve()} is not a project: it has no manifest. "
            "Run 'semantic-agent init' in it first"
        )

    path = models_file_beside(manifest_path(project))
    was_there = path.exists()
    try:
        written = create_models_file(project, replace=force)
    except (ManifestError, LockError) as error:
        fail(str(error))
    if not written:
        fail(
            f"{path} already exists; open it in an editor to change it, "
            "or pass --force to replace it"
        )

    typer.echo(f"Replaced {path}" if was_there else f"Created {path}")
    typer.echo("Open it in an editor to change a model.")
    typer.echo(
        "A key is never written there: set ANTHROPIC_API_KEY or OPENAI_API_KEY in your shell."
    )
    typer.echo("'semantic-agent models' shows whether each model can be reached.")
