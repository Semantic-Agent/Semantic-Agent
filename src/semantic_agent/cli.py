"""Command-line interface for Semantic Agent."""

from __future__ import annotations

from typing import Annotated

import typer

from semantic_agent import __version__

app = typer.Typer(
    name="semantic-agent",
    help="Agents that work on OWL ontologies through a shared toolbox.",
    no_args_is_help=True,
    add_completion=False,
)


def _print_version(requested: bool) -> None:
    if requested:
        typer.echo(f"semantic-agent {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Run and manage Semantic Agent workspaces."""

    del version  # handled by the eager callback
