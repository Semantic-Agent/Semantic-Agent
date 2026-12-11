"""The ``semantic-agent chatgpt login`` and ``semantic-agent chatgpt logout`` commands.

They connect the person's ChatGPT subscription to this tool, so that agents
can use the models of that plan, counted against its allowance, without an
API key::

    semantic-agent chatgpt login              sign in through the browser, then choose a model
    semantic-agent chatgpt logout             end the session on this computer
    semantic-agent chatgpt logout --forget    the same, and remove the saved accounts too

The commands are grouped under ``chatgpt`` because it is ChatGPT that one
signs in to. Nobody signs in to Semantic Agent itself.

This file only deals with the terminal: which questions are asked, how the
sign-in link is shown, what is printed. The sign-in itself is in
``chatgpt_auth.py`` and ``chatgpt_oauth.py``. The chosen model is written
into the system's models file as ``[models.chatgpt]`` (``system.py``).
"""

import os
from subprocess import DEVNULL, Popen
from sys import platform
from threading import Thread
from typing import Annotated

import typer

from semantic_agent import chatgpt_auth
from semantic_agent.chatgpt_oauth import USAGE_URL
from semantic_agent.cli_common import fail
from semantic_agent.errors import SemanticAgentError
from semantic_agent.system import save_chatgpt_model, system_models_path

# A group of sub-commands: "semantic-agent chatgpt login", "... chatgpt logout".
chatgpt_app = typer.Typer(
    help="Use your ChatGPT plan: connect it to this tool, or disconnect it.",
    no_args_is_help=True,
)


def _choice(prompt: str, options: list[str], default: int) -> int:
    """Print numbered options and ask for one. Returns the number chosen, from 0."""

    for number, option in enumerate(options):
        typer.echo(f"  {number}  {option}")
    while True:
        chosen: int = typer.prompt(prompt, type=int, default=default)
        if 0 <= chosen < len(options):
            return chosen
        typer.echo(f"Enter a number between 0 and {len(options) - 1}.")


def _choose_account(labels: dict[str, str], active: str | None) -> str | None:
    """Ask which saved account to sign in for.

    ``labels`` maps the client ID of each saved account to its name.
    Returns the client ID chosen, or None for "another account". With no
    saved account there is nothing to ask.
    """

    if not labels:
        return None
    ids = list(labels)
    options = ["Use another ChatGPT account or workspace"]
    options.extend(f"{labels[key]} ({key})" for key in ids)
    default = ids.index(active) + 1 if active in ids else 1
    chosen = _choice("ChatGPT account", options, default)
    return ids[chosen - 1] if chosen else None


def _open_desktop_browser(url: str) -> bool:
    """Try to open ``url`` in the desktop's browser. Returns False if there is no desktop."""

    # macOS has "open". On Linux, "xdg-open" needs a graphical session.
    if platform == "darwin":
        opener = "open"
    elif os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        opener = "xdg-open"
    else:
        return False
    try:
        process = Popen(
            [opener, url], stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL, start_new_session=True
        )
    except OSError:
        return False
    # Some desktop launchers wait for the browser to close. Reap the process in the
    # background so the terminal is already listening when the browser follows the link.
    Thread(target=process.wait, daemon=True).start()
    return True


def _show_sign_in_link(url: str, port: int) -> None:
    """Show the person the sign-in link, and what to do with it.

    The link points to this computer (127.0.0.1). If the terminal runs on
    another machine, reached over SSH, the person's browser cannot follow
    it until the port is forwarded; the command for that is printed first.
    """

    over_ssh = any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))
    if over_ssh:
        typer.echo("In a second terminal on your own computer, forward the sign-in port first.")
        typer.echo("Replace YOUR_SSH_HOST with your usual SSH destination.")
        typer.echo(
            f"ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:{port}:127.0.0.1:{port} YOUR_SSH_HOST"
        )
        typer.echo("Keep the tunnel open until sign-in finishes.")
    if not over_ssh and _open_desktop_browser(url):
        typer.echo("Opening ChatGPT sign-in in your desktop browser.")
        typer.echo("If a window doesn't appear, copy this link into your browser.")
    else:
        typer.echo("Open this link in your usual web browser to continue with ChatGPT.")
    typer.echo(url)
    typer.echo("Waiting for approval. Press Ctrl-C to cancel.")


@chatgpt_app.command("login")
def login() -> None:
    """Connect your ChatGPT plan: sign in through your browser, then choose a model.

    Agents and the chat can then use the models of your ChatGPT subscription,
    counted against its allowance, without an API key.
    """
    try:
        # Step 1: sign in. This waits until the browser has come back.
        client_id = chatgpt_auth.sign_in(_choose_account, _show_sign_in_link)
        typer.echo(f"ChatGPT plan connected. Manage usage at {USAGE_URL}")

        # Step 2: choose a model of the account, and save it for the commands
        # that use a model. Number 0 leaves the settings as they are.
        models = chatgpt_auth.available_models(client_id)
        typer.echo(f"Choose a model to save as [models.chatgpt] in {system_models_path()}.")
        typer.echo("If this is the only configured model, commands use it by default.")
        options = ["Keep current model settings"]
        options.extend(f"{label} ({slug})" for slug, label in models)
        choice = _choice("Model", options, 0)
        if choice:
            slug = models[choice - 1][0]
            save_chatgpt_model(slug)
            typer.echo(f"Saved {slug}. In your project run 'semantic-agent chat --model chatgpt'.")
    except SemanticAgentError as error:
        fail(str(error))


@chatgpt_app.command("logout")
def logout(
    forget: Annotated[
        bool,
        typer.Option(
            "--forget",
            help="Also remove the saved accounts from this computer: the next login starts anew.",
        ),
    ] = False,
) -> None:
    """Disconnect your ChatGPT plan: end its session on this computer.

    The accounts you signed in for stay in the list that 'chatgpt login'
    shows, without their sessions. With --forget they are removed as well.
    """
    try:
        forgotten = chatgpt_auth.sign_out(forget=forget)
    except SemanticAgentError as error:
        fail(str(error))
    message = "Signed out of ChatGPT on this computer."
    # With --forget: say how many saved accounts went. If none was saved,
    # the first sentence is all there is to say.
    if forgotten:
        accounts = "account" if forgotten == 1 else "accounts"
        message += f" Removed {forgotten} saved {accounts}: the next login starts anew."
    typer.echo(message)
