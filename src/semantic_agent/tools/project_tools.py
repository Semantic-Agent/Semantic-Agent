"""Tools that look at the project as a whole.

Three tools so far:

* ``check_project``  do the files of every ontology say what the records say?
* ``show_status``    what does the project declare: its ontologies and endpoints?
* ``show_config``    which settings are in force, and which file does each come from?

None does the work itself. Each returns the text of a function that is
written once, elsewhere:

* ``check_project``  ``check_as_text`` in ``check.py``       (also the chat's ``/check``)
* ``show_status``    ``status_as_text`` in ``workspace.py``  (also the chat's ``/status``)
* ``show_config``    ``config_as_text`` in ``workspace.py``

The terminal commands ``semantic-agent check``, ``semantic-agent status``
and ``semantic-agent config`` run these tools and print what they give
(``run_tool`` in ``cli_common.py``), so a command and its tool cannot come
to differ. One command does a little more than its tool: ``config`` also
works outside any project, where there is no workspace and so no tool to
run, and it has ``--create`` (see ``cli_config.py``).
"""

from __future__ import annotations

from semantic_agent.check import check_as_text
from semantic_agent.tools.registry import Arguments, Tool, ToolContext
from semantic_agent.workspace import config_as_text, status_as_text

# ---------------------------------------------------------------------------
# check_project
# ---------------------------------------------------------------------------


class CheckProjectArguments(Arguments):
    """``check_project`` takes no arguments."""


def check_project(
    context: ToolContext, _arguments: CheckProjectArguments
) -> tuple[str, str | None]:
    """Check every ontology of the project, and say what was found.

    Returns two things, as a tool does that looks whether something is in
    order (see ``Tool.handler``): the listing, and the problem. The problem
    is ``None`` when everything is as recorded.
    """

    return check_as_text(context.workspace)


# ---------------------------------------------------------------------------
# show_status
# ---------------------------------------------------------------------------


class ShowStatusArguments(Arguments):
    """``show_status`` takes no arguments."""


def show_status(context: ToolContext, _arguments: ShowStatusArguments) -> tuple[str, str | None]:
    """List what the project declares, and say whether every ontology file is there.

    Returns two things, as a tool does that looks whether something is in
    order (see ``Tool.handler``): the listing, and the problem. The problem
    is ``None`` when the file of every ontology is there.
    """

    return status_as_text(context.workspace)


# ---------------------------------------------------------------------------
# show_config
# ---------------------------------------------------------------------------


class ShowConfigArguments(Arguments):
    """``show_config`` takes no arguments."""


def show_config(context: ToolContext, _arguments: ShowConfigArguments) -> str:
    """List the settings in force for the project, each with the file it comes from.

    The text never holds a password: one written into a model's address is
    shown as ``***`` (see ``config_as_text``). That matters here more than
    anywhere, because what a tool returns is given to a language model.
    For the same reason a model's key is never in it: only the name of the
    variable that holds the key, and whether it is set.
    """

    # Imported here, not at the top: the agents use the tools, so the two
    # folders cannot each import the other at the top.
    from semantic_agent.agents.providers import what_models_need

    workspace = context.workspace
    settings = workspace.settings
    return config_as_text(
        settings,
        manifest=workspace.manifest,
        uses_system=workspace.uses_system,
        folder=workspace.root,
        levels=workspace.config.levels,
        profile=workspace.config.switches.profile,
        # Under each model: whether its key, sign-in or program is there.
        needs=what_models_need(settings.models),
    )


# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="check_project",
        group="project",
        effect="read",
        command="check",
        description=(
            "Check that the files of every ontology say what the project's records say. "
            "Every accepted proposal is carried out again in memory, starting from the file "
            "the ontology is read from, and the result is compared with the files on disk. "
            "Nothing is changed. The answer names each ontology with what was found below "
            "it, one finding per line, marked 'ok' or 'PROBLEM'; its last line says how many "
            "problems there are, if any. Use it when something a tool returned does not fit "
            "what was accepted before, or when the person asks whether the project is in order."
        ),
        parameters=CheckProjectArguments,
        handler=check_project,
    ),
    Tool(
        name="show_status",
        group="project",
        effect="read",
        command="status",
        description=(
            "List what the project declares: the project folder and its workspace, every "
            "ontology by name with the file it is read from, and every SPARQL endpoint with "
            "its address. An ontology whose file is not there is marked '[file not found]', "
            "and the last line then says how many files are missing and what to do about "
            "it. Nothing is changed. Use it when the person asks what the project holds or "
            "where a file is, or when an ontology cannot be read. It does not say what is "
            "inside an ontology (list_ontologies does), nor whether an endpoint is running."
        ),
        parameters=ShowStatusArguments,
        handler=show_status,
    ),
    Tool(
        name="show_config",
        group="project",
        effect="read",
        command="config",
        description=(
            "List the settings in force for the project, and where each one comes from: the "
            "project's manifest ('project'), the system settings file ('system'), or neither "
            "('built in'). The answer names the two files, then the person's name, every "
            "language model that can be used (its ID, where requests to it go, and its "
            "effort if one is set), and what agents use unless told otherwise: the model, "
            "the most steps and seconds a run may take, and how many lines of a class "
            "hierarchy an agent is shown when it starts. A password in a model's address is "
            "shown as '***'. Nothing is changed. Use it when the person asks which models "
            "are declared or which limits hold, or why a setting is not what they wrote: "
            "the project's value wins over the system's. It shows what the two files say: a "
            "model, effort or number of steps that the person has chosen for the chat alone "
            "is not shown here."
        ),
        parameters=ShowConfigArguments,
        handler=show_config,
    ),
]
