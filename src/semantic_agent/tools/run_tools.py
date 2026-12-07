"""Tools that read the records of earlier runs: the runs of agents, and the chats.

Every run of an agent, and every chat, is kept in the project as a record
(see ``agents/record.py``): what the model was sent, what it said, which
tools it called, and what came back. Three tools read them:

* ``list_runs``  the runs kept in the project, one per line
* ``show_run``   one run, step by step
* ``show_cost``  the tokens used so far by the chat or run the tool is called in

The text is written by ``runs_as_text``, ``run_as_text`` and
``cost_as_text`` in ``agents/record.py``, beside the record itself. The
terminal commands ``semantic-agent run list`` and ``semantic-agent run
show`` run the first two tools and print what they give (``run_tool`` in
``cli_common.py``), so a command and its tool cannot come to differ.

``show_cost`` has no terminal command: it is about the chat it is called
in, and at the terminal there is none. In a chat the person's ``/cost``
prints the same count. The tool reads the record of its own chat from the
project, so it needs that record to be up to date while a turn is under
way: a turn saves the record before it runs the tools of a step (see
``take_turn`` in ``agents/loop.py``).

``agents/record.py`` is imported inside each tool, not at the top of this
file. Importing anything from the ``agents`` folder first runs
``agents/__init__.py``, which imports ``agents/loop.py``, which imports this
folder of tools. Imported at the top, each folder would find the other only
half loaded, and Python would stop the program with an ImportError (a
"circular import"). Inside a tool the import is done when the tool runs, and
by then both folders are loaded.
"""

from __future__ import annotations

from pydantic import Field

from semantic_agent.tools.registry import Arguments, Tool, ToolContext, ToolError

# ---------------------------------------------------------------------------
# list_runs
# ---------------------------------------------------------------------------


class ListRunsArguments(Arguments):
    """``list_runs`` takes no arguments."""


def list_runs(context: ToolContext, _arguments: ListRunsArguments) -> str:
    """List the runs kept in the project, oldest first, one per line.

    A run file that cannot be read stops the list: ``RunStore.all`` raises
    a ``RunError`` that names the file, and the registry hands its message
    back as what went wrong.
    """

    # Imported here, not at the top: see the top of this file.
    from semantic_agent.agents.record import RunStore, runs_as_text

    return runs_as_text(RunStore(context.workspace.runs_dir).all())


# ---------------------------------------------------------------------------
# show_run
# ---------------------------------------------------------------------------


class ShowRunArguments(Arguments):
    run: str = Field(description="The id of a run or a chat, such as r-3f9a1c0b72.")
    full: bool = Field(
        default=False,
        description=(
            "True to have every text whole. Without it, a text of more than 400 characters "
            "is cut, and the cut says how many characters are left out and that '--full "
            "shows all': --full is this argument, as a person types it at the terminal."
        ),
    )


def show_run(context: ToolContext, arguments: ShowRunArguments) -> str:
    """Return one run: what was asked, each step, and how it ended.

    A run that does not exist, or whose file cannot be read, is a
    ``RunError`` from ``RunStore.get``, which the registry hands back as
    what went wrong.
    """

    # Imported here, not at the top: see the top of this file.
    from semantic_agent.agents.record import RunStore, run_as_text

    run = RunStore(context.workspace.runs_dir).get(arguments.run)
    return run_as_text(run, full=arguments.full)


# ---------------------------------------------------------------------------
# show_cost
# ---------------------------------------------------------------------------


class ShowCostArguments(Arguments):
    """``show_cost`` takes no arguments."""


def show_cost(context: ToolContext, _arguments: ShowCostArguments) -> str:
    """Say how many tokens the chat or run that calls this tool has used so far.

    Which run that is, the tool reads from who is calling it; the count
    comes from that run's record in the project.

    Raises:
        ToolError: if the tool is not called in a chat or a run: from the
            terminal, or by another chat program.
    """

    # Imported here, not at the top: see the top of this file.
    from semantic_agent.agents.record import RunStore, cost_as_text, run_id_of

    run_id = run_id_of(context.caller)
    if run_id is None:
        msg = (
            "show_cost counts the tokens of the chat or run it is called in, and it was not "
            "called in one. The tool show_run, or 'semantic-agent run show ID', gives the "
            "tokens of a run that is kept"
        )
        raise ToolError(msg)
    run = RunStore(context.workspace.runs_dir).get(run_id)
    return cost_as_text(run) + "."


# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="list_runs",
        group="runs",
        effect="read",
        command="run list",
        description=(
            "List the runs kept in the project, oldest first: every run of an agent, and every "
            "chat with the person. One line each: the run's id, when it started (UTC), the "
            "agent, how it ended, how many steps it took, and what it was asked, cut at 60 "
            "characters ('(chat)' for a chat). Use it to find an earlier chat or run, then "
            "read it with show_run."
        ),
        parameters=ListRunsArguments,
        handler=list_runs,
    ),
    Tool(
        name="show_run",
        group="runs",
        effect="read",
        command="run show",
        description=(
            "Return one run of an agent, or one chat, step by step: first what it was asked, "
            "on which model, and how many tokens it took; then for each step what the model "
            "was sent, what it said, and each tool it called with the answer; at the end how "
            "it ended, and its result if it handed one in. Long texts are cut unless full is "
            "true. Use it to see what was said or done in an earlier chat or run of the "
            "project; list_runs gives the ids."
        ),
        parameters=ShowRunArguments,
        handler=show_run,
    ),
    Tool(
        name="show_cost",
        group="runs",
        effect="read",
        description=(
            "Say how many tokens this conversation has used so far: how many were sent to "
            "the model in all its steps together, how many of those the provider had kept "
            "from before (cached), and how many the model wrote; and about how long the "
            "conversation is now, which is what the last step sent. Use it when the person "
            "asks what the chat has used or cost, or whether it is getting long. It counts "
            "tokens, not money: what a token costs depends on the model and the plan."
        ),
        parameters=ShowCostArguments,
        handler=show_cost,
    ),
]
