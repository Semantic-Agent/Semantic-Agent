"""Tools that look at the project as a whole.

One tool so far:

* ``check_project``  do the files of every ontology say what the records say?

The work is done by ``check_as_text`` in ``check.py``, which the chat's
``/check`` prints as well. The terminal command ``semantic-agent check``
runs this tool and prints what it gives (``run_tool`` in ``cli_common.py``),
so the command and the tool cannot come to differ.
"""

from __future__ import annotations

from semantic_agent.check import check_as_text
from semantic_agent.tools.registry import Arguments, Tool, ToolContext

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
]
