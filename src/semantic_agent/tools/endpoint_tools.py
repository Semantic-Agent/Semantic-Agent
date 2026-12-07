"""Tools that look at the project's endpoints, the SPARQL servers it runs.

An endpoint is a SPARQL server that the program starts, loads and stops for
the project (see the ``endpoints/`` folder). It holds the long-term memory,
which ``query_memory`` asks. One tool so far:

* ``endpoint_status``  is each endpoint running, and where?

Starting and stopping an endpoint is left to a person.

The line that describes one endpoint is written by ``status_line`` in
``endpoints/driver.py``, which ``endpoint up`` and ``endpoint down`` print
as well. The terminal command ``semantic-agent endpoint status`` runs this
tool and prints what it gives (``run_tool`` in ``cli_common.py``), so the
command and the tool cannot come to differ.
"""

from __future__ import annotations

from pydantic import Field

from semantic_agent.endpoints import drivers_to_act_on, status_line
from semantic_agent.tools.registry import Arguments, Tool, ToolContext

# ---------------------------------------------------------------------------
# endpoint_status
# ---------------------------------------------------------------------------


class EndpointStatusArguments(Arguments):
    endpoint: str | None = Field(
        default=None,
        description="The name of one endpoint in the manifest. Leave out for every endpoint.",
    )


def endpoint_status(context: ToolContext, arguments: EndpointStatusArguments) -> str:
    """Say whether each endpoint is running: one line for each.

    Looking does not start or stop anything. If there is no endpoint of that
    name, or none at all, the error says so (``drivers_to_act_on``).
    """

    drivers = drivers_to_act_on(context.workspace, arguments.endpoint)
    lines = [status_line(driver.status()) for driver in drivers]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="endpoint_status",
        group="endpoint",
        effect="read",
        command="endpoint status",
        description=(
            "Say whether the project's SPARQL endpoints are running. The answer has one "
            "line for each endpoint: its name, then 'running at' the address that takes "
            "queries and the process id of the server, or 'stopped'. Name one endpoint, or "
            "leave the name out for every endpoint of the project. Nothing is started or "
            "stopped. Use it before you ask the long-term memory (query_memory), which "
            "needs a running endpoint, or when a tool says that the endpoint is not "
            "running. If an endpoint is stopped, a person starts it."
        ),
        parameters=EndpointStatusArguments,
        handler=endpoint_status,
    ),
]
