"""Tools for the project's endpoints, the SPARQL servers it runs.

An endpoint is a SPARQL server that the program starts, loads and stops for
the project (see the ``endpoints/`` folder). It holds the long-term memory,
which ``query_memory`` asks. Three tools:

* ``endpoint_status``  is each endpoint running, and where?
* ``start_endpoint``   start the server, and load every ontology and the
                       long-term memory into it
* ``stop_endpoint``    stop the server; what it holds is kept

Starting and stopping a server reaches outside the project: a program is
started on this machine, or ended. So the two tools have the effect
"outside". For a model they are run only after the user's yes in a chat,
or at its own judgement in a chat the user switched to auto mode, and not
at all where nobody can be asked (see ``levels.py``). The user is
asked only if something would be started or stopped: for an endpoint that
runs already, or is stopped already, the model reads so at once.

The line that describes one endpoint is written by ``status_line`` in
``endpoints/driver.py``. The terminal commands ``semantic-agent endpoint
status``, ``endpoint up`` and ``endpoint down`` run these tools and print
what they give (``run_tool`` in ``cli_common.py``), so a command and its
tool cannot come to differ.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.endpoints import EndpointError, drivers_to_act_on, status_line
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.memory import (
    drop_graphs_of_removed_ontologies,
    load_ontology_graph,
    sync_memory,
)
from semantic_agent.tools.registry import Arguments, Question, Tool, ToolContext
from semantic_agent.workspace import ontology_graph

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.endpoints import EndpointStatus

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
# start_endpoint and stop_endpoint
# ---------------------------------------------------------------------------


class StartEndpointArguments(Arguments):
    endpoint: str | None = Field(
        default=None,
        description="The name of one endpoint in the manifest. Leave out for every endpoint.",
    )


class StopEndpointArguments(Arguments):
    endpoint: str | None = Field(
        default=None,
        description="The name of one endpoint in the manifest. Leave out for every endpoint.",
    )


def start_endpoint(
    context: ToolContext, arguments: StartEndpointArguments
) -> tuple[str, str | None]:
    """Start endpoints, and load every ontology and the long-term memory into them.

    Each ontology goes into its own named graph, replacing what was loaded
    there before. The graph of an ontology that the project no longer has
    is taken out. An endpoint that runs already is not started a second
    time, and is loaded again.

    Returns:
        The lines that say what was done, and the problem if one endpoint
        could not be started or loaded after something had been done.
    """

    workspace = context.workspace
    drivers = drivers_to_act_on(workspace, arguments.endpoint)

    # Before starting anything, make sure every ontology file exists. It is
    # better to stop now than to start a server and fail halfway through.
    ontologies = sorted(workspace.config.ontologies)
    missing = [
        str(workspace.ontology_source(ontology))
        for ontology in ontologies
        if not workspace.ontology_source(ontology).is_file()
    ]
    if missing:
        msg = "ontology file(s) not found: " + ", ".join(missing)
        raise EndpointError(msg)

    # Start each endpoint, then load each ontology into its own graph, then
    # the long-term memory.
    lines: list[str] = []

    def done(line: str) -> None:
        """Keep a line for the answer, and show it now: loading can take a while."""

        lines.append(line)
        context.show_line(line)

    for driver in drivers:
        try:
            # One program starts a server at a time (see lock.py). Two that
            # started it at the same moment would both find the port free
            # and both start one; only one of the two servers gets the port,
            # and the pid file may then name the one that gave up.
            with project_lock(workspace.space):
                started = driver.start()
            done(status_line(started))
            for ontology in ontologies:
                triples = load_ontology_graph(workspace, driver, ontology)
                done(f"  loaded {ontology}: {triples} triples in <{ontology_graph(ontology)}>")
            # The endpoint keeps what it holds while its server is stopped.
            # An ontology that was taken out of the project meanwhile
            # ('semantic-agent remove') leaves the endpoint here. It is the
            # one thing a start takes away, so it is said, as what was
            # loaded is.
            every_ontology_graph = ontology_graph("")  # each graph's name begins like this
            for graph_name in drop_graphs_of_removed_ontologies(workspace, driver):
                removed = graph_name.removeprefix(every_ontology_graph)
                done(f"  dropped {removed}: no longer an ontology of the project")
            report = sync_memory(workspace, driver)
            done(
                f"  long-term memory: {report.verified} verified block version(s), "
                f"{report.decided} decided proposal(s)"
            )
        except SemanticAgentError as error:
            if not lines:
                raise  # nothing was done: the error is the whole answer
            # Something was done before it went wrong, and a server may be
            # running now. What was done is told, and then the problem.
            problem = context.words(
                for_a_person=str(error), for_a_model=error.for_a_model or str(error)
            )
            return "\n".join(lines), problem
    return "\n".join(lines), None


def stop_endpoint(context: ToolContext, arguments: StopEndpointArguments) -> str:
    """Stop endpoints. What they hold is kept on disk, and is there at the next start."""

    drivers = drivers_to_act_on(context.workspace, arguments.endpoint)
    return "\n".join(status_line(driver.stop()) for driver in drivers)


def _to_start(context: ToolContext, arguments: StartEndpointArguments) -> Question:
    """Say which endpoints would be started, as a question for the user.

    Raises:
        EndpointError: if every endpoint that is meant runs already. Then
            nothing would be started, the user is not asked, and the model
            reads this error.
    """

    statuses = _statuses(context, arguments.endpoint)
    stopped = [status.name for status in statuses if not status.running]
    if not stopped:
        names = [status.name for status in statuses]
        lines = "; ".join(status_line(status) for status in statuses)
        msg = f"{_capital(_named(names))} {_verb(names, 'is', 'are')} running already: {lines}."
        raise EndpointError(msg)

    servers = "a SPARQL server" if len(stopped) == 1 else "SPARQL servers"
    not_started = f"{_named(stopped)} {_verb(stopped, 'was', 'were')} not started."
    return Question(
        shown="",  # there is nothing to read first: the question says it all
        line=f"The assistant asks to start {_named(stopped)}, {servers} on this machine.",
        not_done=not_started,
        undecided=not_started,
        subject=", ".join(stopped),
        # A no to several endpoints is a no to each of them.
        subjects=tuple(stopped),
    )


def _to_stop(context: ToolContext, arguments: StopEndpointArguments) -> Question:
    """Say which endpoints would be stopped, as a question for the user.

    Raises:
        EndpointError: if every endpoint that is meant is stopped already.
            Then the user is not asked, and the model reads this error.
    """

    statuses = _statuses(context, arguments.endpoint)
    running = [status.name for status in statuses if status.running]
    if not running:
        names = [status.name for status in statuses]
        msg = f"{_capital(_named(names))} {_verb(names, 'is', 'are')} stopped already."
        raise EndpointError(msg)

    still_running = (
        f"{_named(running)} {_verb(running, 'was', 'were')} not stopped, "
        f"and {_verb(running, 'is', 'are')} still running."
    )
    whose = "Its" if len(running) == 1 else "Their"
    return Question(
        shown="",
        line=f"The assistant asks to stop {_named(running)}. {whose} stored data is kept.",
        not_done=still_running,
        undecided=still_running,
        subject=", ".join(running),
        subjects=tuple(running),
    )


def _statuses(context: ToolContext, endpoint: str | None) -> list[EndpointStatus]:
    """Return how each endpoint that is meant stands now: running or stopped."""

    return [driver.status() for driver in drivers_to_act_on(context.workspace, endpoint)]


def _named(names: list[str]) -> str:
    """Name endpoints in a sentence: "the endpoint 'a'", "the endpoints 'a', 'b' and 'c'"."""

    quoted = [f"'{name}'" for name in names]
    if len(quoted) == 1:
        return f"the endpoint {quoted[0]}"
    return f"the endpoints {', '.join(quoted[:-1])} and {quoted[-1]}"


def _verb(names: list[str], one: str, several: str) -> str:
    """Return the verb for one endpoint or for several: "is" or "are"."""

    return one if len(names) == 1 else several


def _capital(text: str) -> str:
    """Return ``text`` with a capital first letter, for the start of a sentence."""

    return text[:1].upper() + text[1:]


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
            "running. If an endpoint is stopped, ask to start it with start_endpoint; "
            "where you do not have that tool, the user starts it."
        ),
        parameters=EndpointStatusArguments,
        handler=endpoint_status,
    ),
    Tool(
        name="start_endpoint",
        group="endpoint",
        # A server is started on this machine: that reaches outside the project.
        effect="outside",
        command="endpoint up",
        description=(
            "Ask to start the project's SPARQL endpoint, which holds the long-term "
            "memory. The user is asked first, and it is done only if they say yes. "
            "Started, the endpoint is loaded with every ontology of the project and "
            "with the long-term memory, and the answer says so line by line. Name one "
            "endpoint, or leave the name out for every endpoint of the project. Use it "
            "when query_memory or sync_memory says that the endpoint is not running. "
            "If it runs already, you are told so and nothing is done."
        ),
        parameters=StartEndpointArguments,
        handler=start_endpoint,
        question=_to_start,
    ),
    Tool(
        name="stop_endpoint",
        group="endpoint",
        # A program on this machine is ended.
        effect="outside",
        command="endpoint down",
        description=(
            "Ask to stop the project's SPARQL endpoint. The user is asked first, and it "
            "is done only if they say yes. What the endpoint holds is kept, and is "
            "there again at the next start; while it is stopped, query_memory cannot "
            "be used. Name one endpoint, or leave the name out for every endpoint of "
            "the project. Use it only when the user wants the endpoint stopped. If it "
            "is stopped already, you are told so and nothing is done."
        ),
        parameters=StopEndpointArguments,
        handler=stop_endpoint,
        question=_to_stop,
    ),
]
