"""Endpoints: the SPARQL servers that Semantic Agent runs for a workspace.

The files in this folder:

* ``driver.py``    what every engine must be able to do (start, stop, status, load, query, ...)
* ``oxigraph.py``  how those actions are carried out with Oxigraph
* ``process.py``   how a server is started in the background and found again

Other parts of the program import from here, for example::

    from semantic_agent.endpoints import driver_for

    driver = driver_for(workspace, "workspace")
    driver.start()
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.endpoints.driver import EndpointDriver, EndpointError, EndpointStatus
from semantic_agent.endpoints.oxigraph import OxigraphDriver

# Only needed by the type checker, not when the program runs.
if TYPE_CHECKING:
    from semantic_agent.workspace import Workspace

# The names other parts of the program are meant to import from this package.
__all__ = ["EndpointDriver", "EndpointError", "EndpointStatus", "driver_for", "the_driver"]


def driver_for(workspace: Workspace, name: str) -> EndpointDriver:
    """Return the driver for the endpoint called ``name`` in the manifest.

    Raises:
        EndpointError: if the manifest has no endpoint with that name.
    """

    config = workspace.config.endpoints.get(name)
    if config is None:
        # Help the user by listing the names that do exist.
        declared = ", ".join(sorted(workspace.config.endpoints))
        if not declared:
            declared = "none"
        msg = f"no endpoint named '{name}' in {workspace.manifest} (declared: {declared})"
        raise EndpointError(msg)

    # Each endpoint gets its own folder: .semantic-space/cache/endpoints/<name>/
    state_dir = workspace.cache_dir / "endpoints" / name

    # Oxigraph is the only engine so far, so every endpoint gets an Oxigraph
    # driver. When a second engine is added, this is the place to choose
    # between them by looking at `config.engine`.
    return OxigraphDriver(name=name, config=config, state_dir=state_dir)


def the_driver(workspace: Workspace, name: str | None = None) -> EndpointDriver:
    """Return the driver for the one endpoint a command should use.

    If ``name`` is given, that endpoint. If not, the workspace's only
    endpoint; a workspace with several must say which one is meant.

    Raises:
        EndpointError: if there is no such endpoint, no endpoint at all, or
            several and no name.
    """

    if name is not None:
        return driver_for(workspace, name)

    names = sorted(workspace.config.endpoints)
    if not names:
        msg = f"{workspace.manifest} declares no endpoints"
        raise EndpointError(msg)
    if len(names) > 1:
        msg = "the workspace has several endpoints; say which with --endpoint: " + ", ".join(names)
        raise EndpointError(msg)
    return driver_for(workspace, names[0])
