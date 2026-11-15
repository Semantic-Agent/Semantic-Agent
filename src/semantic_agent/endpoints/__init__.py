"""Managed SPARQL endpoints: local servers that Semantic Agent starts and stops itself."""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.endpoints.driver import EndpointDriver, EndpointError, EndpointStatus
from semantic_agent.endpoints.oxigraph import OxigraphDriver

if TYPE_CHECKING:
    from semantic_agent.workspace import Workspace

__all__ = ["EndpointDriver", "EndpointError", "EndpointStatus", "driver_for"]


def driver_for(workspace: Workspace, name: str) -> EndpointDriver:
    """Return the driver for the endpoint called ``name`` in ``workspace``.

    Raises:
        EndpointError: if the manifest declares no endpoint with that name.
    """

    config = workspace.config.endpoints.get(name)
    if config is None:
        declared = ", ".join(sorted(workspace.config.endpoints)) or "none"
        msg = f"no endpoint named '{name}' in {workspace.manifest} (declared: {declared})"
        raise EndpointError(msg)
    # ``engine`` currently admits one value; further engines branch here.
    return OxigraphDriver(
        name=name,
        config=config,
        state_dir=workspace.state_dir / "endpoints" / name,
    )
