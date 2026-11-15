"""The contract every managed-endpoint engine implements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class EndpointError(Exception):
    """A managed endpoint could not be found, started or stopped."""


@dataclass(frozen=True, slots=True)
class EndpointStatus:
    """Point-in-time state of one managed endpoint."""

    name: str
    engine: str
    running: bool
    sparql_url: str
    pid: int | None = None


class EndpointDriver(Protocol):
    """Starts, stops and inspects one local SPARQL server."""

    def start(self) -> EndpointStatus:
        """Start the server and return once it answers queries.

        Starting an endpoint that is already running is not an error.

        Raises:
            EndpointError: if the server cannot be started.
        """
        ...

    def stop(self) -> EndpointStatus:
        """Stop the server. Stopping an endpoint that is not running is not an error."""
        ...

    def status(self) -> EndpointStatus:
        """Report whether the server is running, without changing it."""
        ...
