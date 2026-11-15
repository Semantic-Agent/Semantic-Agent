import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from semantic_agent.endpoints import EndpointDriver, driver_for
from semantic_agent.endpoints import oxigraph as oxigraph_module
from semantic_agent.workspace import MANAGED_HOST, MANIFEST_NAME, Workspace


@pytest.fixture
def free_port() -> int:
    """A loopback port that nothing is listening on right now."""

    with socket.socket() as probe:
        probe.bind((MANAGED_HOST, 0))
        port: int = probe.getsockname()[1]
    return port


@pytest.fixture
def endpoint_workspace(tmp_path: Path, free_port: int) -> Workspace:
    """A workspace declaring one managed endpoint, ``main``, on a free port."""

    (tmp_path / MANIFEST_NAME).write_text(
        f'[endpoints.main]\nkind = "managed"\nport = {free_port}\n', encoding="utf-8"
    )
    return Workspace.load(tmp_path)


@pytest.fixture
def driver(endpoint_workspace: Workspace) -> Iterator[EndpointDriver]:
    """Driver for the ``main`` endpoint; the server is stopped after the test."""

    endpoint_driver = driver_for(endpoint_workspace, "main")
    yield endpoint_driver
    endpoint_driver.stop()


@pytest.fixture
def oxigraph_installed() -> None:
    """Skip the requesting test when the Oxigraph program is not installed."""

    if oxigraph_module._find_binary() is None:
        pytest.skip("the oxigraph program is not installed")
