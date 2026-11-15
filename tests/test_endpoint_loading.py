"""Tests for loading ontology files into an endpoint's named graphs.

Most tests here start a real Oxigraph server (through the ``running``
fixture below) and load two tiny ontologies written out in this file.
The fixtures ``driver`` and ``endpoint_workspace`` come from ``conftest.py``.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver, EndpointError
from semantic_agent.workspace import MANIFEST_NAME, Workspace, ontology_graph

runner = CliRunner()

# Two tiny ontologies, in two different file formats. The comment after each
# says how many triples (statements) it contains; the tests check that number.
PEOPLE_TTL = """\
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <http://example.org/people#> .

ex:Person a owl:Class .
ex:Author a owl:Class ; rdfs:subClassOf ex:Person .
"""  # 3 triples

PAPERS_RDFXML = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="http://example.org/papers#Paper"/>
</rdf:RDF>
"""  # 1 triple


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` (and its folder) containing ``text``; return the path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def running(driver: EndpointDriver, oxigraph_installed: None) -> EndpointDriver:
    """The ``main`` endpoint, started; skipped when Oxigraph is not installed."""

    driver.start()
    return driver


def test_load_reports_the_number_of_triples_in_the_graph(
    running: EndpointDriver, tmp_path: Path
) -> None:
    people = write(tmp_path / "people.ttl", PEOPLE_TTL)

    assert running.load(ontology_graph("people"), people) == 3


def test_loading_again_replaces_the_graph_instead_of_adding_to_it(
    running: EndpointDriver, tmp_path: Path
) -> None:
    graph = ontology_graph("people")
    people = write(tmp_path / "people.ttl", PEOPLE_TTL)
    running.load(graph, people)

    assert running.load(graph, people) == 3
    assert running.load(graph, write(tmp_path / "papers.owl", PAPERS_RDFXML)) == 1


def test_each_graph_is_loaded_independently(running: EndpointDriver, tmp_path: Path) -> None:
    people = write(tmp_path / "people.ttl", PEOPLE_TTL)
    papers = write(tmp_path / "papers.owl", PAPERS_RDFXML)

    running.load(ontology_graph("people"), people)
    running.load(ontology_graph("papers"), papers)

    assert running.load(ontology_graph("people"), people) == 3  # untouched by the papers load


def test_loaded_graph_survives_a_restart(running: EndpointDriver, tmp_path: Path) -> None:
    graph = ontology_graph("people")
    people = write(tmp_path / "people.ttl", PEOPLE_TTL)
    running.load(graph, people)

    running.stop()
    running.start()

    assert running.load(graph, write(tmp_path / "empty.ttl", "")) == 0  # the graph is reachable
    assert running.load(graph, people) == 3


def test_malformed_file_is_rejected_with_the_parser_message(
    running: EndpointDriver, tmp_path: Path
) -> None:
    broken = write(tmp_path / "broken.ttl", "this is not turtle\n")

    with pytest.raises(EndpointError, match=r"could not load .*broken\.ttl: .*line 1"):
        running.load(ontology_graph("broken"), broken)


def test_unsupported_file_type_is_rejected_before_contacting_the_server(
    driver: EndpointDriver, tmp_path: Path
) -> None:
    with pytest.raises(EndpointError, match="unsupported file type"):
        driver.load(ontology_graph("notes"), write(tmp_path / "notes.txt", "hello"))


def test_loading_into_a_stopped_endpoint_says_how_to_start_it(
    driver: EndpointDriver, tmp_path: Path
) -> None:
    people = write(tmp_path / "people.ttl", PEOPLE_TTL)

    with pytest.raises(EndpointError, match=r"not running.*endpoint up"):
        driver.load(ontology_graph("people"), people)


def test_graph_iri_that_could_escape_the_query_is_refused(
    driver: EndpointDriver, tmp_path: Path
) -> None:
    people = write(tmp_path / "people.ttl", PEOPLE_TTL)

    with pytest.raises(ValueError, match="not a valid graph IRI"):
        driver.load("urn:x> { } } DROP ALL #", people)


def declare(workspace: Workspace, ontologies: dict[str, str]) -> None:
    """Append ontology declarations to the workspace manifest."""

    with (workspace.root / MANIFEST_NAME).open("a", encoding="utf-8") as manifest:
        for name, source in ontologies.items():
            manifest.write(f'[ontologies.{name}]\nsource = "{source}"\n')


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_up_loads_every_declared_ontology(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    root = endpoint_workspace.root
    write(root / "ontologies" / "people.ttl", PEOPLE_TTL)
    write(root / "ontologies" / "papers.owl", PAPERS_RDFXML)
    declare(
        endpoint_workspace, {"people": "ontologies/people.ttl", "papers": "ontologies/papers.owl"}
    )

    result = runner.invoke(app, ["endpoint", "up", "--workspace", str(root)])

    assert result.exit_code == 0
    assert "loaded papers: 1 triples in <urn:semantic-agent:ontology:papers>" in result.output
    assert "loaded people: 3 triples in <urn:semantic-agent:ontology:people>" in result.output
    assert driver.status().running is True


def test_endpoint_up_does_not_start_anything_when_an_ontology_file_is_missing(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    declare(endpoint_workspace, {"people": "ontologies/people.ttl"})

    result = runner.invoke(app, ["endpoint", "up", "--workspace", str(endpoint_workspace.root)])

    assert result.exit_code == 1
    assert "ontology file(s) not found" in result.output
    assert driver.status().running is False
