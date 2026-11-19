"""Ask the long-term memory a question, in SPARQL.

``ask_memory`` sends one query to the endpoint and returns the answer as
text. It only lets *reading* queries through:

* an update (INSERT, DELETE, ...) is refused, because the memory is written
  only by verifying blocks, never by a query;
* ``SERVICE`` is refused, because it sends part of the query, and so part
  of the data, to another server.

The server would refuse an update at its query address as well. We check
first so that the person, or the model, gets a clear explanation.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from rdflib.plugins.sparql.algebra import translateQuery
from rdflib.plugins.sparql.parser import parseQuery

from semantic_agent.debug import in_one_line
from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory.vocabulary import SA

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.endpoints import EndpointDriver

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)
# Prefixes a query may use without declaring them.
_KNOWN_PREFIXES = {
    "sa": str(SA),
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
}

# The word SERVICE in a query sends part of it to another server.
_SERVICE_KEYWORD = re.compile(r"\bSERVICE\b", re.IGNORECASE)

# What rdflib calls the four kinds of reading query, and our word for each.
_KIND_OF = {
    "SelectQuery": "SELECT",
    "AskQuery": "ASK",
    "ConstructQuery": "CONSTRUCT",
    "DescribeQuery": "DESCRIBE",
}


class MemoryQueryError(SemanticAgentError):
    """A query on the memory was refused or could not be read.

    The message is written for whoever asked, a person or a language model.
    """


def ask_memory(driver: EndpointDriver, query: str, *, limit: int = 200) -> str:
    """Send one reading query to the endpoint and return the answer as text.

    * SELECT gives a table: a line of column names, then one line per row,
      columns separated by tabs. At most ``limit`` rows are returned.
    * ASK gives "yes" or "no".
    * CONSTRUCT and DESCRIBE give statements, as Turtle.

    The prefixes ``sa:``, ``rdf:``, ``rdfs:``, ``owl:``, ``xsd:`` and
    ``skos:`` may be used without declaring them.

    Raises:
        MemoryQueryError: if the query is not a reading query, uses SERVICE,
            or is not valid SPARQL.
        EndpointError: if the endpoint is not running or cannot answer.
    """

    as_written = query  # for the debug log: the query before prefixes are put in front
    query = _with_known_prefixes(query)
    kind = _kind_of(query)
    log.debug("asking the memory, a %s query: %s", kind, in_one_line(as_written))

    if kind in ("CONSTRUCT", "DESCRIBE"):
        turtle = driver.query(query, "text/turtle").decode("utf-8").strip()
        log.debug("the answer: %d line(s) of Turtle", len(turtle.splitlines()))
        return turtle

    answer = json.loads(driver.query(query, "application/sparql-results+json"))
    if kind == "ASK":
        # The JSON answer of an ASK query is {"boolean": true} or {"boolean": false}.
        log.debug("the answer: %s", "yes" if answer["boolean"] else "no")
        return "yes" if answer["boolean"] else "no"
    log.debug(
        "the answer: %d row(s); at most %d are shown", len(answer["results"]["bindings"]), limit
    )
    return _as_table(answer, limit)


def _with_known_prefixes(query: str) -> str:
    """Put a declaration in front of the query for each known prefix it does not declare."""

    declarations = ""
    for prefix, namespace in _KNOWN_PREFIXES.items():
        # Does the query declare this prefix itself, as in "PREFIX sa: <...>"?
        declared = re.search(rf"\bPREFIX\s+{prefix}:", query, re.IGNORECASE)
        if not declared:
            declarations += f"PREFIX {prefix}: <{namespace}>\n"
    return declarations + query


def _kind_of(query: str) -> str:
    """Return "SELECT", "ASK", "CONSTRUCT" or "DESCRIBE"; refuse everything else."""

    if _SERVICE_KEYWORD.search(query):
        log.debug("refused a query on the memory: it uses SERVICE")
        msg = "a query on the memory may not use SERVICE: the data stays on this endpoint"
        raise MemoryQueryError(msg)

    try:
        # rdflib's parser only knows reading queries. An update, or text
        # that is not SPARQL at all, makes it raise an error.
        algebra_name = translateQuery(parseQuery(query)).algebra.name
    except Exception as error:
        # rdflib raises several different error types here.
        log.debug("refused a query on the memory: it is not a reading query, or not SPARQL")
        msg = (
            "only reading queries (SELECT, ASK, CONSTRUCT, DESCRIBE) can be asked, "
            f"and this could not be read as one: {_first_line(str(error))}"
        )
        raise MemoryQueryError(msg) from error

    return _KIND_OF[algebra_name]


def _as_table(answer: dict[str, object], limit: int) -> str:
    """Write the JSON answer of a SELECT query as a table of text."""

    # The JSON answer looks like this:
    #   {"head": {"vars": ["block", "title"]},
    #    "results": {"bindings": [ {"block": {"type": "uri", "value": "urn:..."},
    #                               "title": {"type": "literal", "value": "About Author"}} ]}}
    names: list[str] = answer["head"]["vars"]  # type: ignore[index]
    rows: list[dict[str, dict[str, str]]] = answer["results"]["bindings"]  # type: ignore[index]

    lines = ["\t".join(names)]
    for row in rows[:limit]:
        cells = []
        for name in names:
            cell = row.get(name)  # a column can be empty in a row
            cells.append("" if cell is None else _cell_text(cell))
        lines.append("\t".join(cells))

    if len(rows) > limit:
        lines.append(f"... and {len(rows) - limit} more rows; narrow the query to see them")
    return "\n".join(lines)


def _cell_text(cell: dict[str, str]) -> str:
    """Write one value of an answer: an IRI as a short name or <...>, anything else as it is."""

    value = cell["value"]
    if cell["type"] == "uri":
        for prefix, namespace in _KNOWN_PREFIXES.items():
            if value.startswith(namespace):
                return f"{prefix}:{value[len(namespace) :]}"
        return f"<{value}>"
    if cell["type"] == "bnode":
        return f"_:{value}"
    # A literal: its text. A table has one row per line and tabs between the
    # columns, so a line break or a tab inside a value is written as the two
    # characters \n or \t.
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def _first_line(text: str) -> str:
    """Return the first line of an error message, without the position in the query.

    The position rdflib reports ("at char 294, line 7") counts the prefix
    declarations we put in front of the query, so it would point at the
    wrong place in what the person wrote.
    """

    first = text.strip().splitlines()[0] if text.strip() else text
    return re.sub(r"\s*\(at char \d+\), \(line:\d+, col:\d+\)", "", first)
