"""Ask the long-term memory a question, in SPARQL.

``ask_memory`` sends one query to the endpoint and returns the answer as
text. It only lets *reading* queries through:

* an update (INSERT, DELETE, ...) is refused, because the memory is written
  only by verifying blocks, never by a query;
* ``SERVICE`` is refused, because it sends part of the query, and so part
  of the data, to another server.

The server would refuse an update at its query address as well. We check
first so that the person, or the model, gets a clear explanation.

**SERVICE is looked for twice**, since the server has no switch that turns
it off, and our check is all that stands before it:

1. in the query as rdflib parses it (``uses_service``), which finds a real
   SERVICE pattern however deep inside the query it is;
2. in the text of the query as it is written, without a parser
   (``_form_of_service_in``).

The second look is there because the check and the server are two programs,
and they do not read a query alike. Two differences are known:

* rdflib turns ``\u0022`` into a quotation mark before it reads the query;
  Oxigraph leaves it, inside a text, as it is;
* rdflib ends a comment at a line feed only; Oxigraph ends it at a carriage
  return as well.

With either, a SERVICE pattern can be part of a text or a comment for the
check, and a pattern for the server. But whatever the server carries out
stands in the text it is sent. So that text is looked at as it is, wherever
a parser would say the words stand.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from rdflib.plugins.sparql.algebra import translateQuery
from rdflib.plugins.sparql.parser import parseQuery

from semantic_agent.blocks import uses_service
from semantic_agent.debug import in_one_line
from semantic_agent.endpoints import EndpointError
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

# What rdflib calls the four kinds of reading query, and our word for each.
_KIND_OF = {
    "SelectQuery": "SELECT",
    "AskQuery": "ASK",
    "ConstructQuery": "CONSTRUCT",
    "DescribeQuery": "DESCRIBE",
}

# The form of a SERVICE pattern in the text of a query:
#
#     SERVICE <http://other.example/sparql> {
#     service silent ?endpoint {
#     SERVICE ex:there {
#
# the word, then perhaps the word SILENT, then an address, a variable or a
# prefixed name, then "{". White space and comments may stand between them.
# `_form_of_service_in` looks for it with the four expressions below.
# (`re.IGNORECASE` takes capitals and small letters alike.)
_SERVICE_WORD = re.compile("SERVICE", re.IGNORECASE)
_SILENT_WORD = re.compile("SILENT", re.IGNORECASE)
# White space and comments, as many as there are. A comment runs from "#" to
# the end of its line, and a line ends at a line feed or a carriage return.
_SPACE_AND_COMMENTS = re.compile(r"(?:\s|#[^\r\n]*)*")
# What a SERVICE pattern names the other server by:
#
#     <http://other.example/sparql>    an address in angle brackets
#     ?endpoint  or  $endpoint         a variable
#     ex:there                         a prefixed name: it has a colon
#
# Each is taken as widely as it can be written: a name goes on to the next
# white space, "{" or "#", and a "#" after a backslash belongs to it.
_NAME_OF_A_SERVER = re.compile(r"<[^<>\s]*>|[?$][^\s{#]+|[^\s{:#]*:(?:\\.|[^\s{#\\])*")
# How much of such a name is shown in a message, in characters.
_MOST_OF_A_NAME = 60

# How Oxigraph names the place of a mistake in a query: "error at 7:26", which
# is line 7, column 26. The two pairs of round brackets catch the two numbers.
_PLACE_IN_SERVER_ERROR = re.compile(r"\berror at (\d+):(\d+)")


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
    # How many lines the prefix declarations in front are: each is one line.
    lines_in_front = query.count("\n") - as_written.count("\n")

    if kind in ("CONSTRUCT", "DESCRIBE"):
        turtle = _answer_of(driver, query, "text/turtle", lines_in_front).decode("utf-8").strip()
        log.debug("the answer: %d line(s) of Turtle", len(turtle.splitlines()))
        return turtle

    answer = json.loads(
        _answer_of(driver, query, "application/sparql-results+json", lines_in_front)
    )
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

    # A SERVICE pattern in a query sends part of it to another server.
    if uses_service(query):
        log.debug("refused a query on the memory: it uses SERVICE")
        msg = "a query on the memory may not use SERVICE: the data stays on this endpoint"
        raise MemoryQueryError(msg)
    # The parser saw none. The server may read the query otherwise (see the
    # top of this file), so the text itself is looked at as well.
    piece = _form_of_service_in(query)
    if piece:
        log.debug(
            "refused a query on the memory: its text has the form of a SERVICE pattern, "
            "though the parser saw none"
        )
        msg = (
            "a query on the memory may not use SERVICE: it would send part of the query to "
            f'another server. This query holds "{piece}", which is how SERVICE is written. '
            "Take that out. If it is only part of a text or a comment, write those words "
            "differently."
        )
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


def _form_of_service_in(query: str) -> str:
    """Return the first piece of a query's text that has the form of a SERVICE pattern.

    The answer is "" if no piece has it.

    The text is looked at as it is written, without a parser: the word
    SERVICE, perhaps the word SILENT, then an address in angle brackets, a
    variable or a prefixed name, then ``{``. Whether a parser would take
    those words for a pattern, for part of a text or for a comment makes no
    difference here, and that is the point: see the top of this file.

    Nothing is asked of what stands directly before or after the word:
    Oxigraph takes ``SERVICEex:there{`` and ``SERVICESILENT<...>{`` for a
    SERVICE pattern too (tried on 1 January 2027).

    So a harmless query that has this form is refused as well: inside a
    text, ``"SERVICE <http://other.example/> {"``, or with a prefix named
    "service" before a brace, ``GRAPH service:there {``. The word alone is
    free: ``ex:Service``, "customer service" and ``?service`` have not the
    form.

    The piece is returned as whoever wrote the query is shown it: as it is
    written, but with one space for the white space and the comments that
    stand between its words, and a very long name cut short.

    Example::

        _form_of_service_in("SELECT * { service #note\n silent ?there\n{ ?s ?p ?o } }")
        # 'service silent ?there {'
    """

    # Every place where the word stands is tried, step by step. `shown`
    # grows with each part that is found.
    for word in _SERVICE_WORD.finditer(query):
        shown = word.group()
        position, gap = _past_space_and_comments(query, word.end())
        silent = _SILENT_WORD.match(query, position)
        if silent:
            shown += gap + silent.group()
            position, gap = _past_space_and_comments(query, silent.end())
        name = _NAME_OF_A_SERVER.match(query, position)
        if name is None:
            continue
        if len(name.group()) > _MOST_OF_A_NAME:
            shown += gap + name.group()[:_MOST_OF_A_NAME] + "..."
        else:
            shown += gap + name.group()
        position, gap = _past_space_and_comments(query, name.end())
        if query.startswith("{", position):
            return shown + gap + "{"
    return ""


def _past_space_and_comments(text: str, position: int) -> tuple[int, str]:
    """Go past the white space and the comments that stand in ``text`` at ``position``.

    Two things are returned: where the text goes on after them, and what
    stands for them when the piece is shown: one space, or nothing if
    there were none.
    """

    found = _SPACE_AND_COMMENTS.match(text, position)
    end = found.end() if found else position
    return end, " " if end > position else ""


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


def _answer_of(driver: EndpointDriver, query: str, accept: str, lines_in_front: int) -> bytes:
    """Send the query to the endpoint and return the answer as it came.

    ``lines_in_front`` says how many lines of prefix declarations we put in
    front of what the person wrote. An error message of the server that
    names a place in the query is put right by that many lines.

    Raises:
        EndpointError: if the endpoint is not running or cannot answer.
    """

    try:
        return driver.query(query, accept)
    except EndpointError as error:
        msg = _with_the_place_as_written(str(error), lines_in_front)
        raise EndpointError(msg) from error


def _with_the_place_as_written(message: str, lines_in_front: int) -> str:
    """Return an error message of the server, with the place counted in the query as written.

    The server counts the lines of what it was sent, the prefix declarations
    included. So it says "error at 7:26" for a mistake in line 1 of a query
    that got six of them. The line is counted back; the column is right as
    it is, because each declaration is a line of its own.

    A message that names no place is returned as it is.
    """

    def counted_back(place: re.Match[str]) -> str:
        line = int(place.group(1)) - lines_in_front
        if line < 1:
            return place.group(0)  # not a place in what the person wrote: leave it
        return f"error at {line}:{place.group(2)}"

    return _PLACE_IN_SERVER_ERROR.sub(counted_back, message)
