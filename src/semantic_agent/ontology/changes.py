"""Change an ontology: take statements out of it and put statements into it.

The original ontology file is never modified. A change is carried out on
two files that the workspace keeps for the ontology::

    pizza.owl                                      the original; never modified
    .semantic-space/ontologies/pizza/removed.json  what has been taken out   (``removals.py``)
    .semantic-space/ontologies/pizza/accepted.ttl  what has been put in      (the overlay)

A change has two halves, and either may be empty:

* ``removals``: entries for the removed list, saying what goes;
* ``additions``: the statements that come in.

This module has four functions:

* ``read_turtle``  reads Turtle text, written by a person or a language
  model, into statements.
* ``try_change``   carries a change out on a copy in memory and checks that
  the result is still a usable ontology. Nothing on disk is touched.
* ``write_change`` carries a change out for real, then loads the ontology
  again to make sure the files say what was intended. If they do not, the
  files are put back as they were.
* ``carry_out``    is the middle of ``write_change``: it works out what the
  removed list and the overlay hold after a change. ``check.py`` uses it to
  carry every accepted change out again, in memory.

Deciding *whether* a change should be made is not done here; that is the job
of proposals (``proposals/``).
"""

import logging
from pathlib import Path

from rdflib import Graph

from semantic_agent.debug import DETAIL
from semantic_agent.ontology.classes import build_class_core
from semantic_agent.ontology.formats import OntologyError, file_behind, write_safely
from semantic_agent.ontology.formulas import NOT_KEPT_AS_TURTLE, kept_as_turtle
from semantic_agent.ontology.graph import load_graph, relative_iris
from semantic_agent.ontology.loader import read_records
from semantic_agent.ontology.records import same_records
from semantic_agent.ontology.removals import (
    Removal,
    apply_removals,
    read_removals,
    write_removals,
)

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# A made-up address. Turtle text may contain a relative IRI such as <#Book>,
# which only means something next to the address of the file it is in. Text
# handed to us has no such address, so we give it this one, and can then
# recognise (and refuse) every relative IRI by its beginning.
_RELATIVE_BASE = "http://relative.invalid/"


def read_turtle(text: str, ontology: Graph) -> Graph:
    """Read Turtle text into statements.

    The prefixes of ``ontology`` may be used in the text without being
    declared, so ``:Margherita a owl:Class .`` on its own is enough.

    Raises:
        OntologyError: if the text is not valid Turtle, or uses a relative IRI.
    """

    # Declare the ontology's prefixes in front of the text. They all go on
    # the text's own first line (no line break is added), so a line number
    # in an error message is still the right line of the text. A prefix that
    # the text declares itself simply replaces ours.
    declarations = ""
    for prefix, namespace in ontology.namespaces():
        declarations += f"@prefix {prefix}: <{namespace}> . "

    statements = Graph()
    try:
        # `publicID` is the address that relative IRIs are resolved against.
        statements.parse(data=declarations + text, format="turtle", publicID=_RELATIVE_BASE)
    except Exception as error:
        # rdflib raises several different error types for bad Turtle.
        msg = f"the Turtle text cannot be read: {error}"
        raise OntologyError(msg) from error

    # A relative IRI anywhere in the text is refused: as a thing, and as the
    # type of a value ("12"^^<#count>). The same look as an ontology file gets.
    relative = relative_iris(statements, _RELATIVE_BASE)
    if relative:
        # `min` picks the same one every time, so the message does not vary.
        msg = (
            f"the Turtle text uses the relative IRI <{min(relative)}>; "
            "write a full IRI or a prefixed name instead"
        )
        raise OntologyError(msg)

    # Give the result the same prefixes, so that it is written out with the
    # same short names.
    for prefix, namespace in ontology.namespaces():
        statements.bind(prefix, namespace)
    return statements


def try_change(ontology: Graph, removals: list[Removal], additions: Graph) -> Graph:
    """Carry a change out on a copy of ``ontology`` and check the result.

    ``ontology`` itself is left as it is.

    Returns:
        The copy, with the change made.

    Raises:
        OntologyError: if a removal names something the ontology does not
            contain, or if the changed ontology can no longer be turned into
            records and Python classes.
    """

    # Copy the statements and the prefixes into a new graph.
    changed = Graph()
    for prefix, namespace in ontology.namespaces():
        changed.bind(prefix, namespace)
    for triple in ontology:
        changed.add(triple)

    unmatched = apply_removals(changed, removals)
    if unmatched:
        msg = (
            f"{len(unmatched)} of the {len(removals)} things to remove are not "
            "in the ontology (any more)"
        )
        raise OntologyError(msg)

    for triple in additions:
        changed.add(triple)

    # The changed ontology must still give records and Python classes.
    try:
        build_class_core(read_records(changed, "trial"))
    except Exception as error:
        msg = f"with this change the ontology can no longer be read: {error}"
        raise OntologyError(msg) from error

    log.log(
        DETAIL,
        "tried a change on a copy of the ontology: %d thing(s) taken out, %d statement(s) "
        "put in; the copy still gives records and Python classes",
        len(removals),
        len(additions),
    )
    return changed


def write_change(
    source: Path,
    overlay: Path,
    removed: Path,
    removals: list[Removal],
    additions: Graph,
) -> str:
    """Carry a change out on the files of an ontology.

    ``source`` is the original file, ``overlay`` and ``removed`` the two
    files that hold its changes. Only those two are written.

    Returns:
        The new fingerprint of the ontology.

    Raises:
        OntologyError: if the change cannot be made, if the overlay would
            not keep its statements as they are, or if the ontology does not
            read back as intended. In all cases the files are left, or put
            back, as they were.
    """

    # Step 1: work out, in memory, what the ontology should be afterwards.
    current, _fingerprint = load_graph(source, overlay, removed)
    expected = try_change(current, removals, additions)

    # Step 2: read the parts on their own.
    # `original` is the original file minus what is already removed.
    original, _fingerprint = load_graph(source, removed=removed)
    added = _read_overlay(overlay, current)
    removed_list = read_removals(removed)

    # Step 3: work out what the removed list and the overlay hold afterwards.
    carry_out(original, added, removed_list, removals, additions)

    # Step 4: write the two files, then load the ontology again and compare
    # it with what we expected. Remember the old contents first, so that we
    # can put them back if anything goes wrong.
    old_contents = {overlay: contents_of(overlay), removed: contents_of(removed)}
    try:
        # A file is only created when there is something to put into it.
        if len(added) > 0 or overlay.exists():
            # The overlay is Turtle. Before it is written, its text is read
            # back: it must say exactly what the overlay is meant to hold.
            # (Additions that can each be kept may not be when they are in
            # one file: a list, and the cell with a name that it goes on with.)
            overlay_text = added.serialize(format="turtle")
            if not kept_as_turtle(added, overlay_text):
                msg = (
                    f"the change to {source.name} was not made: the statements it adds "
                    "cannot be stored as they are; written as Turtle and read again, "
                    f"they say something else. {NOT_KEPT_AS_TURTLE}"
                )
                raise OntologyError(msg)
            write_safely(overlay, overlay_text.encode("utf-8"))
            log.debug("wrote the overlay %s: %d statements", overlay, len(added))
        if removed_list or removed.exists():
            write_removals(removed, removed_list)

        written, fingerprint = load_graph(source, overlay, removed)
        same = len(written) == len(expected) and same_records(
            read_records(written, ""), read_records(expected, "")
        )
        if not same:
            msg = f"the change to {source.name} did not read back as intended, so it was undone"
            raise OntologyError(msg)
    except Exception:
        for path, contents in old_contents.items():
            put_back(path, contents)
        log.debug("the change failed: %s and %s are put back as they were", overlay, removed)
        raise  # pass the same error on to the caller

    log.log(
        DETAIL,
        "the change to %s reads back as intended; its fingerprint is now %s",
        source,
        fingerprint[:12],
    )
    return fingerprint


def carry_out(
    original: Graph,
    added: Graph,
    removed_list: list[Removal],
    removals: list[Removal],
    additions: Graph,
) -> list[Removal]:
    """Carry a change out on the parts of an ontology, in memory.

    The three parts are changed in place:

    * ``original``      the statements of the original file that are still
      in the ontology (the file minus what was removed so far);
    * ``added``         the statements of the overlay;
    * ``removed_list``  the entries of the removed list.

    Returns:
        The removals that matched nothing, in the original or in the overlay.
    """

    # Take things out. A statement can be in the original file, in the
    # overlay, or in both.
    #   * In the overlay: delete it there. That file is ours to edit.
    #   * In the original: add an entry to the removed list.
    matched_nothing = []
    for removal in removals:
        in_overlay = not apply_removals(added, [removal])
        in_original = not apply_removals(original, [removal])
        if in_original:
            removed_list.append(removal)
        if not in_overlay and not in_original:
            matched_nothing.append(removal)

    # Put things in. They always go to the overlay.
    for triple in additions:
        added.add(triple)

    return matched_nothing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_overlay(overlay: Path, ontology: Graph) -> Graph:
    """Read the overlay file into a graph. A missing file gives an empty graph.

    The graph gets the prefixes of ``ontology``, so that the overlay is
    written with the same short names as the rest.
    """

    added = Graph()
    for prefix, namespace in ontology.namespaces():
        added.bind(prefix, namespace)

    if overlay.exists():
        try:
            added.parse(overlay, format="turtle")
        except Exception as error:
            msg = f"cannot parse {overlay}: {error}"
            raise OntologyError(msg) from error
    return added


def contents_of(path: Path) -> bytes | None:
    """Return the contents of a file, or ``None`` if it does not exist."""

    if not path.exists():
        return None
    return path.read_bytes()


def put_back(path: Path, contents: bytes | None) -> None:
    """Make a file what it was: ``contents``, or not there at all for ``None``.

    If ``path`` is a link, it is the file the link leads to that is put
    back or taken away, as ``write_safely`` wrote it: the link itself was
    there before, and stays.
    """

    if contents is None:
        file_behind(path).unlink(missing_ok=True)
    else:
        write_safely(path, contents)
