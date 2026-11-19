"""A snapshot: one ontology, loaded, with both of its forms side by side.

The program keeps every ontology in two forms:

* the **records** (``records.py``): plain data that describes the ontology.
  Used to search, compare and match.
* the **classes** (``classes.py``): Python classes built from the records.
  Used to create and check data.

A ``Snapshot`` holds the two together with the fingerprint of the files they
were built from. Because both are built in one go, from the same files, they
can never disagree with each other.

A snapshot is never changed. When the ontology changes on disk, we load it
again and get a new snapshot with a new fingerprint. So if two snapshots
have the same fingerprint, they describe exactly the same ontology.

The files of an ontology
------------------------
An ontology in a workspace can consist of up to three files:

* the original file, which Semantic Agent never modifies;
* an optional *overlay*: a Turtle file kept in the workspace, holding the
  statements that were added by accepted changes (for example a new class);
* an optional *removed list*: a JSON file kept in the workspace, naming the
  statements of the original that accepted changes took out (see
  ``removals.py``).

Loading combines them: the original, minus what was removed, plus what was
added. The fingerprint covers all three files, so accepting a change gives
a new fingerprint.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from semantic_agent.debug import level_for
from semantic_agent.ontology.classes import ClassCore, build_class_core
from semantic_agent.ontology.loader import load_ontology
from semantic_agent.ontology.records import Ontology

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Snapshot:
    """One loaded ontology: its records, its classes, and their shared fingerprint."""

    content_hash: str  # fingerprint of the original file and its accepted changes
    ontology: Ontology  # the records
    classes: ClassCore  # the Python classes


def load_snapshot(
    source: Path, overlay: Path | None = None, removed: Path | None = None
) -> Snapshot:
    """Load an ontology file, with its accepted changes, into a snapshot.

    ``overlay`` (added statements) and ``removed`` (the removed list) may be
    given even when the files do not exist yet; a missing file simply means
    "nothing added" or "nothing removed".

    Raises:
        OntologyError: if a file cannot be read or is not a valid ontology.
    """

    ontology = load_ontology(source, overlay, removed)
    started = monotonic()  # for the debug log: how long building the classes takes
    classes = build_class_core(ontology)
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "built the Python classes for the %d classes of %s (%.2f s)",
        len(ontology.classes),
        source,
        seconds,
    )

    return Snapshot(
        content_hash=ontology.content_hash,
        ontology=ontology,
        classes=classes,
    )
