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

The overlay file
----------------
An ontology in a workspace can consist of two files:

* the original file, which Semantic Agent never modifies, and
* an optional *overlay*: a Turtle file next to it, holding the changes that
  a person has accepted (for example a new class proposed by an agent).

Loading reads both, as if they were one file. The fingerprint covers both,
so accepting a change gives a new fingerprint.
"""

from dataclasses import dataclass
from pathlib import Path

from semantic_agent.ontology.classes import ClassCore, build_class_core
from semantic_agent.ontology.loader import load_ontology
from semantic_agent.ontology.records import Ontology


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Snapshot:
    """One loaded ontology: its records, its classes, and their shared fingerprint."""

    content_hash: str  # fingerprint of the original file plus the overlay
    ontology: Ontology  # the records
    classes: ClassCore  # the Python classes


def load_snapshot(source: Path, overlay: Path | None = None) -> Snapshot:
    """Load an ontology file (and its overlay, if any) into a snapshot.

    ``overlay`` may be given even when no overlay file exists yet; a missing
    overlay simply means "no accepted changes".

    Raises:
        OntologyError: if a file cannot be read or is not a valid ontology.
    """

    ontology = load_ontology(source, overlay)
    classes = build_class_core(ontology)

    return Snapshot(
        content_hash=ontology.content_hash,
        ontology=ontology,
        classes=classes,
    )
