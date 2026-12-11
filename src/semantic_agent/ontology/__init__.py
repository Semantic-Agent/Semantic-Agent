"""Reading ontologies into plain records.

The files in this folder:

* ``records.py``      the records: ClassRecord, PropertyRecord, Expression, ...
* ``formats.py``      works out a file's format; converts OWL-only formats to RDF
* ``expressions.py``  reads formulas such as "reviews some Paper"
* ``formulas.py``     helpers for formulas (statements on nameless nodes)
* ``removals.py``     the list of removed statements, and applying it
* ``graph.py``        combines an ontology's files into one graph; writes graphs
* ``changes.py``      carries a change out on the overlay and the removed list
* ``loader.py``       turns that graph into the records
* ``classes.py``      builds Python classes from the records (the "class core")
* ``snapshot.py``     holds the records and the classes of one ontology together
* ``export.py``       writes an ontology, with its accepted changes, as one file
* ``hierarchy.py``    which class is a kind of which: parents, ancestors, children, descendants
* ``tree.py``         writes the class hierarchy as an indented tree

Other parts of the program import from here, for example::

    from semantic_agent.ontology import load_ontology

    ontology = load_ontology(Path("ontologies/people.owl"))
    for record in ontology.classes.values():
        print(record.label())
"""

from semantic_agent.ontology.changes import carry_out, read_turtle, try_change, write_change
from semantic_agent.ontology.classes import ClassCore, OntologyThing, build_class_core
from semantic_agent.ontology.export import export_ontology
from semantic_agent.ontology.formats import OntologyError, rdf_version_of
from semantic_agent.ontology.graph import fingerprint_of, load_graph, save_graph
from semantic_agent.ontology.loader import load_ontology, read_records
from semantic_agent.ontology.records import (
    ClassRecord,
    Expression,
    IndividualRecord,
    Label,
    Ontology,
    PropertyRecord,
    same_records,
)
from semantic_agent.ontology.removals import (
    Removal,
    apply_removals,
    problem_with_removal,
    read_removals,
    removals_for,
    statements_of,
    write_removals,
)
from semantic_agent.ontology.snapshot import Snapshot, load_snapshot

# The names other parts of the program are meant to import from this package.
__all__ = [
    "ClassCore",
    "ClassRecord",
    "Expression",
    "IndividualRecord",
    "Label",
    "Ontology",
    "OntologyError",
    "OntologyThing",
    "PropertyRecord",
    "Removal",
    "Snapshot",
    "apply_removals",
    "build_class_core",
    "carry_out",
    "export_ontology",
    "fingerprint_of",
    "load_graph",
    "load_ontology",
    "load_snapshot",
    "problem_with_removal",
    "rdf_version_of",
    "read_records",
    "read_removals",
    "read_turtle",
    "removals_for",
    "same_records",
    "save_graph",
    "statements_of",
    "try_change",
    "write_change",
    "write_removals",
]
