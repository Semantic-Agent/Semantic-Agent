"""Reading ontologies into plain records.

The files in this folder:

* ``records.py``      the records: ClassRecord, PropertyRecord, Expression, ...
* ``formats.py``      works out a file's format; converts OWL-only formats to RDF
* ``expressions.py``  reads formulas such as "reviews some Paper"
* ``loader.py``       reads an ontology file and produces the records
* ``classes.py``      builds Python classes from the records (the "class core")

Other parts of the program import from here, for example::

    from semantic_agent.ontology import load_ontology

    ontology = load_ontology(Path("ontologies/people.owl"))
    for record in ontology.classes.values():
        print(record.label())
"""

from semantic_agent.ontology.classes import ClassCore, OntologyThing, build_class_core
from semantic_agent.ontology.formats import OntologyError, rdf_version_of
from semantic_agent.ontology.loader import load_ontology
from semantic_agent.ontology.records import (
    ClassRecord,
    Expression,
    IndividualRecord,
    Label,
    Ontology,
    PropertyRecord,
)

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
    "build_class_core",
    "load_ontology",
    "rdf_version_of",
]
