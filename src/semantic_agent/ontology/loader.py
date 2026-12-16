"""Read an ontology file and turn it into records.

An ontology file is, in the end, a list of *triples*. A triple is one small
statement with three parts: subject, predicate, object. For example::

    ex:Author   rdf:type          owl:Class     "Author is a class"
    ex:Author   rdfs:subClassOf   ex:Person     "every Author is a Person"
    ex:Author   rdfs:label        "Author"@en   "its English name is Author"

The steps, all inside ``load_ontology``:

1. Read the file and compute its fingerprint.
2. If the file is in an OWL-only format, convert it to RDF first
   (see ``formats.py``). Then let the rdflib library read it into a
   ``Graph``, which is simply the collection of all its triples.
3. Ask the graph simple questions, such as "which subjects have the type
   owl:Class?", and store the answers in the records of ``records.py``.

What is read, for OWL 1 and OWL 2 alike:

* classes: labels, definition, parents, superclass formulas, equivalent
  classes, disjoint classes, keys, deprecation
* properties: kind, labels, definition, parents, domain, range,
  characteristics (functional, transitive, ...), inverses, equivalent and
  disjoint properties, property chains, deprecation
* individuals: labels and the classes they belong to
* classes and properties: other names (alternative labels, synonyms), in a
  field of their own beside the labels
* the ontology's own IRI, version IRI and list of imports

Not done:

* imported ontologies are listed but not loaded;
* statements between individuals (who knows whom) stay in the endpoint only;
* a file with two ``owl:Ontology`` nodes: only one is read (the one with
  an IRI, or the first in alphabetical order), and the imports and the
  version IRI of the other are left out;
* a text in a regional form of English, such as ``@en-GB``, does not count
  as English: only ``@en`` and a text without a language are preferred;
* of the SKOS relations only ``skos:broader`` gives a parent: a vocabulary
  written with ``skos:narrower`` alone has no hierarchy here;
* a class that is used but never declared (``:Dog rdfs:subClassOf
  :Animal`` without ``:Dog a owl:Class``) is not a class here, and what
  is said to be one of its members is not an individual.

RDFS and SKOS vocabularies are read the same way; they simply use fewer of
these features.
"""

import logging
from pathlib import Path
from time import monotonic

from rdflib import OWL, RDF, RDFS, SKOS, Graph, Literal, URIRef
from rdflib.term import Node

from semantic_agent.debug import DETAIL, level_for
from semantic_agent.ontology.expressions import list_members, read_expression
from semantic_agent.ontology.graph import load_graph
from semantic_agent.ontology.records import (
    ClassRecord,
    Expression,
    IndividualRecord,
    Label,
    Ontology,
    PropertyRecord,
)

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The types that mark something as a class.
# owl:DeprecatedClass is the OWL 1 way of marking an outdated class.
# SKOS concepts are not classes in the strict sense, but vocabularies written
# in SKOS use them the way an ontology uses classes, so we treat them alike.
_CLASS_TYPES = [OWL.Class, RDFS.Class, OWL.DeprecatedClass, SKOS.Concept]

# The types that mark something as a property, and the kind we record for each.
# The order matters: the precise types come first, so that a vaguer type found
# later never replaces a precise kind.
_PROPERTY_TYPES = [
    (OWL.ObjectProperty, "object"),
    (OWL.DatatypeProperty, "data"),
    (OWL.AnnotationProperty, "annotation"),
    # These characteristics only exist for object properties.
    (OWL.InverseFunctionalProperty, "object"),
    (OWL.TransitiveProperty, "object"),
    (OWL.SymmetricProperty, "object"),
    (OWL.AsymmetricProperty, "object"),
    (OWL.ReflexiveProperty, "object"),
    (OWL.IrreflexiveProperty, "object"),
    # These do not tell us whether the property links things or values.
    (OWL.FunctionalProperty, "unknown"),
    (OWL.DeprecatedProperty, "unknown"),
    (RDF.Property, "unknown"),
]

# Property characteristics: the type in the file, and the word we record.
_CHARACTERISTICS = [
    (OWL.FunctionalProperty, "functional"),
    (OWL.InverseFunctionalProperty, "inverse functional"),
    (OWL.TransitiveProperty, "transitive"),
    (OWL.SymmetricProperty, "symmetric"),
    (OWL.AsymmetricProperty, "asymmetric"),
    (OWL.ReflexiveProperty, "reflexive"),
    (OWL.IrreflexiveProperty, "irreflexive"),
]

# "Who is disjoint with whom": an IRI mapped to the set of IRIs it is disjoint with.
DisjointTable = dict[str, set[str]]


def load_ontology(
    source: Path, overlay: Path | None = None, removed: Path | None = None
) -> Ontology:
    """Read the ontology file ``source`` and return its records.

    ``overlay`` (added statements) and ``removed`` (the removed list) are the
    optional files that hold accepted changes; see ``load_graph`` in
    ``graph.py``, which does the reading.

    Raises:
        OntologyError: if a file is missing, cannot be converted, or is not
            a valid ontology file.
    """

    graph, content_hash = load_graph(source, overlay, removed)
    return read_records(graph, content_hash)


def read_records(graph: Graph, content_hash: str) -> Ontology:
    """Turn a graph of triples into records.

    ``content_hash`` is the fingerprint of the files the graph was read from;
    it is stored in the returned ``Ontology``.
    """

    started = monotonic()  # for the debug log: how long making the records takes

    # Step 1: facts that are stated once for a whole group of classes or
    # properties. We collect them first, so that each record can look up its part.
    disjoint_classes = _collect_disjoint_classes(graph)
    disjoint_properties = _collect_disjoint_properties(graph)

    # Step 2: the classes.
    classes = {}
    for class_type in _CLASS_TYPES:
        # "Give me every subject that has this type."
        for subject in graph.subjects(RDF.type, class_type):
            # Only things with an IRI get a record of their own. Nameless
            # formulas are read as part of the class that mentions them.
            if isinstance(subject, URIRef):
                classes[str(subject)] = _read_class(graph, subject, disjoint_classes)

    # Step 3: the properties.
    properties = {}
    for property_type, kind in _PROPERTY_TYPES:
        for subject in graph.subjects(RDF.type, property_type):
            if isinstance(subject, URIRef) and str(subject) not in properties:
                properties[str(subject)] = _read_property(graph, subject, kind, disjoint_properties)

    # Step 4: the individuals.
    individuals = _read_individuals(graph, classes, properties)

    # Step 5: what the ontology says about itself.
    ontology_iri, version_iri, imports = _read_header(graph)

    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "made the records of %d statements: %d classes, %d properties, %d individuals (%.2f s)",
        len(graph),
        len(classes),
        len(properties),
        len(individuals),
        seconds,
    )

    # Sort by IRI so that the result is always in the same order.
    return Ontology(
        content_hash=content_hash,
        classes=dict(sorted(classes.items())),
        properties=dict(sorted(properties.items())),
        individuals=dict(sorted(individuals.items())),
        iri=ontology_iri,
        version_iri=version_iri,
        imports=imports,
    )


# ---------------------------------------------------------------------------
# Reading one class, one property, the individuals, the header
# ---------------------------------------------------------------------------


def _read_class(graph: Graph, subject: URIRef, disjoint: DisjointTable) -> ClassRecord:
    """Build the record for the class ``subject``."""

    # Superclasses. A named superclass is a "parent"; a nameless one is a
    # formula such as "reviews some Paper".
    parents = []
    superclass_expressions = []
    for superclass in graph.objects(subject, RDFS.subClassOf):
        if isinstance(superclass, URIRef):
            parents.append(str(superclass))
        else:
            superclass_expressions.append(read_expression(graph, superclass))

    # A SKOS concept names its parent with skos:broader instead.
    parents += _iris(graph, subject, SKOS.broader)

    # Equivalent classes: "this class is exactly the same as ...".
    equivalents = []
    for other in graph.objects(subject, OWL.equivalentClass):
        equivalents.append(read_expression(graph, other))
    # The statement works in both directions, so also look for
    # "<other class> equivalentClass <this class>".
    for other in graph.subjects(OWL.equivalentClass, subject):
        if isinstance(other, URIRef):
            equivalents.append(Expression(kind="named", iri=str(other)))
    # OWL 2 "disjoint union": the class is exactly the union of the listed
    # classes. (That they are also disjoint is recorded in `disjoint`.)
    for members in graph.objects(subject, OWL.disjointUnionOf):
        operands = [Expression(kind="named", iri=iri) for iri in _named_members(graph, members)]
        equivalents.append(Expression(kind="or", operands=tuple(operands)))

    # Keys (OWL 2): each key is a list of properties.
    keys = []
    for key_list in graph.objects(subject, OWL.hasKey):
        keys.append(tuple(_named_members(graph, key_list)))

    return ClassRecord(
        iri=str(subject),
        labels=_labels(graph, subject),
        definition=_definition(graph, subject),
        deprecated=_is_deprecated(graph, subject),
        parents=tuple(sorted(set(parents))),  # set() removes duplicates
        superclass_expressions=_sorted_expressions(superclass_expressions),
        equivalent_to=_sorted_expressions(equivalents),
        disjoint_with=tuple(sorted(disjoint.get(str(subject), set()))),
        keys=tuple(sorted(keys)),
        other_names=_other_names(graph, subject),
    )


def _read_property(
    graph: Graph, subject: URIRef, kind: str, disjoint: DisjointTable
) -> PropertyRecord:
    """Build the record for the property ``subject``."""

    # Domain and range. Named ones are kept as IRIs, formulas as expressions.
    domains, domain_expressions = _named_and_unnamed(graph, subject, RDFS.domain)
    ranges, range_expressions = _named_and_unnamed(graph, subject, RDFS.range)

    # Characteristics are written as extra types, e.g.
    # "ex:partOf rdf:type owl:TransitiveProperty".
    characteristics = []
    for characteristic_type, word in _CHARACTERISTICS:
        if (subject, RDF.type, characteristic_type) in graph:
            characteristics.append(word)

    # Inverse and equivalent properties work in both directions, so we look
    # for the statement with this property on either side.
    inverse_of = _iris(graph, subject, OWL.inverseOf) + _subjects(graph, OWL.inverseOf, subject)
    equivalent_to = _iris(graph, subject, OWL.equivalentProperty) + _subjects(
        graph, OWL.equivalentProperty, subject
    )

    # Property chains (OWL 2): each chain is a list of properties.
    chains = []
    for chain_list in graph.objects(subject, OWL.propertyChainAxiom):
        chain = _named_members(graph, chain_list)
        if chain:
            chains.append(tuple(chain))

    return PropertyRecord(
        iri=str(subject),
        kind=kind,
        labels=_labels(graph, subject),
        definition=_definition(graph, subject),
        deprecated=_is_deprecated(graph, subject),
        parents=tuple(sorted(_iris(graph, subject, RDFS.subPropertyOf))),
        domains=tuple(sorted(domains)),
        ranges=tuple(sorted(ranges)),
        domain_expressions=_sorted_expressions(domain_expressions),
        range_expressions=_sorted_expressions(range_expressions),
        characteristics=tuple(characteristics),
        inverse_of=tuple(sorted(set(inverse_of))),
        equivalent_to=tuple(sorted(set(equivalent_to))),
        disjoint_with=tuple(sorted(disjoint.get(str(subject), set()))),
        chains=tuple(sorted(chains)),
        other_names=_other_names(graph, subject),
    )


def _read_individuals(
    graph: Graph, classes: dict[str, ClassRecord], properties: dict[str, PropertyRecord]
) -> dict[str, IndividualRecord]:
    """Find the individuals: named things that belong to a class."""

    # Collect the candidates. OWL 2 marks individuals with owl:NamedIndividual.
    # OWL 1 has no such mark, so we also take everything whose type is one of
    # the ontology's own classes.
    found = set()
    for subject in graph.subjects(RDF.type, OWL.NamedIndividual):
        found.add(subject)
    for class_iri in classes:
        for subject in graph.subjects(RDF.type, URIRef(class_iri)):
            found.add(subject)

    individuals = {}
    for subject in found:
        if not isinstance(subject, URIRef):
            continue  # a nameless individual: nothing to identify it by
        iri = str(subject)
        if iri in classes or iri in properties:
            continue  # it is a class or property, not an individual

        # Its types, leaving out the owl:NamedIndividual mark itself.
        types = []
        for type_iri in _iris(graph, subject, RDF.type):
            if type_iri != str(OWL.NamedIndividual):
                types.append(type_iri)

        individuals[iri] = IndividualRecord(
            iri=iri, labels=_labels(graph, subject), types=tuple(sorted(types))
        )
    return individuals


def _the_one_concept_scheme(graph: Graph) -> str | None:
    """Return the IRI of the file's concept scheme, if it declares exactly one.

    A file that declares several is several vocabularies in one: none of
    their IRIs is the IRI of the whole, so None is returned.
    """

    schemes = {
        str(node)
        for node in graph.subjects(RDF.type, SKOS.ConceptScheme)
        if isinstance(node, URIRef)
    }
    if len(schemes) != 1:
        return None
    (scheme,) = schemes
    log.log(
        DETAIL,
        "no owl:Ontology with an IRI: the ontology is named by its concept scheme %s",
        scheme,
    )
    return scheme


def _read_header(graph: Graph) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Return the ontology's own IRI, its version IRI and its imports.

    An ontology file describes itself with a node of type owl:Ontology. A
    vocabulary written in SKOS describes itself with a concept scheme
    instead: where a file names no ontology, the IRI of its one concept
    scheme is its own IRI.
    """

    nodes = list(graph.subjects(RDF.type, OWL.Ontology))
    if not nodes:
        return _the_one_concept_scheme(graph), None, ()

    # Normally there is exactly one such node. If a file has several, take the
    # same one every time: nodes with an IRI first, then in alphabetical order.
    nodes.sort(key=lambda node: (not isinstance(node, URIRef), str(node)))
    node = nodes[0]

    # An ontology may have no IRI of its own; it can still have imports.
    # Then its concept scheme names it, if it has one.
    ontology_iri = str(node) if isinstance(node, URIRef) else _the_one_concept_scheme(graph)
    version = graph.value(node, OWL.versionIRI)
    version_iri = str(version) if isinstance(version, URIRef) else None
    imports = tuple(sorted(_iris(graph, node, OWL.imports)))
    return ontology_iri, version_iri, imports


# ---------------------------------------------------------------------------
# Disjointness
# ---------------------------------------------------------------------------
#
# "A and B are disjoint" means nothing can be both an A and a B. OWL has three
# ways to say it:
#
#   1. one statement per pair:     ex:A owl:disjointWith ex:B
#   2. one group (OWL 2):          [ rdf:type owl:AllDisjointClasses ;
#                                    owl:members ( ex:A ex:B ex:C ) ]
#   3. a disjoint union (OWL 2):   ex:Parent owl:disjointUnionOf ( ex:A ex:B )
#
# Whichever way is used, we end up with the same table.


def _collect_disjoint_classes(graph: Graph) -> DisjointTable:
    """Return, for every class, the set of classes it is disjoint with."""

    table: DisjointTable = {}
    _add_disjoint_pairs(graph, table, OWL.disjointWith)
    _add_disjoint_groups(graph, table, OWL.AllDisjointClasses)
    for _parent, members in graph.subject_objects(OWL.disjointUnionOf):
        _mark_all_disjoint(table, _named_members(graph, members))
    return table


def _collect_disjoint_properties(graph: Graph) -> DisjointTable:
    """Return, for every property, the set of properties it is disjoint with."""

    table: DisjointTable = {}
    _add_disjoint_pairs(graph, table, OWL.propertyDisjointWith)
    _add_disjoint_groups(graph, table, OWL.AllDisjointProperties)
    return table


def _add_disjoint_pairs(graph: Graph, table: DisjointTable, predicate: URIRef) -> None:
    """Add every "A <predicate> B" statement to the table."""

    for first, second in graph.subject_objects(predicate):
        if isinstance(first, URIRef) and isinstance(second, URIRef):
            _mark_all_disjoint(table, [str(first), str(second)])


def _add_disjoint_groups(graph: Graph, table: DisjointTable, group_type: URIRef) -> None:
    """Add every group of the given type (e.g. owl:AllDisjointClasses) to the table."""

    for group in graph.subjects(RDF.type, group_type):
        members = graph.value(group, OWL.members)
        if members is not None:
            _mark_all_disjoint(table, _named_members(graph, members))


def _mark_all_disjoint(table: DisjointTable, iris: list[str]) -> None:
    """Record that every IRI in the list is disjoint with every other one."""

    for iri in iris:
        for other in iris:
            if other != iri:
                # setdefault: get the set for `iri`, creating an empty one first if needed.
                table.setdefault(iri, set()).add(other)


# ---------------------------------------------------------------------------
# Small helpers for asking the graph questions
# ---------------------------------------------------------------------------


def _iris(graph: Graph, subject: Node, predicate: URIRef) -> list[str]:
    """Return the IRIs that ``subject`` points to through ``predicate``.

    Example: with predicate rdfs:subClassOf this returns the named superclasses.
    Values that are not IRIs (nameless formulas, plain text) are left out.
    """

    result = []
    for value in graph.objects(subject, predicate):
        if isinstance(value, URIRef):
            result.append(str(value))
    return result


def _subjects(graph: Graph, predicate: URIRef, target: Node) -> list[str]:
    """Return the IRIs of everything that points to ``target`` through ``predicate``.

    This is ``_iris`` read in the other direction.
    """

    result = []
    for subject in graph.subjects(predicate, target):
        if isinstance(subject, URIRef):
            result.append(str(subject))
    return result


def _named_members(graph: Graph, list_node: Node) -> list[str]:
    """Return the IRIs in an RDF list, leaving out members that have no IRI.

    See ``list_members`` in ``expressions.py`` for how RDF lists are read.
    """

    result = []
    for member in list_members(graph, list_node):
        if isinstance(member, URIRef):
            result.append(str(member))
    return result


def _named_and_unnamed(
    graph: Graph, subject: URIRef, predicate: URIRef
) -> tuple[list[str], list[Expression]]:
    """Split the values of ``predicate`` into named ones (IRIs) and formulas."""

    named = []
    unnamed = []
    for value in graph.objects(subject, predicate):
        if isinstance(value, URIRef):
            named.append(str(value))
        else:
            unnamed.append(read_expression(graph, value))
    return named, unnamed


def _sorted_expressions(expressions: list[Expression]) -> tuple[Expression, ...]:
    """Remove duplicates and sort by readable text, so the order is always the same.

    Two different formulas can read the same: ``Person`` of two vocabularies,
    or ``p value x`` for two different ``x``. Between those the whole record
    decides, written out with every field in full (``repr``). Without it they
    would stay in the order of the set, which changes from run to run.
    """

    unique = set(expressions)
    return tuple(sorted(unique, key=lambda expression: (expression.text(), repr(expression))))


def _labels(graph: Graph, subject: URIRef) -> tuple[Label, ...]:
    """Return all names of ``subject``, in every language."""

    found = set()
    # Ontologies use rdfs:label; SKOS vocabularies use skos:prefLabel.
    for predicate in (RDFS.label, SKOS.prefLabel):
        for value in graph.objects(subject, predicate):
            # A Literal is a piece of text (or a number), possibly with a language.
            if isinstance(value, Literal):
                language = value.language or ""  # None becomes ""
                found.add(Label(text=str(value), language=language))

    # Sort by language, then text, so that the order is always the same.
    return tuple(sorted(found, key=lambda label: (label.language, label.text)))


# Where an ontology writes the other names of a thing. SKOS has alternative
# labels, and hidden ones, which are for searching: common misspellings, say.
# The biomedical ontologies write synonyms. (Their broad and narrow synonyms
# are left out: those are names of something wider or narrower.)
_OBO = "http://www.geneontology.org/formats/oboInOwl#"
_OTHER_NAMES = (
    SKOS.altLabel,
    SKOS.hiddenLabel,
    URIRef(_OBO + "hasExactSynonym"),
    URIRef(_OBO + "hasRelatedSynonym"),
)


def _other_names(graph: Graph, subject: URIRef) -> tuple[Label, ...]:
    """Return the other names of ``subject``: alternative and hidden labels, and synonyms.

    A synonym is written in one of two ways: as a text, or as a thing of
    its own that has the text as its label. A name that is also a label of
    ``subject``, in the same language, is left out.
    """

    found = set()
    for predicate in _OTHER_NAMES:
        for value in graph.objects(subject, predicate):
            texts = [value] if isinstance(value, Literal) else graph.objects(value, RDFS.label)
            for text in texts:
                if isinstance(text, Literal):
                    found.add(Label(text=str(text), language=text.language or ""))
    found -= set(_labels(graph, subject))
    return tuple(sorted(found, key=lambda label: (label.language, label.text)))


def _definition(graph: Graph, subject: URIRef) -> str | None:
    """Return the explanatory text of ``subject``, or None if there is none.

    We look at skos:definition first and rdfs:comment second. If there are
    several texts we prefer an English one or one without a language.
    """

    for predicate in (SKOS.definition, RDFS.comment):
        texts = []
        for value in graph.objects(subject, predicate):
            if isinstance(value, Literal):
                texts.append(value)
        if not texts:
            continue  # nothing under this predicate; try the next one

        # Put English and language-less texts first, then order alphabetically,
        # so that the choice is always the same.
        texts.sort(key=lambda text: (text.language not in ("en", None), str(text)))
        return str(texts[0])

    return None


def _is_deprecated(graph: Graph, subject: URIRef) -> bool:
    """Return True if the ontology marks ``subject`` as no longer in use.

    OWL 2 writes ``owl:deprecated true``. OWL 1 gives the thing the type
    owl:DeprecatedClass or owl:DeprecatedProperty instead.
    """

    for value in graph.objects(subject, OWL.deprecated):
        # A true value may be written as "true" or as "1".
        if str(value).lower() in ("true", "1"):
            return True

    for old_type in (OWL.DeprecatedClass, OWL.DeprecatedProperty):
        if (subject, RDF.type, old_type) in graph:
            return True

    return False
