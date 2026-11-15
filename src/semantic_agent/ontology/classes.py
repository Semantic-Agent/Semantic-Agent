"""Build Python classes from the ontology records (the "class core").

The records in ``records.py`` *describe* an ontology. This module goes one
step further and creates a real Python class for every ontology class, while
the program is running. For an ontology that says::

    Person:  has an email (one text value), knows other Persons
    Author:  is a kind of Person, writes Papers

we create, in memory, the equivalent of this hand-written code::

    class Person(OntologyThing):
        email: str | None = None
        knows: list[Iri] = []

    class Author(Person):
        writes: list[Iri] = []

Why this is useful
------------------
The classes are made with the pydantic library, which gives us for free:

* checking: ``Author(email=5)`` is refused, because an email must be text;
* a JSON Schema for each class, which tells a language model exactly what
  shape of answer we expect from it;
* a way to turn a filled-in object back into RDF triples (``to_triples``).

What these classes are NOT
--------------------------
They are a simplified picture of the ontology, good enough for creating and
checking data. They are not the source of truth: OWL can say things a Python
class cannot. So they are always re-created from the records and never edited.

The rules used to build a class
-------------------------------
* Parents: the ontology's superclasses become the Python base classes. A
  class defined as "X and ..." also counts as a kind of X.
* Fields: a property becomes a field of a class when the class is in the
  property's domain, or when the class has a restriction on that property
  (for example "writes some Paper"). Subclasses inherit fields as usual.
* Field names: every property gets one Python name, the same in every class.
* Field values: for an object property the values are the IRIs of other
  individuals. For a data property the Python type follows the range, e.g.
  ``xsd:integer`` becomes ``int``.
* One value or many: a field holds a list, unless the property is
  "functional" or the class (or one of its ancestors) limits it to one value.
* Nothing is required. In OWL a missing value means "not known", not "wrong".
"""

import datetime
import decimal
import keyword
import re
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, cast

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model
from rdflib import OWL, RDF, XSD, Literal, URIRef

from semantic_agent.ontology.records import (
    ClassRecord,
    Expression,
    Ontology,
    PropertyRecord,
    short_name,
)

# One RDF triple, as produced by `to_triples`: (subject, predicate, object).
Triple = tuple[URIRef, URIRef, URIRef | Literal]

# The type of a value that must be an IRI, such as "http://example.org/alice".
#
# `Annotated[str, ...]` means "text, with an extra rule". The rule is a
# pattern: a scheme name and a colon ("http:", "urn:"), followed by any
# characters except white space and the few that may never appear in an IRI.
# This refuses a plain name such as "Alice" where an IRI is expected, and
# makes sure the value is safe to write into RDF.
Iri = Annotated[str, StringConstraints(pattern=r'^[A-Za-z][A-Za-z0-9+.-]*:[^\s<>"{}|\\^`]*$')]

# The Python type used for each XML Schema datatype. Datatypes that are not
# listed here (and properties without a range) are treated as text.
_PYTHON_TYPE_FOR_DATATYPE: dict[str, type] = {
    str(XSD.string): str,
    str(XSD.boolean): bool,
    str(XSD.integer): int,
    str(XSD.int): int,
    str(XSD.long): int,
    str(XSD.short): int,
    str(XSD.nonNegativeInteger): int,
    str(XSD.positiveInteger): int,
    str(XSD.nonPositiveInteger): int,
    str(XSD.negativeInteger): int,
    str(XSD.unsignedInt): int,
    str(XSD.unsignedLong): int,
    str(XSD.decimal): decimal.Decimal,  # exact, unlike float
    str(XSD.float): float,
    str(XSD.double): float,
    str(XSD.date): datetime.date,
    str(XSD.dateTime): datetime.datetime,
}


class OntologyThing(BaseModel):
    """The base class of every generated class.

    It holds what all generated classes share: the ``iri`` field, the
    ``class_iri`` of the ontology class, and ``to_triples``.
    """

    # extra="forbid": a field name we do not know is an error, so a typing
    #   mistake (or a language model inventing a property) is caught.
    # protected_namespaces=(): pydantic normally warns about field names that
    #   start with "model_". Ontology properties may be called anything, so we
    #   switch that warning off.
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    # `ClassVar` means the value belongs to the class itself, not to each
    # object, and is not a field. Every generated class sets it to the IRI of
    # the ontology class it was made from.
    class_iri: ClassVar[str] = ""

    # The IRI of the individual this object describes. It may be left empty
    # while the object is being filled in. The title and description are what
    # a reader of the JSON Schema sees.
    iri: Iri | None = Field(
        default=None,
        title="IRI",
        description="The IRI that identifies the individual this object describes.",
    )

    def to_triples(self) -> list[Triple]:
        """Return this object as RDF triples.

        Raises:
            ValueError: if ``iri`` is not set, because every triple needs a subject.
        """

        if self.iri is None:
            msg = f"a {type(self).__name__} needs an iri before it can be turned into triples"
            raise ValueError(msg)
        subject = URIRef(self.iri)

        # First triple: "this individual is a member of the class".
        triples: list[Triple] = [(subject, RDF.type, URIRef(self.class_iri))]

        # Then one triple for every value of every field.
        for field_name, field in type(self).model_fields.items():
            # When a field was built from a property, we stored a note with it
            # (see `_make_field`): the property's IRI, whether its values are
            # things or data, and the datatype. Our own `iri` field has no
            # such note and is skipped here.
            note = field.json_schema_extra
            if not isinstance(note, dict) or "iri" not in note:
                continue
            predicate = URIRef(str(note["iri"]))

            value = getattr(self, field_name)
            if value is None:
                continue  # not known: write nothing

            # Treat a single value like a list of one, so one loop handles both.
            values = value if isinstance(value, list) else [value]
            for item in values:
                if note["kind"] == "object":
                    # The value is the IRI of another individual.
                    triples.append((subject, predicate, URIRef(item)))
                elif note.get("datatype"):
                    # The value is data, and the ontology says which datatype
                    # it has (for example xsd:float), so we write exactly that.
                    datatype = URIRef(str(note["datatype"]))
                    triples.append((subject, predicate, Literal(item, datatype=datatype)))
                else:
                    # The value is data with no stated datatype. rdflib picks
                    # the natural one for the Python value (text stays text).
                    triples.append((subject, predicate, Literal(item)))
        return triples


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class ClassCore:
    """All generated classes of one ontology."""

    # The fingerprint of the ontology file these classes were built from.
    content_hash: str

    # The generated class for each ontology class, by class IRI.
    models: dict[str, type[OntologyThing]]

    # The Python field name given to each property, by property IRI.
    field_names: dict[str, str]

    # IRIs of the classes that could not use Python inheritance and were
    # built "flat" instead (see `_Builder._build_flat`).
    flattened: tuple[str, ...] = ()


def build_class_core(ontology: Ontology) -> ClassCore:
    """Create a Python class for every class in ``ontology``."""

    builder = _Builder(ontology)
    for class_iri in ontology.classes:
        builder.build(class_iri)

    return ClassCore(
        content_hash=ontology.content_hash,
        models=builder.models,
        field_names=builder.field_name_of,
        flattened=tuple(sorted(builder.flattened)),
    )


class _Builder:
    """Does the work for ``build_class_core``.

    It is a class only so that its methods can share a few things: the
    ontology, the tables worked out at the start, and the classes built so far.
    """

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology

        # Tables worked out once, before any class is built. Each is a dict
        # keyed by class IRI (or property IRI for `field_name_of`).
        self.parents_of = _effective_parents(ontology)
        self.restrictions_of = _effective_restrictions(ontology)
        self.property_iris_of = _direct_properties(ontology, self.restrictions_of)
        self.class_name_of = _choose_class_names(ontology)
        self.field_name_of = _choose_field_names(ontology)

        # What has been built so far.
        self.models: dict[str, type[OntologyThing]] = {}  # finished classes, by class IRI
        self.flattened: list[str] = []  # classes built without inheritance
        self.in_progress: set[str] = set()  # classes we are in the middle of building
        self.ancestors_cache: dict[str, list[str]] = {}  # see `_ancestors`

    def build(self, class_iri: str) -> type[OntologyThing]:
        """Return the Python class for ``class_iri``, building it if needed."""

        # Already built (for example as the parent of an earlier class).
        if class_iri in self.models:
            return self.models[class_iri]

        record = self.ontology.classes[class_iri]
        self.in_progress.add(class_iri)

        # Step 1: build the parents first, because a Python class can only be
        # created after its base classes exist.
        bases: list[type[OntologyThing]] = []
        for parent_iri in self._closest_parents(class_iri):
            if parent_iri in self.in_progress:
                # A loop: this class is (indirectly) its own ancestor. Ontologies
                # allow that, Python does not. We leave this parent out.
                continue
            bases.append(self.build(parent_iri))
        if not bases:
            bases = [OntologyThing]

        # Step 2: the fields this class adds itself.
        fields = self._fields_for(class_iri, self.property_iris_of.get(class_iri, []))

        # Step 3: create the class.
        class_name = self.class_name_of[class_iri]
        try:
            model = _new_class(class_name, tuple(bases), fields, record)
        except TypeError as error:
            # Python could not put the base classes in a consistent order
            # (its error message calls this the "MRO", the method resolution
            # order). This happens with a few tangled hierarchies. We then
            # build the class without inheritance. Any other TypeError is a
            # real mistake and must not be hidden.
            if "MRO" not in str(error):
                raise
            model = self._build_flat(record, class_name)
            self.flattened.append(class_iri)

        model.class_iri = class_iri
        self.models[class_iri] = model
        self.in_progress.discard(class_iri)
        return model

    def _closest_parents(self, class_iri: str) -> list[str]:
        """Return the parents of a class, leaving out the redundant ones.

        Ontologies often state more than necessary: "C is a kind of A" and
        "C is a kind of B", although B is already a kind of A. Python refuses
        such a pair of base classes, and A adds nothing, because C inherits
        from A through B anyway. So we drop every parent that is an ancestor
        of another parent.
        """

        parents = self.parents_of[class_iri]
        closest = []
        for parent in parents:
            is_redundant = False
            for other in parents:
                if other == parent:
                    continue
                parent_is_above_other = parent in self._ancestors(other)
                other_is_above_parent = other in self._ancestors(parent)
                # Drop `parent` if `other` already brings it along. (If each
                # is above the other, they form a loop; then we keep both.)
                if parent_is_above_other and not other_is_above_parent:
                    is_redundant = True
            if not is_redundant:
                closest.append(parent)
        return closest

    def _ancestors(self, class_iri: str) -> list[str]:
        """Return all ancestors of a class (parents, their parents, ...), each once."""

        # The answer is needed many times, so we remember it after the first time.
        if class_iri in self.ancestors_cache:
            return self.ancestors_cache[class_iri]

        found: list[str] = []
        to_visit = list(self.parents_of[class_iri])
        while to_visit:
            current = to_visit.pop(0)
            if current in found:
                continue  # already seen; this also stops us going round a loop
            found.append(current)
            to_visit.extend(self.parents_of[current])

        self.ancestors_cache[class_iri] = found
        return found

    def _build_flat(self, record: ClassRecord, class_name: str) -> type[OntologyThing]:
        """Build a class with no parents, copying the inherited fields into it.

        The class then has all the right fields, but Python no longer knows it
        is a kind of its parents (``issubclass`` says no).
        """

        # Collect the properties of this class and of all its ancestors.
        property_iris: list[str] = []
        for iri in [record.iri, *self._ancestors(record.iri)]:
            for property_iri in self.property_iris_of.get(iri, []):
                if property_iri not in property_iris:
                    property_iris.append(property_iri)

        fields = self._fields_for(record.iri, property_iris)
        return _new_class(class_name, (OntologyThing,), fields, record)

    def _fields_for(self, class_iri: str, property_iris: list[str]) -> dict[str, Any]:
        """Make the pydantic field definitions for the given properties.

        The result maps each field name to a pair ``(type, Field(...))``,
        which is the form ``create_model`` expects.
        """

        fields: dict[str, Any] = {}
        for property_iri in property_iris:
            prop = self.ontology.properties[property_iri]
            field_name = self.field_name_of[property_iri]
            fields[field_name] = _make_field(
                prop,
                kind=_value_kind(prop, self.ontology),
                single=self._holds_one_value(prop, class_iri),
            )
        return fields

    def _holds_one_value(self, prop: PropertyRecord, class_iri: str) -> bool:
        """Decide whether a field holds one value (True) or a list (False)."""

        # A functional property can have only one value for any individual.
        if "functional" in prop.characteristics:
            return True

        # The class, or any of its ancestors, may limit the property to one
        # value. A limit stated on an ancestor holds for this class as well.
        for iri in [class_iri, *self._ancestors(class_iri)]:
            for restriction in self.restrictions_of[iri]:
                if restriction.property == prop.iri and _limits_to_one(restriction, prop):
                    return True

        return False


def _new_class(
    name: str,
    bases: tuple[type[OntologyThing], ...],
    fields: dict[str, Any],
    record: ClassRecord,
) -> type[OntologyThing]:
    """Create one Python class while the program is running.

    ``create_model`` is pydantic's tool for this. The call below does what
    this statement would do if we could write it by hand::

        class <name>(<bases>):
            '''<the definition of the ontology class>'''
            <fields>

    Raises:
        TypeError: if Python cannot combine the base classes.
    """

    # Settings for this one class. They only affect its JSON Schema:
    #   title              the name people know the class by (its label)
    #   json_schema_extra  an extra entry saying which ontology class this is
    settings = {
        "title": record.label(),
        "json_schema_extra": {"iri": record.iri},
    }

    created = create_model(
        name,
        __base__=bases,
        # The definition becomes the class's docstring and the schema's
        # "description". A class without a definition has neither.
        __doc__=record.definition,
        __cls_kwargs__=settings,
        **fields,
    )

    # `cast` does nothing when the program runs. It only tells the type
    # checker what we know: the new class is a kind of OntologyThing.
    return cast("type[OntologyThing]", created)


# ---------------------------------------------------------------------------
# Tables worked out before any class is built
# ---------------------------------------------------------------------------


def _effective_parents(ontology: Ontology) -> dict[str, list[str]]:
    """Work out the parents of every class, including the implied ones.

    Besides the stated superclasses, a class that is described by a formula
    "X and ..." is necessarily a kind of X. For example::

        VegetarianPizza  is the same as  (Pizza and not (hasTopping some Meat))

    makes every VegetarianPizza a Pizza, although the file never says
    "VegetarianPizza is a subclass of Pizza". The same holds when the "and"
    formula is given as a superclass.

    Parents that are defined in another ontology are left out: we have no
    record for them and cannot build a class from them.
    """

    result: dict[str, list[str]] = {}
    for record in ontology.classes.values():
        parents = list(record.parents)
        for expression in [*record.superclass_expressions, *record.equivalent_to]:
            if expression.kind == "and":
                for operand in expression.operands:
                    if operand.kind == "named":
                        parents.append(operand.iri)

        # Keep each parent once, in a fixed order, and only those we know.
        known = []
        for parent in sorted(set(parents)):
            if parent in ontology.classes and parent != record.iri:
                known.append(parent)
        result[record.iri] = known
    return result


def _effective_restrictions(ontology: Ontology) -> dict[str, list[Expression]]:
    """Collect, for every class, the restrictions that hold for all its members.

    A restriction is a formula about one property, such as "writes some
    Paper". It holds for the class when it is stated as a superclass, or as
    one part of an "and" (also inside a definition such as "X and (p some Y)").

    Restrictions on an inverse property ("inverse writes some Person") are
    left out. They describe links that point *to* the individual, and the
    fields of a class only hold links that start *from* it.
    """

    result: dict[str, list[Expression]] = {}
    for record in ontology.classes.values():
        restrictions: list[Expression] = []

        # Start with the stated formulas, then take "and" formulas apart.
        to_visit = [*record.superclass_expressions, *record.equivalent_to]
        while to_visit:
            expression = to_visit.pop(0)
            if expression.kind == "and":
                to_visit.extend(expression.operands)
            elif expression.property and not expression.inverse:
                restrictions.append(expression)

        result[record.iri] = restrictions
    return result


def _direct_properties(
    ontology: Ontology, restrictions_of: dict[str, list[Expression]]
) -> dict[str, list[str]]:
    """Work out, for every class, which properties become its fields.

    Returns a dict from class IRI to a list of property IRIs. Inherited
    properties are not included; Python inheritance adds those.
    """

    result: dict[str, list[str]] = {}

    def add(class_iri: str, property_iri: str) -> None:
        """Note that ``property_iri`` is a field of ``class_iri`` (once only)."""

        if class_iri not in ontology.classes or property_iri not in ontology.properties:
            return  # defined in another ontology; we have no record for it
        if ontology.properties[property_iri].kind == "annotation":
            return  # annotations are notes about things, not data fields
        properties = result.setdefault(class_iri, [])
        if property_iri not in properties:
            properties.append(property_iri)

    # Rule 1: a property is a field of every class in its domain.
    for prop in ontology.properties.values():
        for class_iri in prop.domains:
            add(class_iri, prop.iri)

        # A domain may be a formula such as "(Author or Reviewer)". The
        # property then applies to each of the named classes in it.
        for expression in prop.domain_expressions:
            if expression.kind == "or":
                for operand in expression.operands:
                    if operand.kind == "named":
                        add(operand.iri, prop.iri)

    # Rule 2: a restriction on a class, such as "writes some Paper", also
    # makes the property a field of that class.
    for class_iri, restrictions in restrictions_of.items():
        for restriction in restrictions:
            add(class_iri, restriction.property)

    return result


def _choose_class_names(ontology: Ontology) -> dict[str, str]:
    """Choose a Python class name for every ontology class.

    Classes are handled in alphabetical order of their IRIs, so the same
    ontology always gives the same names.
    """

    used: set[str] = set()
    names = {}
    for class_iri in sorted(ontology.classes):
        names[class_iri] = _python_name(short_name(class_iri), used)
    return names


def _choose_field_names(ontology: Ontology) -> dict[str, str]:
    """Choose a Python field name for every property.

    Each property gets one name for the whole ontology. This guarantees that
    two different properties never end up with the same field name, even
    when one is defined on a class and the other on its subclass.
    """

    # Names that are already taken: `iri`, `to_triples`, and every attribute
    # pydantic's BaseModel has (such as `copy` or `json`).
    used = set(dir(OntologyThing))

    names = {}
    for property_iri in sorted(ontology.properties):
        names[property_iri] = _python_name(short_name(property_iri), used)
    return names


# ---------------------------------------------------------------------------
# Building one field
# ---------------------------------------------------------------------------


def _value_kind(prop: PropertyRecord, ontology: Ontology) -> str:
    """Decide whether a property's values are things ("object") or data ("data").

    Usually the ontology says so. When it only says "this is a property"
    (plain RDFS does that), we look at the range: if the range is one of the
    ontology's classes, the values are things; otherwise we treat them as data.
    """

    if prop.kind in ("object", "data"):
        return prop.kind

    for range_iri in prop.ranges:
        if range_iri in ontology.classes:
            return "object"
    return "data"


def _limits_to_one(restriction: Expression, prop: PropertyRecord) -> bool:
    """Return True if a restriction allows at most one value for the property.

    "p max 1" and "p exactly 1" do. The qualified form "p max 1 Paper" only
    limits the values that are Papers; other values could still exist. It
    counts only if every value of the property must be a Paper anyway, that
    is, if Paper is the property's range (or the filler is owl:Thing,
    which means "anything").
    """

    if restriction.kind not in ("max", "exactly") or restriction.number != 1:
        return False

    filler = restriction.filler
    if filler is None:
        return True  # unqualified: it counts all values
    if filler.kind != "named":
        return False
    return filler.iri == str(OWL.Thing) or filler.iri in prop.ranges


def _make_field(prop: PropertyRecord, *, kind: str, single: bool) -> tuple[Any, Any]:
    """Return the ``(type, Field(...))`` pair that defines one field.

    ``kind`` is "object" or "data" (see ``_value_kind``); ``single`` says
    whether the field holds one value or a list.
    """

    # What one value looks like, and which RDF datatype to write it with.
    value_type: Any = Iri  # object properties hold the IRI of another individual
    datatype = None
    if kind == "data":
        value_type = str
        for range_iri in prop.ranges:
            if range_iri in _PYTHON_TYPE_FOR_DATATYPE:
                value_type = _PYTHON_TYPE_FOR_DATATYPE[range_iri]
                # Plain text needs no datatype mark in RDF, so we record one
                # only for the other types.
                if range_iri != str(XSD.string):
                    datatype = range_iri
                break

    # A note stored with the field. It appears in the JSON Schema, and
    # `to_triples` uses it to know how to write the field's values.
    #   iri       the ontology property this field stands for
    #   kind      "object" (values are things) or "data" (values are data)
    #   range     what the values should be: the IRIs of classes or datatypes
    #   datatype  the RDF datatype to write data values with
    note: dict[str, Any] = {"iri": prop.iri, "kind": kind}
    if prop.ranges:
        note["range"] = list(prop.ranges)
    if datatype is not None:
        note["datatype"] = datatype

    # What a reader of the schema sees: the property's label as the title,
    # and its definition (if it has one) as the description.
    title = prop.label()
    description = prop.definition

    if single:
        # One optional value; None means "not known".
        return (
            value_type | None,
            Field(default=None, title=title, description=description, json_schema_extra=note),
        )

    # A list of values; an empty list means "none known".
    # `default_factory=list` gives every object its own new empty list.
    return (
        list[value_type],
        Field(default_factory=list, title=title, description=description, json_schema_extra=note),
    )


def _python_name(text: str, used: set[str]) -> str:
    """Turn ``text`` into a valid, unused Python name and mark it as used.

    Examples: ``has-part`` becomes ``has_part``, ``class`` becomes ``class_``,
    ``3DModel`` becomes ``n3DModel``, and a second ``name`` becomes ``name_2``.
    A name that pydantic uses itself, such as ``copy``, also gets a number:
    ``copy_2``.
    """

    # Replace every character that is not a letter, digit or underscore.
    # (Letters of any alphabet are fine: Python allows them in names.)
    name = re.sub(r"\W", "_", text)

    # Pydantic does not allow field names that start with an underscore.
    name = name.lstrip("_")
    if not name:
        name = "unnamed"

    # A name cannot start with a digit.
    if name[0].isdigit():
        name = "n" + name

    # Words such as "class" or "from" are reserved by Python itself.
    if keyword.iskeyword(name):
        name = name + "_"

    # If the name is taken, try name_2, name_3, ... until one is free.
    candidate = name
    number = 1
    while candidate in used:
        number += 1
        candidate = f"{name}_{number}"
    used.add(candidate)
    return candidate
