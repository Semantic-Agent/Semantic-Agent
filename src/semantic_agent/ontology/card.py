"""The entity card: one class, property or individual, always written in the same shape.

A thing of an ontology is shown in one of three sizes:

* ``line``: one line. The sort of thing, its name, one label, and what it is
  directly a subclass of (for a property: what it is a subproperty of, its
  domain and its range; for an individual: its types).
* ``paragraph``: a few lines. The IRI, one label, the direct superclasses,
  up to ten of the superclasses above those, the beginning of the
  definition, the formulas, and up to three siblings.
* ``full``: everything the records hold. It is what ``describe`` prints
  unless it is told otherwise.

A judgment shows a model the cards of the things it is asked about, and
``describe`` shows a person the same cards: what a model saw can always be
looked at.

**The words are those of ontology engineering,** as the Manchester syntax
of OWL names them, in small letters: ``subclass of``, ``subproperty of``,
``domain``, ``range``, ``inverse of``, ``equivalent to``, ``disjoint with``,
``types``. Three more that the syntax does not have:

* ``indirect superclasses``: the classes above the direct superclasses;
* ``ancestors``: every class above, the direct ones among them;
* ``siblings``: the other subclasses of its direct superclasses.

Which class is a subclass of which is asked of ``hierarchy.py``, as ``tree``
asks it: what the file states, and a class defined as "B and something
more" is a subclass of B.

**Which label a line and a paragraph show:** one. The English one if there
is one; of several English ones, the first by the alphabet. Else one that
names no language; else the first the records hold.

**The definition in a paragraph** is its beginning: at most 200
characters, cut at the end of a word, its line breaks taken out, and a
leading "Scope note:" left off.

Example::

    card_of(ontology, iri, "line")
    # class Margherita "Margherita pizza": subclass of NamedPizza, VegetarianDish
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.ontology.hierarchy import Hierarchy
    from semantic_agent.ontology.records import (
        ClassRecord,
        Expression,
        IndividualRecord,
        Label,
        Ontology,
        PropertyRecord,
    )

# The three sizes of a card, the smallest first.
Size = Literal["line", "paragraph", "full"]
SIZES: tuple[str, ...] = get_args(Size)

# A paragraph names at most this many of the classes above the direct
# superclasses, and at most this many siblings; then it says how many more.
INDIRECT_SUPERCLASSES_NAMED = 10
SIBLINGS_NAMED = 3

# A paragraph shows at most this many characters of a definition.
DEFINITION_SHOWN = 200


def card_of(ontology: Ontology, iri: str, size: Size, hierarchy: Hierarchy | None = None) -> str:
    """Write the card of the thing ``iri`` of ``ontology``, in the size asked for.

    ``hierarchy`` is the hierarchy of the ontology's classes, if the caller
    has it already; it is put together here if not. Whoever writes many
    cards hands it over, so that it is made once.

    Raises:
        KeyError: if the ontology has no class, property or individual ``iri``.
    """

    if iri in ontology.classes:
        record = ontology.classes[iri]
        if hierarchy is None:
            hierarchy = hierarchy_of(ontology)
        if size == "line":
            return _class_in_a_line(record, hierarchy)
        if size == "paragraph":
            return _class_in_a_paragraph(record, hierarchy)
        return _class_in_full(record, ontology, hierarchy)

    if iri in ontology.properties:
        prop = ontology.properties[iri]
        if size == "line":
            return _property_in_a_line(prop)
        if size == "paragraph":
            return _property_in_a_paragraph(prop)
        return _property_in_full(prop)

    individual = ontology.individuals[iri]
    if size == "line":
        return _individual_in_a_line(individual)
    if size == "paragraph":
        return _individual_in_a_paragraph(individual)
    return _individual_in_full(individual)


# ---------------------------------------------------------------------------
# A class
# ---------------------------------------------------------------------------


def _class_in_a_line(record: ClassRecord, hierarchy: Hierarchy) -> str:
    """One line: ``class Margherita "Margherita pizza": subclass of NamedPizza``."""

    line = _name_and_label("class", record.iri, record.labels, deprecated=record.deprecated)
    superclasses = names_of(hierarchy.parents_of(record.iri))
    if superclasses:
        line += ": subclass of " + ", ".join(superclasses)
    return line


def _class_in_a_paragraph(record: ClassRecord, hierarchy: Hierarchy) -> str:
    """A few lines: the label, where the class stands, what it is, what stands beside it."""

    lines = [f"class {short_name(record.iri)}  <{record.iri}>"]
    if record.deprecated:
        lines.append("  deprecated")
    _add_the_label(lines, record.labels)

    # The direct superclasses, named ones first and then the formulas; and
    # the nearest of the classes above them.
    direct = hierarchy.parents_of(record.iri)
    _add_line(lines, "subclass of", names_of(direct) + texts_of(record.superclass_expressions))
    above = [iri for iri in hierarchy.ancestors_of(record.iri) if iri not in direct]
    _add_some(lines, "indirect superclasses", names_of(above), INDIRECT_SUPERCLASSES_NAMED)

    _add_the_beginning_of_the_definition(lines, record.definition)
    _add_line(lines, "equivalent to", texts_of(record.equivalent_to))

    # The other subclasses of its direct superclasses, in order of name.
    siblings = {
        child for parent in direct for child in hierarchy.children_of(parent) if child != record.iri
    }
    in_order = sorted(siblings, key=short_name)
    _add_some(lines, "siblings", names_of(in_order), SIBLINGS_NAMED)
    return "\n".join(lines)


def _class_in_full(record: ClassRecord, ontology: Ontology, hierarchy: Hierarchy) -> str:
    """Everything the records hold about a class, one fact per line."""

    lines = [f"class {short_name(record.iri)}  <{record.iri}>"]
    if record.deprecated:
        lines.append("  deprecated")
    _add_the_labels_and_the_definition(lines, record)

    # Its place in the hierarchy: what it is directly a subclass of (named
    # classes first, then formulas); everything above it, the nearest
    # first; its direct subclasses; and how many classes lie below it in
    # all. The second and the fourth line are left out where they would
    # only repeat the line before: where the direct superclasses are all
    # there is above, and the direct subclasses all there is below.
    direct = hierarchy.parents_of(record.iri)
    ancestors = hierarchy.ancestors_of(record.iri)
    subclasses = hierarchy.children_of(record.iri)
    descendants = len(hierarchy.descendants_of(record.iri))
    _add_line(lines, "subclass of", names_of(direct) + texts_of(record.superclass_expressions))
    if len(ancestors) > len(direct):
        _add_line(lines, "ancestors", names_of(ancestors))
    _add_line(lines, "subclasses", names_of(subclasses))
    if descendants > len(subclasses):
        lines.append(f"  descendants: {descendants} classes")

    _add_line(lines, "equivalent to", texts_of(record.equivalent_to))
    _add_line(lines, "disjoint with", names_of(record.disjoint_with))
    for key in record.keys:
        _add_line(lines, "key", names_of(key))

    # The properties that have this class as their domain, each with its
    # range, and the ones that have it as their range, each with its
    # domain. Only those stated for this very class: what its superclasses
    # have, it has too. Where a property states no other side, it is named
    # alone.
    as_domain = []
    as_range = []
    for prop in ontology.properties.values():
        if record.iri in prop.domains:
            its_range = ", ".join(names_of(prop.ranges))
            as_domain.append(_with_the_other_side(prop.iri, "range", its_range))
        if record.iri in prop.ranges:
            its_domain = ", ".join(names_of(prop.domains))
            as_range.append(_with_the_other_side(prop.iri, "domain", its_domain))
    _add_line(lines, "domain of", sorted(as_domain))
    _add_line(lines, "range of", sorted(as_range))
    if direct and (as_domain or as_range):
        lines.append("  (the properties of its superclasses apply to it as well)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# A property
# ---------------------------------------------------------------------------


def _property_in_a_line(record: PropertyRecord) -> str:
    """One line: ``object property writes: subproperty of creates; domain Author; range Book``."""

    sort = f"{record.kind} property"
    line = _name_and_label(sort, record.iri, record.labels, deprecated=record.deprecated)

    # Only what the ontology states: a part that it does not state is left out.
    parts = []
    if record.parents:
        parts.append("subproperty of " + ", ".join(names_of(record.parents)))
    domain = names_of(record.domains) + texts_of(record.domain_expressions)
    if domain:
        parts.append("domain " + ", ".join(domain))
    range_ = names_of(record.ranges) + texts_of(record.range_expressions)
    if range_:
        parts.append("range " + ", ".join(range_))
    if parts:
        line += ": " + "; ".join(parts)
    return line


def _property_in_a_paragraph(record: PropertyRecord) -> str:
    """A few lines: the label, the beginning of the definition, and what the property links."""

    lines = [f"{record.kind} property {short_name(record.iri)}  <{record.iri}>"]
    if record.deprecated:
        lines.append("  deprecated")
    _add_the_label(lines, record.labels)
    _add_the_beginning_of_the_definition(lines, record.definition)
    _add_line(lines, "subproperty of", names_of(record.parents))
    _add_line(lines, "domain", names_of(record.domains) + texts_of(record.domain_expressions))
    _add_line(lines, "range", names_of(record.ranges) + texts_of(record.range_expressions))
    _add_line(lines, "inverse of", names_of(record.inverse_of))
    return "\n".join(lines)


def _property_in_full(record: PropertyRecord) -> str:
    """Everything the records hold about a property, one fact per line."""

    lines = [f"{record.kind} property {short_name(record.iri)}  <{record.iri}>"]
    if record.deprecated:
        lines.append("  deprecated")
    _add_the_labels_and_the_definition(lines, record)
    _add_line(lines, "characteristics", list(record.characteristics))
    _add_line(lines, "subproperty of", names_of(record.parents))
    _add_line(lines, "domain", names_of(record.domains) + texts_of(record.domain_expressions))
    _add_line(lines, "range", names_of(record.ranges) + texts_of(record.range_expressions))
    _add_line(lines, "inverse of", names_of(record.inverse_of))
    _add_line(lines, "equivalent to", names_of(record.equivalent_to))
    _add_line(lines, "disjoint with", names_of(record.disjoint_with))
    for chain in record.chains:
        # "o" is the usual sign for "followed by" in a property chain.
        _add_line(lines, "chain", [" o ".join(names_of(chain))])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# An individual
# ---------------------------------------------------------------------------


def _individual_in_a_line(record: IndividualRecord) -> str:
    """One line: ``individual anna "Anna": type Author``."""

    line = _name_and_label("individual", record.iri, record.labels)
    if record.types:
        line += ": type " + ", ".join(names_of(record.types))
    return line


def _individual_in_a_paragraph(record: IndividualRecord) -> str:
    """A few lines: the label, and the classes the individual belongs to."""

    lines = [f"individual {short_name(record.iri)}  <{record.iri}>"]
    _add_the_label(lines, record.labels)
    _add_line(lines, "types", names_of(record.types))
    return "\n".join(lines)


def _individual_in_full(record: IndividualRecord) -> str:
    """Everything the records hold about an individual, one fact per line."""

    lines = [f"individual {short_name(record.iri)}  <{record.iri}>"]
    _add_line(lines, "labels", _labels_as_written(record.labels))
    _add_line(lines, "types", names_of(record.types))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The parts of a card
# ---------------------------------------------------------------------------


def one_label(labels: Sequence[Label]) -> str | None:
    """Choose the one label that a line and a paragraph show, or None if there is none.

    The English one if there is one, and of several English ones the first
    by the alphabet; else one that names no language, chosen the same way;
    else the first the records hold. A label marked ``en-GB`` or ``en-US``
    is an English one.
    """

    english = [
        label.text
        for label in labels
        if label.language.lower() == "en" or label.language.lower().startswith("en-")
    ]
    if english:
        return min(english)
    in_no_language = [label.text for label in labels if not label.language]
    if in_no_language:
        return min(in_no_language)
    if labels:
        return labels[0].text
    return None


def beginning_of(definition: str) -> str:
    """Return the beginning of a definition, as a paragraph shows it.

    Its line breaks are taken out and a leading "Scope note:" is left off.
    A text of more than 200 characters is cut at the end of a word, and
    three dots say that it goes on.
    """

    # Every run of spaces and line breaks becomes one space.
    text = " ".join(definition.split())
    text = text.removeprefix("Scope note:").strip()
    if len(text) <= DEFINITION_SHOWN:
        return text

    cut = text[:DEFINITION_SHOWN]
    # If the cut fell inside a word, go back to the end of the word before.
    # (A text with no space at all is cut where it is.)
    if not text[DEFINITION_SHOWN].isspace() and " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip() + " ..."


def names_of(iris: Sequence[str]) -> list[str]:
    """Shorten each IRI to its last part, e.g. ".../people#Person" to "Person"."""

    return [short_name(iri) for iri in iris]


def texts_of(expressions: Sequence[Expression]) -> list[str]:
    """Turn each formula into readable text, e.g. "reviews some Paper"."""

    return [expression.text() for expression in expressions]


def _with_the_other_side(property_iri: str, term: str, classes: str) -> str:
    """Name a property with its other side: ``writes (range Book)``; ``writes`` if it has none."""

    name = short_name(property_iri)
    if classes:
        return f"{name} ({term} {classes})"
    return name


def _name_and_label(
    sort: str, iri: str, labels: Sequence[Label], *, deprecated: bool = False
) -> str:
    """Begin a line: ``class Margherita "Margherita pizza"``.

    The label is left out where the thing has none, or where it says the
    same as the name. A thing that is no longer in use says so.
    """

    name = short_name(iri)
    line = f"{sort} {name}"
    if deprecated:
        line += " (deprecated)"
    label = one_label(labels)
    if label and label != name:
        line += f' "{label}"'
    return line


def _add_the_label(lines: list[str], labels: Sequence[Label]) -> None:
    """Add the line ``label: ...`` of a paragraph; nothing if the thing has no label."""

    label = one_label(labels)
    if label:
        lines.append(f"  label: {label}")


def _add_the_beginning_of_the_definition(lines: list[str], definition: str | None) -> None:
    """Add the line ``definition: ...`` of a paragraph; nothing if there is no definition."""

    if definition and definition.strip():
        lines.append(f"  definition: {beginning_of(definition)}")


def _add_the_labels_and_the_definition(
    lines: list[str], record: ClassRecord | PropertyRecord
) -> None:
    """Add what a full card says first: every label, and the definition whole."""

    _add_line(lines, "labels", _labels_as_written(record.labels))
    if record.definition:
        lines.append(f"  definition: {record.definition}")


def _labels_as_written(labels: Sequence[Label]) -> list[str]:
    """Write each label the Turtle way: "Margherita"@en, or "Margherita" with no language."""

    texts = []
    for label in labels:
        if label.language:
            texts.append(f'"{label.text}"@{label.language}')
        else:
            texts.append(f'"{label.text}"')
    return texts


def _add_line(lines: list[str], title: str, items: list[str]) -> None:
    """Add one indented line such as "  subclass of: Person, Agent"; nothing if empty."""

    if items:
        lines.append(f"  {title}: " + ", ".join(items))


def _add_some(lines: list[str], title: str, items: list[str], at_most: int) -> None:
    """Add a line that names the first ``at_most`` items and says how many more there are.

    Example: ``  siblings: Margherita, Napoletana and 4 more``.
    """

    if not items:
        return
    text = ", ".join(items[:at_most])
    left = len(items) - at_most
    if left > 0:
        text += f" and {left} more"
    lines.append(f"  {title}: {text}")
