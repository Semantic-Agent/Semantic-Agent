"""Plain records that describe what is in an ontology.

After an ontology file is read (see ``loader.py``), the rest of the program
does not work with the file or with RDF triples. It works with the simple
records defined here:

* ``ClassRecord``       one class, e.g. "Person"
* ``PropertyRecord``    one property, e.g. "has author"
* ``IndividualRecord``  one individual, e.g. "Alice"
* ``Expression``        a class described by a formula, e.g. "reviews some Paper"
* ``Ontology``          everything in one ontology

The records are "frozen": once created they cannot be changed. If an ontology
changes, we load it again and get a new set of records.

Everything is identified by its IRI, the full web-style name such as
``http://example.org/people#Person``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Label:
    """A human-readable name, with the language it is written in.

    Example: ``Label(text="Person", language="en")``.
    ``language`` is an empty string when the ontology does not say.
    """

    text: str
    language: str = ""


@dataclass(frozen=True)
class Expression:
    """A class (or a set of values) described by a formula instead of a name.

    OWL lets you describe a class without naming it, for example "things that
    review at least one Paper". Such a description is called a class
    expression. Expressions can contain other expressions, like formulas.

    ``kind`` says which sort of expression this is. The other fields are
    filled in depending on the kind:

    ===========  ==============================  ===========================
    kind         meaning                         fields used
    ===========  ==============================  ===========================
    "named"      a class or datatype by name     iri
    "and"        all of these at once            operands
    "or"         at least one of these           operands
    "not"        everything except this          operands (exactly one)
    "one_of"     a fixed list of things          values
    "some"       has at least one such value     property, filler
    "only"       has only such values            property, filler
    "value"      has exactly this value          property, values (one)
    "self"       is related to itself            property
    "min"        has at least N values           property, number, filler*
    "max"        has at most N values            property, number, filler*
    "exactly"    has exactly N values            property, number, filler*
    "datatype"   a datatype with limits          iri, values (the limits)
    "unknown"    something we could not read     (none)
    ===========  ==============================  ===========================

    ``filler*``: optional. "min 2 Paper" has a filler, "min 2" has none.

    Use ``text()`` to get a readable form such as ``reviews some Paper``.

    ``values`` holds what is shown, which is short: ``x`` for an individual
    of any vocabulary, ``"chat"`` for a text in any language. Two different
    formulas can therefore show the same values. ``full_values`` tells them
    apart: it holds the same entries in full.
    """

    kind: str
    iri: str = ""
    property: str = ""  # IRI of the property, for restrictions
    inverse: bool = False  # True if the property is used backwards ("inverse p")
    operands: tuple["Expression", ...] = ()
    filler: "Expression | None" = None
    number: int | None = None
    values: tuple[str, ...] = ()
    # One entry for each entry of `values`: an individual's whole IRI, or a
    # value with its language or datatype (``"chat"@fr``). For a limit of a
    # datatype, the whole IRI of the kind of limit comes first.
    full_values: tuple[str, ...] = ()

    def text(self) -> str:
        """Return the expression in readable form, e.g. ``(Author or Reviewer)``.

        The notation follows the OWL "Manchester syntax", which is the one
        Protégé shows. IRIs are shortened to their last part.
        """

        if self.kind == "named":
            return short_name(self.iri)

        if self.kind in ("and", "or"):
            # Join the operands with the word " and " or " or ".
            parts = [operand.text() for operand in self.operands]
            return "(" + f" {self.kind} ".join(parts) + ")"

        if self.kind == "not":
            return "not " + self.operands[0].text()

        if self.kind == "one_of":
            return "{" + ", ".join(self.values) + "}"

        if self.kind == "datatype":
            return short_name(self.iri) + "[" + ", ".join(self.values) + "]"

        if self.kind == "unknown":
            return "(unreadable expression)"

        # Everything else is a restriction on a property.
        property_text = short_name(self.property)
        if self.inverse:
            property_text = "inverse " + property_text

        if self.kind == "self":
            return f"{property_text} Self"

        if self.kind == "value":
            return f"{property_text} value {self.values[0]}"

        if self.kind in ("some", "only"):
            filler_text = self.filler.text() if self.filler is not None else "Thing"
            return f"{property_text} {self.kind} {filler_text}"

        # "min", "max" or "exactly": the filler is optional.
        result = f"{property_text} {self.kind} {self.number}"
        if self.filler is not None:
            result += " " + self.filler.text()
        return result


@dataclass(frozen=True)
class ClassRecord:
    """One class of the ontology."""

    iri: str
    labels: tuple[Label, ...] = ()  # all names, in every language
    definition: str | None = None  # the explanatory text, if the ontology has one
    deprecated: bool = False  # True if the ontology marks the class as no longer in use

    # IRIs of the direct, named superclasses ("Author is a kind of Person").
    parents: tuple[str, ...] = ()

    # Superclasses given as formulas ("every Review reviews some Paper").
    superclass_expressions: tuple[Expression, ...] = ()

    # Exact definitions: the class is the same as each of these.
    # Entries can be named classes or formulas.
    equivalent_to: tuple[Expression, ...] = ()

    # IRIs of classes that share no members with this one.
    disjoint_with: tuple[str, ...] = ()

    # Keys: each key is a group of property IRIs whose values together
    # identify a member of the class (like a passport number identifies a person).
    keys: tuple[tuple[str, ...], ...] = ()

    # Other names: alternative and hidden labels, and synonyms. Only finding
    # by letters reads them (``alignments/by_letters.py``). They are kept
    # apart from ``labels``: `search`, `describe` and the candidates by words
    # read the labels alone.
    other_names: tuple[Label, ...] = ()

    def label(self, language: str = "en") -> str:
        """Return the best name to show a person. See ``best_label``."""

        return best_label(self.iri, self.labels, language)


@dataclass(frozen=True)
class PropertyRecord:
    """One property of the ontology."""

    iri: str
    # "object":     links a thing to another thing (owl:ObjectProperty)
    # "data":       links a thing to a value such as a number (owl:DatatypeProperty)
    # "annotation": a note about something (owl:AnnotationProperty)
    # "unknown":    the ontology does not say which of these it is
    kind: str
    labels: tuple[Label, ...] = ()
    definition: str | None = None
    deprecated: bool = False

    parents: tuple[str, ...] = ()  # IRIs of the direct superproperties

    # Where the property is used (domain) and what its values are (range).
    # Named classes and datatypes are listed by IRI; formulas such as
    # "(Author or Reviewer)" are listed separately.
    domains: tuple[str, ...] = ()
    ranges: tuple[str, ...] = ()
    domain_expressions: tuple[Expression, ...] = ()
    range_expressions: tuple[Expression, ...] = ()

    # Logical characteristics, as plain words. Possible entries:
    # "functional", "inverse functional", "transitive", "symmetric",
    # "asymmetric", "reflexive", "irreflexive".
    characteristics: tuple[str, ...] = ()

    inverse_of: tuple[str, ...] = ()  # properties that mean the same, read backwards
    equivalent_to: tuple[str, ...] = ()  # properties that mean exactly the same
    disjoint_with: tuple[str, ...] = ()  # properties that never link the same pair

    # Property chains. The chain (hasParent, hasBrother) on "hasUncle" means:
    # if x hasParent y and y hasBrother z, then x hasUncle z.
    chains: tuple[tuple[str, ...], ...] = ()

    other_names: tuple[Label, ...] = ()  # as for a class: see ``ClassRecord.other_names``

    def label(self, language: str = "en") -> str:
        """Return the best name to show a person. See ``best_label``."""

        return best_label(self.iri, self.labels, language)


@dataclass(frozen=True)
class IndividualRecord:
    """One individual: a single named thing, such as a particular person."""

    iri: str
    labels: tuple[Label, ...] = ()
    types: tuple[str, ...] = ()  # IRIs of the classes it belongs to

    def label(self, language: str = "en") -> str:
        """Return the best name to show a person. See ``best_label``."""

        return best_label(self.iri, self.labels, language)


@dataclass(frozen=True)
class Ontology:
    """Everything we read from one ontology file."""

    # A fingerprint of the file's exact contents (SHA-256). Two files with the
    # same fingerprint are identical; if the file changes, so does this.
    content_hash: str

    classes: dict[str, ClassRecord]  # IRI -> class
    properties: dict[str, PropertyRecord]  # IRI -> property
    individuals: dict[str, IndividualRecord]  # IRI -> individual

    iri: str | None = None  # the ontology's own IRI, if it states one
    version_iri: str | None = None  # the IRI of this particular version, if stated

    # IRIs of other ontologies this one imports. They are recorded here but
    # NOT loaded: classes defined only in an imported ontology are missing.
    imports: tuple[str, ...] = ()

    def find_iris(self, text: str) -> list[str]:
        """Find named things of any sort (classes, properties, individuals) by name.

        ``text`` may be a full IRI, the last part of an IRI (``Person``), or a
        label in any language. Upper and lower case do not matter for names.

        Returns the IRIs of every match: an empty list if nothing fits, and
        more than one if the name is used by several things.
        """

        every_record: list[ClassRecord | PropertyRecord | IndividualRecord] = [
            *self.classes.values(),
            *self.properties.values(),
            *self.individuals.values(),
        ]

        # A full IRI identifies exactly one thing.
        for record in every_record:
            if record.iri == text:
                return [record.iri]

        wanted = text.lower()
        matches = []
        for record in every_record:
            names = [short_name(record.iri)]
            for label in record.labels:
                names.append(label.text)
            if wanted in [name.lower() for name in names] and record.iri not in matches:
                matches.append(record.iri)
        return matches

    def find_classes(self, text: str) -> list[ClassRecord]:
        """Find classes by what a person would type.

        ``text`` may be a full IRI, the last part of an IRI (``Person``), or a
        label in any language. Upper and lower case do not matter for names.

        Returns every match: an empty list if nothing fits, and more than one
        record if the name is used by several classes.
        """

        # A full IRI identifies exactly one class.
        if text in self.classes:
            return [self.classes[text]]

        wanted = text.lower()
        matches = []
        for record in self.classes.values():
            names = [short_name(record.iri)]
            for label in record.labels:
                names.append(label.text)
            if wanted in [name.lower() for name in names]:
                matches.append(record)
        return matches


def best_label(iri: str, labels: tuple[Label, ...], language: str) -> str:
    """Choose the name to show for something.

    The order of preference is:

    1. a label in the wanted language,
    2. a label with no language given,
    3. any label at all,
    4. the last part of the IRI (``.../people#Person`` gives ``Person``).
    """

    for label in labels:
        if label.language == language:
            return label.text

    for label in labels:
        if label.language == "":
            return label.text

    if labels:
        return labels[0].text

    return short_name(iri)


def short_name(iri: str) -> str:
    """Return the part of an IRI after the last ``#`` or ``/``.

    Example: ``http://example.org/people#Person`` gives ``Person``.
    """

    # Replace every "#" by "/", then take what follows the last "/".
    last_part = iri.replace("#", "/").rstrip("/").split("/")[-1]
    if last_part:
        return last_part
    return iri


def same_records(first: Ontology, second: Ontology) -> bool:
    """Return True if two ontologies have exactly the same records.

    Only the fingerprint is left out of the comparison. This is how we check
    that an ontology written to disk reads back as what we meant to write.
    """

    return (
        first.classes == second.classes
        and first.properties == second.properties
        and first.individuals == second.individuals
        and first.iri == second.iri
        and first.version_iri == second.version_iri
        and first.imports == second.imports
    )
