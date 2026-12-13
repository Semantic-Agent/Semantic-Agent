"""How a thing is named in a list: by its name, and by its label where the name is an id.

A list names a thing by the last part of its IRI: ``Margherita``,
``E22_Human-Made_Object``. For most ontologies that can be read. A
thesaurus often names its concepts by ids instead::

    http://example.org/periods/_8bca4bf1          labelled "Bronze age"
    https://example.org/vocabularies/Concept/7219  labelled "Bronze age"

A list of such names, ``_8bca4bf1, _4d1096fb, 7219``, says nothing to a
person or to a model. So the label is written beside the name where the
name does not say it already::

    _8bca4bf1 "Bronze age"

**When the label is added:** where the name and the label share no word
(words as the word index takes them apart, ``index.py``). ``_8bca4bf1``
and "Bronze age" share none, so the label is added.
``E22_Human-Made_Object`` and "E22 Human-Made Object" share theirs, and so
do ``Margherita`` and "Margherita pizza": nothing is added. No guess is
made about what an id looks like.

**Which label:** one (``one_label``). The English one if there is one,
and of several English ones the first by the alphabet; else one that names
no language; else the first the records hold.

Used wherever things are named in a list: the candidates of matching, the
pairs of an alignment, the class tree, and the lists of a card
(``subclass of``, ``subclasses``, ``siblings``, ``domain``, ``range``).

Example::

    name_in(ontology, "http://example.org/periods/_8bca4bf1")   # '_8bca4bf1 "Bronze age"'
    name_in(ontology, "http://example.org/food#Margherita")     # 'Margherita'
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.ontology.index import words_of
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.ontology.records import Label, Ontology


def one_label(labels: Sequence[Label]) -> str | None:
    """Choose the one label that stands for a thing, or None if it has none.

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


def name_with_label(iri: str, labels: Sequence[Label]) -> str:
    """Name a thing in a list: its short name, and its label where the two share no word.

    ``labels`` are the labels the records hold for the thing.
    """

    name = short_name(iri)
    label = one_label(labels)
    if label and not set(words_of(name)) & set(words_of(label)):
        return f'{name} "{label}"'
    return name


def name_in(ontology: Ontology | None, iri: str) -> str:
    """Name the thing ``iri`` of ``ontology`` in a list.

    A thing the ontology does not have (a class of another ontology, such
    as ``owl:Thing``, or any thing when no ontology is at hand) is named by
    the last part of its IRI alone.
    """

    if ontology is not None:
        for records in (ontology.classes, ontology.properties, ontology.individuals):
            record = records.get(iri)
            if record is not None:
                return name_with_label(iri, record.labels)
    return short_name(iri)


def names_in(ontology: Ontology | None, iris: Sequence[str]) -> list[str]:
    """Name each of the things ``iris`` of ``ontology`` in a list, in the order given."""

    return [name_in(ontology, iri) for iri in iris]
