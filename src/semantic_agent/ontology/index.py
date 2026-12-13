"""The word index of an ontology: finding things by the words of their names, with a score.

A name such as ``E22_Human-Made_Object`` or ``ConferenceMember`` is taken
apart into words, and so is the text somebody types. Two texts are then
compared by the words they share, whatever their order and however they
were written. Three parts:

1. ``words_of`` takes a text apart into words.
2. ``word_index_of`` reads the records of an ontology and puts the index
   together: for every thing, the words of its name and of each label.
3. ``WordIndex.search`` finds the things that share a word with a text, and
   gives each a score from 0 to 1, the best first.

**How a text is taken apart** (``words_of``):

* every sign that is no letter and no digit separates words, and is no word
  itself: a space, ``_``, ``-``, a dot, a bracket, an apostrophe;
* a capital inside a word starts a new word: ``ConferenceMember`` gives
  ``conference``, ``member``; ``hasTopping`` gives ``has``, ``topping``;
* a row of capitals is one word, and its last capital starts a new word
  when a small letter follows: ``OWLClass`` gives ``owl``, ``class``;
  ``hasURL`` gives ``has``, ``url``. (The price: ``CRMsci`` gives ``cr``,
  ``msci``.);
* letters and digits that stand together stay together: ``E22`` is ``e22``;
* everything is in small letters; accents stay as written;
* a text in a script without spaces (``生产``) is one word.

**Which texts of a thing are indexed:** the last part of its IRI, and every
label the records hold, in every language.

**The weight of a word.** A rare word says more than a common one: in an
ontology of pizzas, ``pizza`` tells little and ``margherita`` much. The
weight of a word is ``log(1 + N / n)``, where N is the number of things in
the ontology and n the number of them that have the word in their name or
in a label. A typed word that the ontology does not hold weighs as a word
found once.

**The score** of a typed text against one name or label::

    the weight of the words the two share
    -------------------------------------------
    the weight of all words of the two together

It is 1 exactly when the two have the same words, and 0 when they share
none. A thing has several texts (its name and its labels): its score is
that of its best one.

**The beginning of a word** counts at half. If ``produc`` is typed and a
label has ``production``, the two count as one word, with the weight of
the label's word, and half of that weight counts as shared: ``produc``
against ``Production`` scores 0.5. A typed beginning is paired with one
word of a label only: the heaviest that begins so. Letters from the middle
of a word (``duct``) find nothing.

**Nothing is kept on disk.** The index is put together from the records
when it is needed; the debug log says how long that took.

Example::

    index = word_index_of(ontology, "crm")
    for found in index.search("made object"):
        print(score_as_text(found.score), found.sort, found.iri)
    # 0.63 class http://www.cidoc-crm.org/cidoc-crm/E22_Human-Made_Object
    # 0.31 property http://www.cidoc-crm.org/cidoc-crm/P19i_was_made_for
    # 0.28 class http://www.cidoc-crm.org/cidoc-crm/E19_Physical_Object
    # ...
"""

from __future__ import annotations

import logging
import math
from bisect import bisect_left
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.debug import level_for
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from semantic_agent.ontology.records import (
        ClassRecord,
        IndividualRecord,
        Label,
        Ontology,
        PropertyRecord,
    )

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Taking a text apart into words
# ---------------------------------------------------------------------------


def words_of(text: str) -> list[str]:
    """Take ``text`` apart into its words, in small letters, in the order they stand.

    Examples::

        words_of("E22_Human-Made_Object")   # ["e22", "human", "made", "object"]
        words_of("ConferenceMember")        # ["conference", "member"]
        words_of("OWLClass")                # ["owl", "class"]
        words_of("has topping (of)")        # ["has", "topping", "of"]
    """

    words: list[str] = []
    word = ""  # the word being put together, as it was written

    for position, character in enumerate(text):
        # A sign that is no letter and no digit ends the word and is dropped.
        # (Letters of every script count as letters: "é", "产".)
        if not character.isalnum():
            if word:
                words.append(word.lower())
            word = ""
            continue

        if word and _starts_a_word(text, position):
            words.append(word.lower())
            word = ""
        word += character

    if word:
        words.append(word.lower())
    return words


def _starts_a_word(text: str, position: int) -> bool:
    """Return True if the capital at ``position`` starts a new word inside a word.

    The character before it is known to be a letter or a digit.
    """

    character = text[position]
    if not character.isupper():
        return False
    before = text[position - 1]

    # "conferenceMember", "e22Human": a capital after a small letter or a digit.
    if before.islower() or before.isdigit():
        return True

    # "OWLClass": the last capital of a row, with a small letter after it.
    after = text[position + 1] if position + 1 < len(text) else ""
    return before.isupper() and after.islower()


# ---------------------------------------------------------------------------
# 2. The index
# ---------------------------------------------------------------------------


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Indexed:
    """One thing of the ontology, as the index holds it."""

    iri: str
    sort: str  # "class", "property" or "individual"

    # The words of its name and of each of its labels: one set for each
    # text. Two texts with the same words are held once.
    texts: tuple[frozenset[str], ...]


@dataclass(frozen=True)
class Found:
    """One thing that a search found, with its score."""

    score: float  # from 0 to 1; 1 exactly when a text of the thing has the same words
    iri: str
    sort: str  # "class", "property" or "individual"


@dataclass(frozen=True)
class WordIndex:
    """The words of the names and labels of one ontology, ready to be searched."""

    # Every thing of the ontology that has at least one word, by its IRI.
    things: Mapping[str, Indexed]

    # For every word: the IRIs of the things that have it in a name or a label.
    holders: Mapping[str, tuple[str, ...]]

    # For every word: the names and labels that have it, each with the IRI
    # of its thing. A search scores these texts and no others: a text that
    # shares no word with what is typed scores 0 anyway.
    texts_with: Mapping[str, tuple[tuple[str, frozenset[str]], ...]]

    # Every word, in order of the alphabet. The words that begin with some
    # letters stand together in it, which is how a beginning is looked up.
    words: tuple[str, ...]

    # What each word weighs, worked out once: log(1 + N / n).
    weights: Mapping[str, float]

    def weight_of(self, word: str) -> float:
        """Return how much ``word`` weighs: the rarer in this ontology, the more.

        A word the ontology does not hold weighs as a word found once.
        """

        weight = self.weights.get(word)
        if weight is None:
            return _weight(len(self.things), 1)
        return weight

    def words_beginning_with(self, beginning: str) -> list[str]:
        """Return the words of the index that begin with ``beginning``, itself left out."""

        # The first place in the ordered list where such a word can stand;
        # from there on they follow each other.
        position = bisect_left(self.words, beginning)
        found = []
        while position < len(self.words) and self.words[position].startswith(beginning):
            if self.words[position] != beginning:
                found.append(self.words[position])
            position += 1
        return found

    def score(self, typed: frozenset[str], text: frozenset[str]) -> float:
        """Return the score of the typed words against the words of one name or label.

        See the top of this file: the weight of what the two share, divided
        by the weight of all their words together.
        """

        # The same words: 1, said outright, so that no rounding of the sums
        # below can make it a little less.
        if typed == text:
            return 1.0

        whole_words = typed & text

        # A typed word that is only the beginning of a word of the text is
        # paired with that word: the heaviest that begins so, and of two
        # that weigh the same, the first by the alphabet. Each word of the
        # text is paired with one typed beginning at most.
        free = set(text - whole_words)
        begun: list[str] = []  # the words of the text that a typed word begins
        beginnings: set[str] = set()  # the typed words that were paired
        for beginning in sorted(typed - whole_words):
            begins = [word for word in free if word.startswith(beginning)]
            if begins:
                word = min(begins, key=lambda word: (-self.weight_of(word), word))
                free.discard(word)
                begun.append(word)
                beginnings.add(beginning)

        # What the two share: the whole words in full, and half of every
        # word that was only begun. (`math.fsum` adds exactly, whatever the
        # order of the numbers, so the same words always give the same sum.)
        shared = math.fsum(
            [*[self.weight_of(word) for word in whole_words]]
            + [self.weight_of(word) / 2 for word in begun]
        )

        # All words of the two together. A typed beginning and its word
        # count as one word, the text's: the beginning is left out.
        together = math.fsum(self.weight_of(word) for word in (typed - beginnings) | text)

        if together <= 0:
            return 0.0
        return shared / together

    def search(self, text: str) -> list[Found]:
        """Return the things that share a word with ``text``: the best first.

        A thing is found if one of its texts has a word that was typed, or
        a word that begins with one. Things with the same score come in
        order of their names.
        """

        return self.search_words(frozenset(words_of(text)))

    def search_words(self, typed: frozenset[str]) -> list[Found]:
        """Do what ``search`` does, for words that are taken apart already.

        This is how the things of one ontology are looked for in another:
        the words of a name or label of the first are the "typed" words.
        """

        found = [
            Found(score=score, iri=iri, sort=self.things[iri].sort)
            for iri, score in self.best_scores(typed).items()
        ]

        # The highest score first; then by name, small and capital letters
        # alike; then by IRI, so that the order is always the same.
        found.sort(key=lambda one: (-one.score, short_name(one.iri).lower(), one.iri))
        return found

    def best_scores(self, typed: frozenset[str]) -> dict[str, float]:
        """Return, for every thing that shares a word with ``typed``, the score of its best text.

        A thing is in the answer if one of its texts has a typed word, or a
        word that begins with one. In no particular order.
        """

        # Which texts can have a score above 0: those that hold a typed
        # word, or a word that begins with one. Each is scored once.
        texts: set[tuple[str, frozenset[str]]] = set()
        for word in typed:
            for held in (word, *self.words_beginning_with(word)):
                texts.update(self.texts_with.get(held, ()))

        best: dict[str, float] = {}
        for iri, words in texts:
            score = self.score(typed, words)
            if score > best.get(iri, 0.0):
                best[iri] = score
        return best


def _weight(things: int, held_by: int) -> float:
    """Return what a word weighs that ``held_by`` of the ``things`` of an ontology have."""

    return math.log(1 + things / held_by)


def word_index_of(ontology: Ontology, name: str) -> WordIndex:
    """Put together the word index of ``ontology``.

    ``name`` is what the project calls the ontology; it is only written
    into the debug log.
    """

    started = monotonic()
    things: dict[str, Indexed] = {}
    holders: dict[str, list[str]] = {}
    texts_with: dict[str, list[tuple[str, frozenset[str]]]] = {}

    every_record: list[tuple[str, ClassRecord | PropertyRecord | IndividualRecord]] = [
        *[("class", record) for record in ontology.classes.values()],
        *[("property", record) for record in ontology.properties.values()],
        *[("individual", record) for record in ontology.individuals.values()],
    ]
    for sort, record in every_record:
        # The texts of a thing: the last part of its IRI, and every label.
        written = [short_name(record.iri), *[label.text for label in record.labels]]
        texts: list[frozenset[str]] = []
        for text in written:
            words = frozenset(words_of(text))
            if words and words not in texts:
                texts.append(words)
        if not texts:
            continue  # a name of signs only: there is no word to find it by

        things[record.iri] = Indexed(iri=record.iri, sort=sort, texts=tuple(texts))
        # Each word of the thing, once, whichever of its texts holds it.
        its_words: set[str] = set()
        for words in texts:
            its_words.update(words)
        for word in sorted(its_words):
            holders.setdefault(word, []).append(record.iri)
        # And each text under each of its words.
        for words in texts:
            for word in words:
                texts_with.setdefault(word, []).append((record.iri, words))

    index = WordIndex(
        things=things,
        holders={word: tuple(iris) for word, iris in holders.items()},
        texts_with={word: tuple(found) for word, found in texts_with.items()},
        words=tuple(sorted(holders)),
        weights={word: _weight(len(things), len(iris)) for word, iris in holders.items()},
    )

    # A step that only reads: a detail, unless it was slow.
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "word index of '%s': %d things, %d words (%.2f s)",
        name,
        len(index.things),
        len(index.words),
        seconds,
    )
    return index


# ---------------------------------------------------------------------------
# 3. Writing a score, and a thing that was found
# ---------------------------------------------------------------------------


def found_as_a_line(found: Found, labels: Sequence[Label]) -> str:
    """Write one thing that was found as a line, with its score in front.

    ``0.83  class  E22_Human-Made_Object  <IRI>  labels: ...``: the score,
    the sort of thing, its name and IRI, and its labels where they say more
    than the name. ``labels`` are the labels the records hold for the thing.
    """

    name = short_name(found.iri)
    line = f"{score_as_text(found.score)}  {found.sort}  {name}  <{found.iri}>"
    others = sorted({label.text for label in labels} - {name})
    if others:
        line += "  labels: " + ", ".join(others)
    return line


def score_as_text(score: float) -> str:
    """Write a score with two decimals, cut and not rounded up: ``0.83``.

    A score of 0.996 is written ``0.99``, so that ``1.00`` stands only
    where the words are the same.
    """

    # (The tiny amount added makes up for how a computer holds decimals:
    # 0.29 * 100 is 28.999999999999996 to it.)
    hundredths = math.floor(score * 100 + 1e-9)
    if score < 1:
        hundredths = min(hundredths, 99)
    return f"{hundredths / 100:.2f}"
