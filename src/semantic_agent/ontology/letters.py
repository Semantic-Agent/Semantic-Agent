"""Finding names that are written alike: by their letters, and not by whole words.

The word index (``index.py``) finds two names that share a word. It does
not see that ``Wrack`` and ``wreck`` are alike, or ``Submycenean`` and
``Submycenaean``, or ``Neolithikum`` and ``Neolithic``. This file compares
names by their letters:

1. ``threes_of`` cuts a name into every three letters in a row.
   ``wreck`` gives `` wr``, ``wre``, ``rec``, ``eck`` and ``ck ``: a space
   stands at the beginning and at the end, so that a first letter says more
   than one in the middle.
2. ``LetterIndex`` holds the names of many things, and finds those that
   share the most threes with a name that is asked for.

**How a name is cut.** Small and capital letters are alike. Every sign that
is no letter and no digit separates words, and so does ``_``: the names
``Upper_Lip``, ``upper lip`` and ``Upper-Lip`` are cut alike. Accents stay
as written.

**The score** of two names is what they share of what they have together::

    the weight of the threes the two share
    ------------------------------------------
    the weight of all threes of the two together

It is 1 when the two have the same threes, and 0 when they share none. A
rare three weighs more than a common one, as a rare word does in the word
index: the weight is ``log(1 + N / n)``, where N is the number of things in
the index and n the number of them that have it. A three that no thing has
weighs as one that a single thing has.

A thing can have several names. Its score is that of its best one.

Nothing here knows of ontologies: an index is made of names, and what they
are the names of is said by an id. Nothing is kept on disk.

Example::

    index = LetterIndex({"b1": ["wreck"], "b2": ["shipyard", "dock"]})
    for found in index.search(["Wrack"], limit=1):
        print(found.score, found.id, found.name)      # 0.213726218 b1 wreck
"""

from __future__ import annotations

import heapq
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# What separates the words of a name: every sign that is no letter and no
# digit. (`\W` is every sign but letters, digits and "_".)
_BETWEEN_WORDS = re.compile(r"[\W_]+")

# A score is rounded to this many digits behind the point. Sums of the same
# numbers in another order can differ in the last digit of all; two names
# that are equally alike must have equal scores.
_DIGITS = 9


def threes_of(name: str) -> frozenset[str]:
    """Return every three letters in a row of ``name``; nothing for a name without letters."""

    words = _BETWEEN_WORDS.sub(" ", name.lower()).strip()
    if not words:
        return frozenset()
    padded = f" {words} "
    return frozenset(padded[start : start + 3] for start in range(len(padded) - 2))


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Alike:
    """One thing of the index whose name is like the one that was asked for."""

    id: str
    score: float  # from 0 to 1; 1 for the same threes
    name: str  # the name of the thing that gave the score
    asked: str  # and the name it is like, of those that were asked for


class LetterIndex:
    """The names of many things, for finding those that are written like a given name."""

    def __init__(self, names: Mapping[str, Sequence[str]]) -> None:
        """Put the index together. ``names`` gives, for the id of each thing, its names."""

        # One entry for each name: the id of its thing, the name, its threes.
        # A name without letters (a sign alone) gets no entry.
        self._entries: list[tuple[str, str, frozenset[str]]] = []
        # For each three: the places, in the list of entries, that have it.
        self._places: dict[str, list[int]] = defaultdict(list)
        for id_, its_names in names.items():
            for name in its_names:
                threes = threes_of(name)
                if not threes:
                    continue
                for three in threes:
                    self._places[three].append(len(self._entries))
                self._entries.append((id_, name, threes))

        self._weight: dict[str, float] = {}
        for three, places in self._places.items():
            things = {self._entries[place][0] for place in places}
            self._weight[three] = math.log(1 + len(names) / len(things))
        self._weight_of_an_unknown = math.log(1 + len(names))
        # The weight of each entry's own threes together.
        self._weight_of_entry = [
            sum(self._weight[three] for three in threes) for _id, _name, threes in self._entries
        ]

    def search(self, names: Sequence[str], limit: int) -> list[Alike]:
        """Find the things with a name like one of ``names``: the ``limit`` most alike, best first.

        A thing that shares at least one three counts, once, with its best
        score. Things that are equally alike come in the order of their
        ids, so that the order is always the same.
        """

        # For each thing: its best score so far, with a minus in front, then
        # its name and the name it is like. Of two such triples the smaller
        # one is the better: the higher score, and of two names with one
        # score the first by the alphabet. (Plain triples and not `Alike`:
        # a large index goes through this step many thousand times.)
        best: dict[str, tuple[float, str, str]] = {}
        for name in names:
            threes = threes_of(name)
            weight = sum(self._weight.get(three, self._weight_of_an_unknown) for three in threes)

            # What each entry shares with the name. Only entries that share
            # something are looked at, which keeps a large index quick.
            shared: dict[int, float] = defaultdict(float)
            for three in threes:
                weight_of_three = self._weight.get(three, 0.0)
                for place in self._places.get(three, ()):
                    shared[place] += weight_of_three

            for place, both in shared.items():
                id_, its_name, _threes = self._entries[place]
                together = weight + self._weight_of_entry[place] - both
                found = (-round(both / together, _DIGITS), its_name, name)
                held = best.get(id_)
                if held is None or found < held:
                    best[id_] = found

        # (`nsmallest` gives the first few in order, without putting all in order.)
        first = heapq.nsmallest(limit, best.items(), key=lambda item: (item[1][0], item[0]))
        return [
            Alike(id=id_, score=-score, name=its_name, asked=asked)
            for id_, (score, its_name, asked) in first
        ]
