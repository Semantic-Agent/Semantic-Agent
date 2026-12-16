"""Alignments: pairs between two ontologies of a project.

An alignment says which thing of one ontology answers to which thing of
another. It is a record, like a block or a proposal: it has an id, it says
who made it and how, and each of its pairs waits for a person's yes or no.
Keeping an alignment changes nothing in either ontology.

The files in this folder:

* ``candidates.py``  finds the pairs to look at, by words
* ``by_letters.py``  finds them by how names are written
* ``judging.py``  asks a model which candidate means the same, one thing at a time
* ``grouped.py``  does it for a large ontology: many things in one request, and only
                the unclear ones
* ``parts.py``  cuts an ontology into parts, to match a large one a part at a time
* ``model.py``  the records: Alignment and Pair; how a pair's confidence is set
* ``store.py``  keeps alignments on disk, one JSON file each
* ``make.py``   checks the pairs that are handed in, keeps them as an alignment,
                and adds further pairs to one that is there
* ``remove.py`` takes pairs out of an alignment, and deletes a whole one
* ``show.py``   writes an alignment as text for a person or a model to read
* ``export.py`` writes an alignment as a file for others: an SSSOM table, or
                the OAEI's RDF Alignment format

Other parts of the program import from here, for example::

    from semantic_agent.alignments import NewPair, keep_alignment

    pair = NewPair(source="http://example.org/cmt#Author",
                   target="http://example.org/conference#Author")
    alignment = keep_alignment(workspace, "cmt", "conference", [pair],
                               method="by hand", created_by="ann")
    print(alignment.id, len(alignment.pairs))
"""

from semantic_agent.alignments.candidates import (
    USUAL_LIMIT,
    Candidates,
    Part,
    candidates_as_text,
    candidates_between,
    match_by_words,
    part_below,
    part_of_a_block,
    the_two_ontologies,
)
from semantic_agent.alignments.make import (
    Added,
    NewPair,
    add_to_alignment,
    keep_alignment,
    pair_in_short,
    sort_of,
)
from semantic_agent.alignments.model import (
    BY_AN_AGENT,
    BY_EQUAL_NAMES,
    BY_HAND,
    BY_WORDS,
    SIGN_OF,
    Alignment,
    AlignmentError,
    Pair,
    Relation,
    confidence_of,
)
from semantic_agent.alignments.remove import (
    Removed,
    delete_alignment,
    remove_from_alignment,
)
from semantic_agent.alignments.show import alignment_as_text, alignment_line
from semantic_agent.alignments.store import AlignmentStore

# The names other parts of the program are meant to import from this package.
__all__ = [
    "BY_AN_AGENT",
    "BY_EQUAL_NAMES",
    "BY_HAND",
    "BY_WORDS",
    "SIGN_OF",
    "USUAL_LIMIT",
    "Added",
    "Alignment",
    "AlignmentError",
    "AlignmentStore",
    "Candidates",
    "NewPair",
    "Pair",
    "Part",
    "Relation",
    "Removed",
    "add_to_alignment",
    "alignment_as_text",
    "alignment_line",
    "candidates_as_text",
    "candidates_between",
    "confidence_of",
    "delete_alignment",
    "keep_alignment",
    "match_by_words",
    "pair_in_short",
    "part_below",
    "part_of_a_block",
    "remove_from_alignment",
    "sort_of",
    "the_two_ontologies",
]
