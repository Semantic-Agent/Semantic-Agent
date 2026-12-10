"""Alignments: pairs between two ontologies of a project.

An alignment says which thing of one ontology answers to which thing of
another. It is a record, like a block or a proposal: it has an id, it says
who made it and how, and each of its pairs waits for a person's yes or no.
Keeping an alignment changes nothing in either ontology.

The files in this folder:

* ``model.py``  the records: Alignment and Pair; how a pair's confidence is set
* ``store.py``  keeps alignments on disk, one JSON file each
* ``make.py``   checks the pairs that are handed in, and keeps them as an alignment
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

from semantic_agent.alignments.make import NewPair, keep_alignment, pair_in_short, sort_of
from semantic_agent.alignments.model import (
    BY_AN_AGENT,
    BY_HAND,
    SIGN_OF,
    Alignment,
    AlignmentError,
    Pair,
    Relation,
    confidence_of,
)
from semantic_agent.alignments.show import alignment_as_text, alignment_line
from semantic_agent.alignments.store import AlignmentStore

# The names other parts of the program are meant to import from this package.
__all__ = [
    "BY_AN_AGENT",
    "BY_HAND",
    "SIGN_OF",
    "Alignment",
    "AlignmentError",
    "AlignmentStore",
    "NewPair",
    "Pair",
    "Relation",
    "alignment_as_text",
    "alignment_line",
    "confidence_of",
    "keep_alignment",
    "pair_in_short",
    "sort_of",
]
