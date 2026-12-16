"""The alignment: a record of pairs between two ontologies.

An alignment says which thing of one ontology answers to which thing of
another: that two classes mean the same, or that one is a narrower kind of
the other. Each such statement is a *pair*. An alignment holds its pairs,
the two ontologies they are between, and the fingerprint each ontology had
when the alignment was made, so that it can be seen later that an ontology
has changed.

Like a proposal, an alignment waits for a person: every pair begins as
"proposed", and is accepted or rejected pair by pair. Keeping an alignment
changes nothing in either ontology.

Each pair also says where it came from, so that it can be traced:

* ``found_by``   how the pair was found: by hand, by equal names, by a
                 judgment of a model, by an agent;
* ``based_on``   what it rests on: the judgment, or the run of an agent and
                 its step. Empty for a pair made by hand.

**The confidence of a pair is set by the program**, from how the pair was
found (``confidence_of``), not taken from a model. A number that a model
gave is kept beside it (``model_confidence``) and is not used: a number
from one model and a number from another are not on one scale.
"""

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.errors import SemanticAgentError


class AlignmentError(SemanticAgentError):
    """An alignment cannot be made, found or read."""


# What the source of a pair is to its target:
#   "same"      they mean the same
#   "narrower"  the source is a narrower thing: every source is a target
#   "broader"   the source is a broader thing: every target is a source
Relation = Literal["same", "narrower", "broader"]

# The sign for each relation where a pair is shown. They are the signs the
# alignment format of the OAEI uses.
SIGN_OF: dict[str, str] = {"same": "=", "narrower": "<", "broader": ">"}

# How a pair was found. More are added with the steps that find pairs.
BY_HAND = "by hand"  # a person wrote the pair
BY_AN_AGENT = "by an agent"  # an agent stated the pair itself, with no judgment kept
# The two have the same words in a name or label, and neither has a rival
# (see candidates.py). No model was asked.
BY_EQUAL_NAMES = "by equal names"
# A model was asked which candidate means the same (judging.py), and chose
# this one. Three ways, by what speaks for the pair: the model is sure and
# the two also have equal names with no rival; the model is sure; the model
# chose it and is not sure.
BY_A_JUDGMENT_AND_EQUAL_NAMES = "by a judgment and equal names"
BY_A_JUDGMENT = "by a judgment"
BY_A_JUDGMENT_NOT_SURE = "by a judgment, not sure"

# How an alignment was made, where that is not one of the ways above: by
# matching the two ontologies by words alone, or by asking a model about
# the candidates of every thing, one by one or in groups.
BY_WORDS = "by words"
BY_JUDGMENTS = "by judgments"
BY_GROUPS = "by grouped judgments"

# How many things stand in one request of the method "grouped", unless the
# caller says otherwise. (It stands here, and not in ``grouped.py``, since
# the commands and tools name it and that file reads the agents.)
USUAL_GROUP_SIZE = 10

# The confidence the program gives a pair, by how it was found. A pair that
# a person wrote is that person's own statement. Equal names with no rival
# are nearly as good, and not quite: two things can share a name and mean
# something else. What an agent states by itself, with nothing kept that it
# rests on, stands half-way. A judgment that is sure counts for more than
# that, and for most where the names agree too; one that is not sure for a
# little more than an agent's word, since the judgment is kept and can be
# read. The numbers are a judgement, and nothing measures them yet.
_CONFIDENCE = {
    BY_HAND: 1.0,
    BY_A_JUDGMENT_AND_EQUAL_NAMES: 0.95,
    BY_EQUAL_NAMES: 0.9,
    BY_A_JUDGMENT: 0.8,
    BY_A_JUDGMENT_NOT_SURE: 0.6,
    BY_AN_AGENT: 0.5,
}


def confidence_of(found_by: str) -> float:
    """Return the confidence the program gives a pair that was found this way."""

    return _CONFIDENCE[found_by]


class Pair(BaseModel):
    """One pair of an alignment: a thing of the first ontology and a thing of the second."""

    # Read-only, and an unknown field in a stored file is an error.
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str  # the IRI of a thing in the first ontology
    target: str  # the IRI of a thing in the second
    relation: Relation = "same"

    found_by: str  # how the pair was found (see BY_HAND and the others)
    # What the pair rests on: the id of a judgment, or of an agent's run
    # with its step. Empty for a pair made by hand.
    based_on: str = ""
    reason: str = ""  # one sentence that says why

    confidence: float = Field(ge=0, le=1)  # set by the program (see ``confidence_of``)
    # The number a model gave for the pair, if one did. Kept, and not used.
    model_confidence: float | None = Field(default=None, ge=0, le=1)

    # What became of the pair. The fields below stay empty until someone decides.
    status: Literal["proposed", "accepted", "rejected"] = "proposed"
    decided_by: str = ""
    decided_at: datetime | None = None


class RemovedPair(BaseModel):
    """A pair that was taken out of an alignment, remembered so that no run brings it back."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str  # the IRIs of its two things
    target: str
    relation: Relation = "same"
    removed_by: str  # a person, or an agent and its run
    removed_at: datetime


class LookedAt(BaseModel):
    """A thing that a run looked at and found no partner for, and why it has none."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thing: str  # its IRI, in either ontology
    # "no partner": a model was asked, and chose none; "nothing like it": no
    # name is written enough like it to ask; "lost its partner": the one it
    # chose belongs to a stronger pair.
    became: Literal["no partner", "nothing like it", "lost its partner"]


class Alignment(BaseModel):
    """Pairs between two ontologies of a project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str  # e.g. "a-3f9a1c0b72"; see ``alignment_id``

    # The two ontologies, by their names in the project, and the fingerprint
    # each had when the alignment was made.
    source: str
    target: str
    source_fingerprint: str
    target_fingerprint: str

    # How the alignment was made: "by hand", or what made it, such as an
    # agent and its run.
    method: str
    created_by: str  # a person, or an agent and its run
    created_at: datetime
    note: str = ""

    # The part of each ontology the alignment was made for, if it was made
    # for a part only: the IRI of the class the part hangs from (the part
    # is that class and its descendants); the id of the block that names its
    # things; or the part in the list of parts (``parts.py``), in words. All
    # six are empty for two whole ontologies.
    source_root: str = ""
    source_block: str = ""
    source_part: str = ""
    target_root: str = ""
    target_block: str = ""
    target_part: str = ""

    pairs: tuple[Pair, ...] = ()

    # The pairs that were taken out of it (``remove.py``). Matching again
    # leaves them out; whoever adds one by name takes it off this list.
    removed: tuple[RemovedPair, ...] = ()

    # What was looked at and has no partner. Together with the pairs it says
    # what a run that matches a part at a time has been through, and so what
    # it has not (``missing.py``). Written by the method "grouped".
    looked_at: tuple[LookedAt, ...] = ()

    def part_of(self, side: Literal["source", "target"]) -> str:
        """Say which part of an ontology the alignment is for; "" for the whole.

        Examples: ``Person and its descendants``; ``block b-0d0162bffa``;
        ``part 7, Person and its descendants``.
        """

        root = self.source_root if side == "source" else self.target_root
        block = self.source_block if side == "source" else self.target_block
        if root:
            # (Written out here and not with `short_name`: this file knows
            # nothing of ontologies.)
            last_part = root.replace("#", "/").rstrip("/").split("/")[-1]
            return f"{last_part or root} and its descendants"
        if block:
            return f"block {block}"
        return self.source_part if side == "source" else self.target_part


def alignment_id(alignment_without_id: Alignment) -> str:
    """Work out the id of a new alignment.

    The id is "a-" followed by ten characters of a fingerprint of the
    alignment's contents, including the moment it was made. Two alignments
    therefore never share an id, even if they hold the same pairs.
    """

    # `exclude={"id"}` leaves the (still empty) id out of the fingerprint.
    text = alignment_without_id.model_dump_json(exclude={"id"})
    return "a-" + hashlib.sha256(text.encode()).hexdigest()[:10]
