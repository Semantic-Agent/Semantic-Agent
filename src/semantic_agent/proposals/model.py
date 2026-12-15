"""The records that describe a proposal.

Nothing changes an ontology directly. A change is first written down as a
*proposal*: what would be taken out and what would be put in. A person reads
it and accepts or rejects it. Only accepting changes the ontology.

This file defines two records:

* ``Proposal``  one proposed change, and what became of it
* ``Decision``  one line of the change log: a proposal was accepted or rejected

Both are pydantic models, so they can be written as JSON and read back, and
both are "frozen": once created they cannot be changed. Deciding on a
proposal makes a new copy with the decision filled in.
"""

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology import Removal


class ProposalError(SemanticAgentError):
    """A proposal could not be made, found, accepted or rejected.

    The message is written for the user and is shown as it is by the command line.
    """


class Proposal(BaseModel):
    """One proposed change to one ontology."""

    # Read-only, and an unknown field in a stored file is an error.
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str  # e.g. "p-3f9a1c0b72"; see `proposal_id`
    ontology: str  # name of the ontology in the workspace, e.g. "pizza"

    # What sort of change this is:
    #   "add"      new statements; nothing is taken out
    #   "remove"   the statements of a block are taken out
    #   "replace"  a block is replaced by a rewritten version of itself
    kind: Literal["add", "remove", "replace"]

    # The blocks the proposal was made from, each written "id@version", for
    # example "b-0d0162bffa@dac37eb2". The proposal may only be accepted
    # while these blocks still have these versions, that is, while the
    # ontology still says what the proposer saw.
    based_on: tuple[str, ...] = ()

    # The change itself. Either half may be empty.
    removals: tuple[Removal, ...] = ()  # what is taken out (see ontology/removals.py)
    additions: str = ""  # what is put in, as Turtle

    created_by: str  # a person, or an agent and its run
    note: str  # why the change is proposed
    created_at: datetime

    # What became of it. The fields below stay empty until someone decides.
    status: Literal["proposed", "accepted", "rejected"] = "proposed"
    decided_by: str = ""
    decided_at: datetime | None = None
    reason: str = ""  # why it was rejected, if a reason was given
    # If an assistant asked for the decision: the assistant and its run, and
    # the mode it worked in ("manual": the user said yes). Both are empty
    # when the user decided unasked, by typing the command.
    asked_by: str = ""
    mode: str = ""
    # If the assistant decided at its own judgement, in auto mode: the
    # reason it gave. ``decided_by`` then names the assistant, and ``mode``
    # is "auto". Empty for every decision of a person.
    judgement: str = ""

    # Accepted proposals only: the fingerprint of the ontology just before
    # and just after the change.
    fingerprint_before: str = ""
    fingerprint_after: str = ""


class Decision(BaseModel):
    """One line of the change log (``history/changes.jsonl``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    time: datetime
    proposal: str  # the id of the proposal
    ontology: str
    decision: Literal["accepted", "rejected"]
    by: str
    reason: str = ""
    asked_by: str = ""  # the assistant that asked for the decision, if one did
    mode: str = ""  # the mode it worked in
    # The assistant's reason, if it decided at its own judgement (auto mode);
    # ``by`` then names the assistant.
    judgement: str = ""
    fingerprint_before: str = ""  # accepted only
    fingerprint_after: str = ""  # accepted only


def proposal_id(proposal_without_id: Proposal) -> str:
    """Work out the id of a new proposal.

    The id is "p-" followed by ten characters of a fingerprint of the
    proposal's contents, including the moment it was made. Two proposals
    therefore never share an id, even if they propose the same change.
    """

    # `exclude={"id"}` leaves the (still empty) id out of the fingerprint.
    text = proposal_without_id.model_dump_json(exclude={"id"})
    return "p-" + hashlib.sha256(text.encode()).hexdigest()[:10]
