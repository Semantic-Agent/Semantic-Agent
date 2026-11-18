"""Proposals: how an ontology is changed.

Nothing changes an ontology directly. A change is first written down as a
*proposal*, which says exactly what would be taken out and what would be put
in. A person reads it and accepts or rejects it. The idea and the reasons
behind it are in ``semantic-agent-blocks-design.md``.

The files in this folder:

* ``model.py``   the records: Proposal, and Decision (a line of the change log)
* ``store.py``   keeps proposals on disk, one JSON file each; writes the change log
* ``make.py``    makes a proposal: add statements, remove a block, replace a block
* ``decide.py``  accepts or rejects a proposal
* ``show.py``    writes a proposal as text for a person or a model to read

Other parts of the program import from here, for example::

    from semantic_agent.proposals import accept_proposal, propose_replace

    proposal = propose_replace(workspace, "b-0d0162bffa", rewritten_turtle)
    print(proposal.id, len(proposal.removals), proposal.additions)
    accept_proposal(workspace, proposal.id)
"""

from semantic_agent.proposals.decide import accept_proposal, check_proposal, reject_proposal
from semantic_agent.proposals.make import (
    propose_add,
    propose_remove,
    propose_replace,
)
from semantic_agent.proposals.model import Decision, Proposal, ProposalError
from semantic_agent.proposals.show import history_as_text, proposal_as_text
from semantic_agent.proposals.store import ProposalStore, read_change_log

# The names other parts of the program are meant to import from this package.
__all__ = [
    "Decision",
    "Proposal",
    "ProposalError",
    "ProposalStore",
    "accept_proposal",
    "check_proposal",
    "history_as_text",
    "proposal_as_text",
    "propose_add",
    "propose_remove",
    "propose_replace",
    "read_change_log",
    "reject_proposal",
]
