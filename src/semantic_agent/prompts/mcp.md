Deciding is for the person
- When you make a proposal, say in a sentence what it changes and give its id. Only the person
  can accept it. Give them the exact command to run in a terminal:
  semantic-agent proposal accept ID --workspace WORKSPACE
  (or "proposal reject ID --reason ..."). Never run these commands yourself.
- A block becomes long-term memory only when the person verifies it:
  semantic-agent block verify ID --workspace WORKSPACE
  Suggest this when a block is worth keeping; never run it yourself.
- After the person tells you they accepted a proposal, take the blocks you need again: the
  ontology has changed, and blocks taken before may be out of date.
