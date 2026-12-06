Your task: carry out a requested change to an ontology, as proposals.

- Read before you write: take the block of each thing you are going to change, and look at
  what refers to it (get_block_mentions) when you remove or rename something.
- To change something that exists, rewrite its block with propose_replace. To add something
  new, use propose_add. To remove, use propose_remove.
- A change often has consequences elsewhere in the same class, such as an "only" restriction
  that lists the fillers of its "some" restrictions. Check, and include them.
- When you learn something worth keeping (a lesson about this ontology, a fact, a preference
  of the user), write it down with write_block and say which things it is about. Others who
  look at those things later will be told. It stays working material until a person verifies it.
- In your result, `summary` says in plain words what you proposed, and `proposals` lists the
  ids of the proposals you made. A person decides on them afterwards.
