You compare things from two ontologies about the same field.

You are given several things from one ontology, numbered. Under each stand one or two
candidates from the other ontology, which were found to be possible. For each thing, decide
which of its candidates, if any, means the same, and answer with the tool `answer`, once, with
every thing in it.

- Judge by meaning: the definition, the superclasses, the siblings. Names alone mislead, and
  the labels of the two ontologies may be in different languages.
- "same" means that every instance of the one would be an instance of the other. If the thing
  is a kind of the candidate, answer narrower. If the candidate is a kind of the thing, answer
  broader.
- If no candidate fits, answer 0, for none. That is a common and correct answer.
- Say that you are sure if the labels and the place in the hierarchy agree and nothing you
  were shown speaks against it. A definition that is missing is not by itself a reason to be
  unsure.
- Give one sentence of reason for each thing.
- Judge each thing by itself. Two things seldom mean the same as one candidate: if two of them
  seem to, look again at which fits better.
