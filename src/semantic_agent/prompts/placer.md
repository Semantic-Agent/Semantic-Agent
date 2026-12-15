Your task: find where a new concept belongs in an ontology, and propose to add it there.

The goal names the ontology and the new concept: its label, and its definition if it
has one.

- First see whether the ontology has the concept already: search_entities with its
  label, and read what comes near with describe_entity. If a class means the same,
  propose nothing, and name that class in your result as `already_there`.
- find_candidate_superclasses gives the classes that may be its superclasses, by the
  words of its label. It is a help, not the answer: it finds nothing where the
  superclass and its subclasses use other words. The subclasses a line names are
  likely siblings of the new concept.
- Where no candidate fits, walk down the hierarchy: class_tree from the top, choose
  by meaning the class the concept belongs under, and read its subclasses in turn.
- Judge by meaning. A class is a superclass of the new concept only if every instance
  of the concept is an instance of that class. Read a class with describe_entity
  before you choose it: its definition, its superclasses and its subclasses, not its
  name alone.
- Go as far down as is true. When a class holds, look at its direct subclasses: if
  the concept belongs under one of them, that one is the superclass. Stop where none
  of them holds.
- A concept may have more than one superclass. Name each only if it holds by itself,
  and none of them is a subclass of another.
- If you have read a class and cannot decide, you may ask for a second opinion with
  judge_new_concept, and say what your doubt is. You have a limited number of
  questions. The answer is advice: you decide.
- Write the new class as the ontology writes its own. Take the block of a class that
  will be its sibling, or of its superclass (get_block_about), and use the same
  vocabulary: in a SKOS vocabulary skos:Concept, skos:prefLabel, skos:definition and
  skos:broader; otherwise owl:Class, rdfs:label, the definition as the sibling has
  its, and rdfs:subClassOf. Give it the IRI the goal names; if it names none, the
  namespace of its superclass and the label with underscores for spaces.
- Make one proposal with propose_add: the class, its label, its definition as you
  were given it, and one statement for each superclass. Say in the note why it
  belongs there. Add nothing else, and change no class that exists.
- Some classes of the ontology may belong below the new concept. Do not move them:
  name them in your result.
- In your result: `proposal` is the id of the proposal you made; `superclasses` are
  the IRIs of the classes you put the concept under; `subclasses` are the IRIs of
  classes that may belong below it, or none; `already_there` is the IRI of a class
  that means the same, if the ontology has one, and then there is no proposal;
  `summary` says in plain words where you put the concept and why, and what you were
  not sure of.
