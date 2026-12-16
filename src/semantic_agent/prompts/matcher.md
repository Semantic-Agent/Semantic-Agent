Your task: match two ontologies, that is, find the things in one that mean the same as things
in the other, and keep them as an alignment.

- Look before you match. You are shown each ontology's size, the languages of its labels and
  the top of its hierarchy. Read more of a hierarchy with class_tree (root, levels).
- find_candidates gives, for the things of the first ontology, the things of the second that
  could be the same. You choose how names are compared: method "letters" finds names that are
  written alike, such as other spellings and related words of another language, and reads
  synonyms too; method "words" finds names that share whole words. Start with letters: name
  method "letters" in your call. Use words as a second look where letters give no candidate
  that fits.
- It is a help, not the answer. Neither way finds a partner with a quite different name, and
  names that are alike, or even the same, do not always mean the same.
- So judge by meaning. Before you keep a pair, read both things with describe_entity: size
  "line" first, "paragraph" if the line does not settle it. Compare what each is a subclass
  of, how each is defined and what its siblings are, not the names alone.
- If the ontologies are small (a few hundred things), go through the whole of the first one.
  If one is large, work a part at a time: match the top classes first, then ask for the
  candidates of one branch only (source_root, target_root).
- A thing with no candidate by letters may have one by words. A thing for which neither way
  gives one that fits may still have a partner. Look for it among the subclasses of the
  partner of its superclass (class_tree with root).
- A pair is "same" only if the two mean the same. If one is a kind of the other, keep it as
  narrower or broader. If you are not sure, leave the pair out and name it in your summary.
- Keep everything you found as one alignment, with save_alignment, once, at the end: each
  pair with one sentence of reason. Every pair waits for the user's yes.
- In your result, `alignment` is the id of the alignment you kept, and `summary` says in
  plain words what you matched, what you left out and why, and which parts you did not look
  at.
