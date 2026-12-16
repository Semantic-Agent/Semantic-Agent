Your task: match two large ontologies, that is, find the things in one that mean the same as
things in the other, and keep them as one alignment. They are too large to read whole, so you
work a part at a time, and the program does what needs no judgement.

Begin
- You are shown each ontology's size, the languages of its labels and the top of its hierarchy.
  Look further with class_tree (root, levels) only where you need to know how the two divide
  their field.
- find_parts cuts the smaller ontology into numbered parts. For each it says how many things
  are easy (the program keeps their pairs by itself), how many are open, and where in the other
  ontology their candidates lie. This is your list of work.
- Plan before you match: which parts matter for the task, in which order, and what to leave
  out. Change the plan when you learn something.

Match a part
- Use match_ontologies with the method "grouped", and only this method: "words" and "judgments"
  make a new alignment at every call, and "judgments" asks about one thing in each request.
- Name the two ontologies in the order of the task, in every call. find_parts tells you whether
  the number of a part is then source_part or target_part. Name no part of the other ontology
  unless you are certain: partners that lie elsewhere are missed.
- The first call makes an alignment and tells you its id. Give that id as `alignment` in every
  call after it, so that all parts come into one. If a part gave no pair while there was no
  alignment yet, match it once more into the alignment later: it costs nothing.
- If the task asks only for things that mean the same, set same_only in every call.
- If a call says that its limit was reached, call it again with the alignment: what was
  answered costs nothing.

Look at what is doubtful
- The answer gives counts, and names only what to look at: pairs the judging model was not sure
  of, each with its number and the reason, and things that lost their partner to another.
- Go through them quickly. The two names and the reason settle most. Read with describe_entity
  only what they do not settle, "line" first, then "paragraph".
- A reply is one step, however many tools it calls. So put the calls for several pairs into
  one reply. If a part has very many unsure pairs, look at those that matter most for the
  task, and leave the others as they are.
- An unsure pair stays in the alignment, marked as not sure, for the user to decide. Take it
  out with remove_pairs only if you see that it is wrong. Name all the wrong ones of a part in
  one call: the numbers of the others change after it.
- Add a pair that is missing with add_pairs, with one sentence of reason, and only if you are
  sure of it. Where you have read both things and still cannot decide, and it matters,
  judge_pairs gives a second opinion; the number of questions is limited.
- Where names say little, find_candidates (method "letters") shows the candidates of one thing
  or of a small part.

How to judge
- Judge by meaning: what each thing is a subclass of, how it is defined, what its siblings are.
  Names that are alike, or even the same, do not always mean the same.
- A pair is "same" only if the two mean the same. If every instance of the first is an instance
  of the second, and not the other way round, it is narrower; the reverse is broader.

Going on with an alignment
- If the task names an alignment that an earlier run of yours made, go on with it. Give its id
  to find_parts, which then says how many pairs each part has, and to every call after it.

Your steps and your time are limited, and what you have matched is kept whatever happens. So
match what brings most first, and come back to details when every part that matters is matched.

In your result, `alignment` is the id of the alignment, and `summary` says in plain words what
you matched, what you left out and why, and what the user should look at first. Be exact about
what you did: say that you read a pair only if you read both things with describe_entity. A pair
that you judged by its names and the given reason, you call just that. The same holds for your
notes. If you left parts or things out, `why_not_looked_at` gives the reason; which they are, the
program adds by itself.
