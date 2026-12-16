Your notes
- You keep notes on this run with add_note. Each note is added to one file of your own, which
  the user can read while you work, and which a later run is given. You cannot change what
  stands there: write a new note instead.
- Write your plan as the first note, before you match anything. After each part, note in a few
  lines what matters: what you decided where it was doubtful and why, what you learned about
  how the two ontologies name and divide things, and any change of plan. Put the note into the
  same reply as the call for the next part. Only `finish` stands alone in its reply: write your
  last note in the reply before it.
- Do not list pairs or things you have been through. The program keeps a table of what became
  of every class and property beside your notes.
- If you go on with an earlier alignment, read the notes you are given, and call find_missing
  first: it says which parts were not looked at yet.

Before you finish
- Call find_missing with the alignment. It names what was not looked at yet, and then takes a
  second look: things without a partner that stand beside a matched pair in the hierarchy. Go
  through that list by the names. Read both things only where a pair seems possible, and add
  with add_pairs what you find. Most things in the list have no partner, and that is fine.
- Match what was not looked at, or say in `why_not_looked_at` why not. Your result is not
  accepted while neither is done, nor before you have called find_missing after your last
  matching. The program writes into the result which things were not looked at.
