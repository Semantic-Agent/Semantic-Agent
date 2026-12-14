"""Write an alignment as a file for others: an SSSOM table, or the OAEI's RDF Alignment format.

An alignment is kept in the project as a record of our own (``model.py``).
Other people and other programs read two forms:

* an **SSSOM table** (https://w3id.org/sssom/spec): a text file with a head
  of a few lines, each behind a ``#``, and below it one row for each pair,
  the columns separated by tabs;
* the **RDF Alignment format** of the Alignment API, which the Ontology
  Alignment Evaluation Initiative (OAEI) uses for the alignments a matcher
  hands in and for its reference alignments: an XML file with one ``Cell``
  for each pair.

The ending of the file chooses the form: ``.sssom.tsv`` or ``.tsv`` for the
table, ``.rdf`` or ``.xml`` for the OAEI's.

**Which pairs are written.** Every pair that was not rejected, with its
confidence: that is what the OAEI scores, and what a table for others
should show. ``accepted_only`` writes the accepted pairs alone.
``with_rejected`` keeps the rejected ones in an SSSOM table, marked ``Not``;
the OAEI's form has no such mark, so there it is refused. ``same_only``
leaves the pairs that are narrower or broader out, for a file that is to
hold equivalences alone.

**The SSSOM table** is written in the form the specification calls
canonical, so that two exports of one alignment are the same file:

* no space after ``#``; the lines of the head and the columns in the
  specification's order; a column that would be empty in every row is left out;
* the rows sorted by their cells; the prefixes sorted, and only those in use;
* a confidence with at most three digits after the point;
* a value that every row would repeat (the sort of the things) is written
  once, in the head.

Three things an SSSOM table needs come from the settings, the table
``[alignments]`` (``settings.py``):

* ``license``: the licence of the mappings. Required by the format, and
  only the user can give it: without it the export stops.
* ``base``: the beginning of the address that identifies the mapping set;
  the alignment's id is added. Without it a placeholder is used
  (``PLACEHOLDER_BASE``).

**Short names.** An SSSOM table takes no full IRI: every thing is written
as ``prefix:name``, and the head says what each prefix stands for. The
prefix of an ontology's things is the name the ontology has in the project
(``cmt:Author``). A thing in another namespace takes the prefix its file
declares, or the usual prefix of a well-known vocabulary (``foaf:Person``).
A thing for which none of these gives a prefix stops the export: the
specification asks a writer to refuse, and not to make a prefix up.

**The OAEI's form** is written as the OAEI's own reference files are: the
namespace without ``#`` at its end, ``level`` 0, ``type`` ``??``, and for
each pair the two things, the confidence as ``measure``, and ``=``, ``<`` or
``>`` as ``relation``. ``<`` says that the first thing is the narrower one.
It needs neither a licence nor short names, but it needs the IRI of each
ontology.

How the parts fit together:

* ``form_of``            which form a file's ending names
* ``prepare_export``     everything an export needs, with every refusal:
                         the pairs, the ontologies as they are now, the text
* ``write_export``       puts the text on disk
* ``_as_sssom``, ``_as_oaei``   the two texts
* ``_Prefixes``          the short names

Nothing here asks anybody anything, and no model is used.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Literal
from xml.sax.saxutils import escape, quoteattr

from semantic_agent import __version__
from semantic_agent.alignments.model import (
    BY_A_JUDGMENT,
    BY_A_JUDGMENT_AND_EQUAL_NAMES,
    BY_A_JUDGMENT_NOT_SURE,
    BY_AN_AGENT,
    BY_EQUAL_NAMES,
    BY_HAND,
    SIGN_OF,
    AlignmentError,
)
from semantic_agent.alignments.store import AlignmentStore
from semantic_agent.debug import DETAIL
from semantic_agent.ontology.formats import write_safely
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import best_label

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

    from semantic_agent.alignments.model import Alignment, Pair
    from semantic_agent.ontology import Ontology
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The two forms, and the endings that name each.
Form = Literal["sssom", "oaei"]
ENDINGS: dict[str, Form] = {".sssom.tsv": "sssom", ".tsv": "sssom", ".rdf": "oaei", ".xml": "oaei"}
FORM_IN_WORDS: dict[Form, str] = {
    "sssom": "an SSSOM table",
    "oaei": "the OAEI's RDF Alignment format",
}

# The address that identifies a mapping set when the settings give no
# ``base``: the place other SSSOM tools use for a set that has no address of
# its own. Nothing is to be found there.
PLACEHOLDER_BASE = "https://w3id.org/sssom/mappings/"

# The prefixes the SSSOM specification calls built in: a table may use them
# without saying what they stand for, and no other meaning may be given to
# them. (Its introduction, "IRI prefixes".)
BUILT_IN_PREFIXES = {
    "owl": "http://www.w3.org/2002/07/owl#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "semapv": "https://w3id.org/semapv/vocab/",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "sssom": "https://w3id.org/sssom/",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "linkml": "https://w3id.org/linkml/",
}

# What a pair's relation is called in an SSSOM table. The source is the
# subject of the row. "A skos:broadMatch B" says that B is the broader one,
# so a source that is narrower than its target has a broad match in it.
_PREDICATE = {
    "same": "skos:exactMatch",
    "narrower": "skos:broadMatch",
    "broader": "skos:narrowMatch",
}

# How a pair was found, in the words of the SEMAPV vocabulary, which is
# where an SSSOM table takes its justifications from. A pair that an agent
# stated by itself was found by an agent that chose its own way.
_JUSTIFICATION = {
    BY_HAND: "semapv:ManualMappingCuration",
    BY_AN_AGENT: "semapv:AgentBasedMatching",
    BY_EQUAL_NAMES: "semapv:LexicalMatching",
    # A language model was asked about the pair, and its judgment is kept.
    BY_A_JUDGMENT_AND_EQUAL_NAMES: "semapv:LLMBasedMatching",
    BY_A_JUDGMENT: "semapv:LLMBasedMatching",
    BY_A_JUDGMENT_NOT_SURE: "semapv:LLMBasedMatching",
}
# For a way of finding pairs that this file does not know yet.
_JUSTIFICATION_NOT_KNOWN = "semapv:UnspecifiedMatching"

# The columns of a row, in the order the specification lists them.
_COLUMNS = (
    "subject_id",
    "subject_label",
    "predicate_id",
    "predicate_modifier",
    "object_id",
    "object_label",
    "mapping_justification",
    "reviewer_label",
    "subject_type",
    "object_type",
    "confidence",
    "comment",
)
# Of those, the ones whose value is written once in the head when every
# row has the same (the specification's "condensation").
_WRITTEN_ONCE_IF_THE_SAME = ("subject_type", "object_type")

# The namespace of the Alignment format, as the OAEI's reference files
# write it: without "#" at its end. (The format's own page has it with.)
_OAEI_NAMESPACE = "http://knowledgeweb.semanticweb.org/heterogeneity/alignment"


def form_of(written: str) -> Form:
    """Return the form that the ending of the file ``written`` names.

    Raises:
        AlignmentError: if the ending names neither form. The message says
            which endings there are.
    """

    name = written.lower()
    for ending, form in ENDINGS.items():
        if name.endswith(ending):
            return form
    msg = (
        f"the ending of {written} names no form of an alignment; write .sssom.tsv (or .tsv) "
        "for an SSSOM table, or .rdf (or .xml) for the OAEI's RDF Alignment format"
    )
    raise AlignmentError(msg)


# ---------------------------------------------------------------------------
# What an export is made of
# ---------------------------------------------------------------------------


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Export:
    """An alignment made ready to be written as a file."""

    alignment: Alignment
    form: Form
    text: str  # the whole file
    written: int  # how many pairs the file holds
    left_out: int  # how many pairs of the alignment it does not hold
    # Why, in words: "rejected", "not accepted", "narrower or broader", or
    # two of them with their counts, "1 rejected, 2 narrower or broader".
    why_left_out: str
    # The ontologies that are not as they were when the alignment was made.
    changed: tuple[str, ...]
    # What was done in a way round, each as one sentence: an ontology that
    # states no IRI of its own, and how it was named all the same.
    notes: tuple[str, ...] = ()

    def in_words(self, to: str) -> str:
        """Say what was written, for whoever asked: one line, and a line for each note."""

        pairs = "1 pair" if self.written == 1 else f"{self.written} pairs"
        text = f"Exported {self.alignment.id}: {pairs} to {to}, as {FORM_IN_WORDS[self.form]}"
        if self.left_out:
            text += f"; {self.left_out} left out ({self.why_left_out})"
        for note in self.notes:
            text += "\n" + note
        return text


def prepare_export(
    workspace: Workspace,
    alignment_id: str,
    written: str,
    *,
    accepted_only: bool = False,
    with_rejected: bool = False,
    same_only: bool = False,
) -> Export:
    """Make the alignment ready to be written to the file ``written``, in the form its ending names.

    With ``same_only`` the pairs that are narrower or broader are left
    out: the file then holds equivalences alone.

    Everything that keeps an export from being made is found here, before
    anybody is asked and before anything is written. A refusal is written
    into the debug log with its reason.

    Raises:
        AlignmentError: if there is no such alignment; the ending names no
            form; the options do not go together or leave no pair; an
            ontology is no longer in the project; for an SSSOM table, no
            licence is set or a thing has no short name; for the OAEI's
            form, an ontology that cannot be named by any address.
    """

    try:
        return _prepare(
            workspace,
            alignment_id,
            written,
            accepted_only=accepted_only,
            with_rejected=with_rejected,
            same_only=same_only,
        )
    except AlignmentError as error:
        # A refusal says which rule refused.
        log.debug("not exported: %s", error)
        raise


def _prepare(
    workspace: Workspace,
    alignment_id: str,
    written: str,
    *,
    accepted_only: bool,
    with_rejected: bool,
    same_only: bool,
) -> Export:
    """Do what ``prepare_export`` describes."""

    alignment = AlignmentStore(workspace.alignments_dir).get(alignment_id)
    form = form_of(written)

    # Which pairs.
    if accepted_only and with_rejected:
        msg = "--accepted-only and --with-rejected do not go together: give one of them"
        raise AlignmentError(
            msg, for_a_model="accepted_only and with_rejected do not go together: set one of them"
        )
    if with_rejected and form == "oaei":
        msg = (
            "the OAEI's RDF Alignment format has no mark for a rejected pair, so it cannot keep "
            "them; leave --with-rejected out, or export as an SSSOM table (.sssom.tsv)"
        )
        raise AlignmentError(
            msg,
            for_a_model=(
                "the OAEI's RDF Alignment format has no mark for a rejected pair; leave "
                "with_rejected out, or export as an SSSOM table (.sssom.tsv)"
            ),
        )
    if accepted_only:
        pairs = [pair for pair in alignment.pairs if pair.status == "accepted"]
        why_left_out = "not accepted"
    elif with_rejected:
        pairs = list(alignment.pairs)
        why_left_out = ""
    else:
        pairs = [pair for pair in alignment.pairs if pair.status != "rejected"]
        why_left_out = "rejected"
    if not pairs:
        which = "accepted" if accepted_only else "left after the rejected ones"
        count = len(alignment.pairs)
        msg = f"nothing to write: none of the {count} pair(s) of {alignment.id} is {which}"
        raise AlignmentError(msg)

    # Only the pairs that mean the same, if that is asked for. What is left
    # out for this reason is counted apart from what the lines above left out.
    if same_only:
        of_those = len(pairs)
        pairs = [pair for pair in pairs if pair.relation == "same"]
        not_the_same = of_those - len(pairs)
        if not pairs:
            msg = (
                f"nothing to write: none of the {of_those} pair(s) of {alignment.id} that "
                "would be written means the same; leave --same-only out to write them"
            )
            raise AlignmentError(
                msg,
                for_a_model=(
                    f"nothing to write: none of the {of_those} pair(s) of {alignment.id} "
                    "that would be written means the same; leave same_only out to write them"
                ),
            )
        by_status = len(alignment.pairs) - of_those
        if not_the_same and by_status:
            why_left_out = f"{by_status} {why_left_out}, {not_the_same} narrower or broader"
        elif not_the_same:
            why_left_out = "narrower or broader"

    # The two ontologies as they are now: their IRIs, and the labels and
    # sorts of their things.
    first, first_changed = _as_it_is_now(workspace, alignment, alignment.source)
    second, second_changed = _as_it_is_now(workspace, alignment, alignment.target)
    changed = tuple(
        name
        for name, has_changed in (
            (alignment.source, first_changed),
            (alignment.target, second_changed),
        )
        if has_changed
    )

    notes: tuple[str, ...] = ()
    if form == "sssom":
        text = _as_sssom(workspace, alignment, pairs, first, second)
    else:
        text, notes = _as_oaei(workspace, alignment, pairs, first, second)

    return Export(
        alignment=alignment,
        form=form,
        text=text,
        written=len(pairs),
        left_out=len(alignment.pairs) - len(pairs),
        why_left_out=why_left_out,
        changed=changed,
        notes=notes,
    )


def write_export(export: Export, target: Path, written: str) -> None:
    """Put an export on disk as the file ``target``; ``written`` is how the file was named.

    Raises:
        AlignmentError: if the file cannot be written.
    """

    try:
        # parents=True also creates missing parent folders;
        # exist_ok=True means "no error if the folder is already there".
        target.parent.mkdir(parents=True, exist_ok=True)
        write_safely(target, export.text.encode("utf-8"))
    except OSError as error:
        msg = f"cannot write {written}: {error}"
        log.debug("not exported: %s", msg)
        raise AlignmentError(msg) from error

    left_out = f", {export.left_out} left out ({export.why_left_out})" if export.left_out else ""
    log.debug(
        "exported the alignment %s to %s as %s: %d pair(s)%s",
        export.alignment.id,
        target,
        FORM_IN_WORDS[export.form],
        export.written,
        left_out,
    )


def _as_it_is_now(workspace: Workspace, alignment: Alignment, name: str) -> tuple[Ontology, bool]:
    """Return an ontology of the alignment as it is now, and whether it has changed since.

    Raises:
        AlignmentError: if the project no longer has the ontology: an
            export needs its IRI, and the labels of its things.
    """

    if name not in workspace.config.ontologies:
        msg = (
            f"'{name}' is no longer an ontology of the project, and an export of "
            f"{alignment.id} needs it: for its IRI, and for the labels of its things"
        )
        raise AlignmentError(msg)
    snapshot = workspace.load_snapshot(name)
    then = (
        alignment.source_fingerprint if name == alignment.source else alignment.target_fingerprint
    )
    return snapshot.ontology, snapshot.content_hash != then


# ---------------------------------------------------------------------------
# Short names
# ---------------------------------------------------------------------------


def _namespace_and_name(iri: str) -> tuple[str, str]:
    """Split an IRI after its last ``#`` or ``/``: the namespace, and the name in it.

    Example: ``http://cmt#Author`` gives ``("http://cmt#", "Author")``.
    """

    cut = max(iri.rfind("#"), iri.rfind("/"))
    return iri[: cut + 1], iri[cut + 1 :]


# How the debug log says that a prefix came with an ontology's file: the
# file declares it, or it is the usual prefix of a well-known vocabulary.
_FROM_A_FILE = "declared in the file of"


class _Prefixes:
    """Which prefix stands for which namespace in one export, and the short names made with them.

    The prefixes are found in this order, and a namespace keeps the first
    it is given:

    1. the prefixes the specification calls built in;
    2. for each of the two ontologies, its name in the project, for the
       namespace most of its things lie in;
    3. the prefixes the files of the two ontologies declare, and the usual
       prefixes of well-known vocabularies (``foaf``, ``dcterms``, ``prov``
       and some twenty more), which the library that reads the files knows
       by itself. These are looked up only when a thing has no prefix after
       1 and 2, because they need the files read once more.
    """

    def __init__(self, workspace: Workspace, ontologies: dict[str, Ontology]) -> None:
        self._workspace = workspace
        self._ontologies = ontologies
        self._prefix_of: dict[str, str] = {}  # namespace -> prefix
        self._came_from: dict[str, str] = {}  # prefix -> where it came from, for the debug log
        self._used: set[str] = set()  # the prefixes that a short name was made with
        self._files_were_read = False

        for prefix, namespace in BUILT_IN_PREFIXES.items():
            self._give(namespace, prefix, "built in")
        for name, ontology in ontologies.items():
            namespace = _main_namespace(ontology)
            if namespace:
                self._give(namespace, name, "the ontology's name")

    def _give(self, namespace: str, prefix: str, came_from: str) -> None:
        """Let ``prefix`` stand for ``namespace``, unless either is spoken for already."""

        if namespace in self._prefix_of or prefix in self._came_from:
            return
        self._prefix_of[namespace] = prefix
        self._came_from[prefix] = came_from

    def _read_the_files(self) -> None:
        """Take the prefixes that the files of the two ontologies declare."""

        self._files_were_read = True
        for name in self._ontologies:
            graph, _fingerprint = self._workspace.load_graph(name)
            for prefix, namespace in graph.namespaces():
                if prefix:  # a namespace declared without a prefix gives none
                    self._give(str(namespace), prefix, f"{_FROM_A_FILE} '{name}', or usual")

    def short(self, iri: str, *, look_in_the_files: bool = True) -> str | None:
        """Return ``iri`` as ``prefix:name``, or None if no prefix stands for its namespace.

        With ``look_in_the_files`` set to False, only the built-in prefixes
        and the ontologies' names are tried: the files are not read for it.
        """

        namespace, name = _namespace_and_name(iri)
        if not name:
            return None
        if namespace not in self._prefix_of and look_in_the_files and not self._files_were_read:
            self._read_the_files()
        prefix = self._prefix_of.get(namespace)
        if prefix is None:
            return None
        if not look_in_the_files and self._came_from[prefix].startswith(_FROM_A_FILE):
            return None
        self._used.add(prefix)
        return f"{prefix}:{name}"

    def short_of_a_thing(self, iri: str, ontology: str) -> str:
        """Return the short name of a thing of a pair.

        Raises:
            AlignmentError: if it has none. An SSSOM table takes short
                names only, and a prefix is not made up.
        """

        short = self.short(iri)
        if short is None:
            namespace, _name = _namespace_and_name(iri)
            msg = (
                f"{iri} cannot be written short: no prefix stands for '{namespace}', and an "
                f"SSSOM table takes short names only. Declare a prefix for it in the file of "
                f"'{ontology}', or export in the OAEI's form (.rdf), which writes full IRIs"
            )
            raise AlignmentError(msg)
        return short

    def to_declare(self) -> dict[str, str]:
        """Return the prefixes the head must declare: those in use that are not built in, sorted."""

        namespace_of = {prefix: namespace for namespace, prefix in self._prefix_of.items()}
        return {
            prefix: namespace_of[prefix]
            for prefix in sorted(self._used)
            if prefix not in BUILT_IN_PREFIXES
        }

    def in_words(self) -> str:
        """Say what each prefix in use stands for and where it came from. For the debug log."""

        namespace_of = {prefix: namespace for namespace, prefix in self._prefix_of.items()}
        return ", ".join(
            f"{prefix} = {namespace_of[prefix]} ({self._came_from[prefix]})"
            for prefix in sorted(self._used)
        )


def _main_namespace(ontology: Ontology) -> str:
    """Return the namespace that most of an ontology's things lie in; "" if it has no thing."""

    counted = Counter(
        _namespace_and_name(iri)[0]
        for iri in (*ontology.classes, *ontology.properties, *ontology.individuals)
    )
    if not counted:
        return ""
    # The most frequent; of several that are as frequent, the first by name,
    # so that the answer is the same at every export.
    most = max(counted.values())
    return min(namespace for namespace, count in counted.items() if count == most)


# ---------------------------------------------------------------------------
# The SSSOM table
# ---------------------------------------------------------------------------


def _label_and_type(ontology: Ontology, iri: str) -> tuple[str, str]:
    """Return the label of a thing and its sort in SSSOM's words; "" for what is not known.

    A thing without a label has none here: the last part of its IRI is in
    its short name already. A thing that the ontology no longer has gives
    two empty texts.
    """

    if iri in ontology.classes:
        labels, sort = ontology.classes[iri].labels, "owl class"
    elif iri in ontology.properties:
        record = ontology.properties[iri]
        labels = record.labels
        sort = {
            "object": "owl object property",
            "data": "owl data property",
            "annotation": "owl annotation property",
        }.get(record.kind, "rdf property")  # the ontology does not say which kind it is
    elif iri in ontology.individuals:
        labels, sort = ontology.individuals[iri].labels, "owl named individual"
    else:
        return "", ""
    return (best_label(iri, labels, "en") if labels else ""), sort


def _number(value: float) -> str:
    """Write a confidence with at most three digits after the point: 1, 0.5, 0.667.

    The specification asks for it so, with a half rounded up.
    """

    rounded = Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    text = format(rounded, "f").rstrip("0").rstrip(".")
    return text or "0"


def _cell(value: str) -> str:
    """Write one cell of a row. A value with a tab, a line break or a quote in it is quoted."""

    if any(sign in value for sign in ('"', "\t", "\n", "\r")):
        return '"' + value.replace('"', '""') + '"'
    return value


# What a line of the head must not look like if it is to stand without
# quotes: YAML would read it as a number, a truth value, nothing, or a date.
_READ_AS_SOMETHING_ELSE = re.compile(
    r"(?i)(true|false|yes|no|on|off|null|~|[-+]?(\.\d+|\d[\d_]*(\.\d*)?)(e[-+]?\d+)?|"
    r"0x[0-9a-f]+|0o[0-7]+|[-+]?\.(inf|nan)|\d{4}-\d\d-\d\d.*)"
)


def _head_value(value: str) -> str:
    """Write a text as a value in the head, which is YAML.

    Without quotes where YAML reads it back as the same text ("plain
    style"), and in double quotes otherwise, as the specification asks.
    """

    plain = (
        value != ""
        and value == value.strip()
        and "\n" not in value
        and "\t" not in value
        and ": " not in value
        and " #" not in value
        and not value.endswith(":")
        and value[0] not in "-?:,[]{}#&*!|>'\"%@`"
        and not _READ_AS_SOMETHING_ELSE.fullmatch(value)
    )
    if plain:
        return value
    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _described(
    workspace: Workspace, alignment: Alignment, first: Ontology, second: Ontology
) -> str:
    """Write the description of the mapping set: the two ontologies, the day, the id, the note."""

    def named(name: str, ontology: Ontology) -> str:
        iri = workspace.iri_of(name, ontology)
        return f"{name} ({iri})" if iri else name

    text = (
        f"{named(alignment.source, first)} and {named(alignment.target, second)}, kept on "
        f"{alignment.created_at.date().isoformat()} as alignment {alignment.id}"
    )
    # An alignment of a part says so: it is not one of the two whole ontologies.
    for name, ontology, root, part in (
        (alignment.source, first, alignment.source_root, alignment.part_of("source")),
        (alignment.target, second, alignment.target_root, alignment.part_of("target")),
    ):
        if root:
            text += f"; of {name} only {name_in(ontology, root)} and its descendants"
        elif part:
            text += f"; of {name} only {part}"
    if alignment.note:
        text += f". Note: {alignment.note}"
    return text


def _as_sssom(
    workspace: Workspace,
    alignment: Alignment,
    pairs: list[Pair],
    first: Ontology,
    second: Ontology,
) -> str:
    """Write the pairs as an SSSOM table, in the specification's canonical form.

    Raises:
        AlignmentError: if no licence is set, or a thing has no short name.
    """

    about = workspace.settings.alignments
    if about.license is None:
        example = "https://creativecommons.org/licenses/by/4.0/"
        raise AlignmentError(
            "an SSSOM table must name the licence of your mappings, and none is set. Write "
            f'its address into the settings: [alignments] license = "{example}" (or the '
            "address of another licence), or give it for this export with --license ADDRESS",
            for_a_model=(
                "an SSSOM table must name the licence of the user's mappings, and none is "
                "set. Only the user can set it: the table [alignments] of the settings, line "
                "license. The OAEI's form (.rdf) needs none"
            ),
        )

    prefixes = _Prefixes(workspace, {alignment.source: first, alignment.target: second})

    # One row for each pair: a value for every column, "" where there is none.
    rows = []
    for pair in pairs:
        subject_label, subject_type = _label_and_type(first, pair.source)
        object_label, object_type = _label_and_type(second, pair.target)
        rows.append(
            {
                "subject_id": prefixes.short_of_a_thing(pair.source, alignment.source),
                "subject_label": subject_label,
                "predicate_id": _PREDICATE[pair.relation],
                "predicate_modifier": "Not" if pair.status == "rejected" else "",
                "object_id": prefixes.short_of_a_thing(pair.target, alignment.target),
                "object_label": object_label,
                "mapping_justification": _JUSTIFICATION.get(
                    pair.found_by, _JUSTIFICATION_NOT_KNOWN
                ),
                "reviewer_label": pair.decided_by if pair.status != "proposed" else "",
                "subject_type": subject_type,
                "object_type": object_type,
                "confidence": _number(pair.confidence),
                "comment": pair.reason,
            }
        )

    # A value that every row repeats is written once, in the head.
    written_once = {}
    for column in _WRITTEN_ONCE_IF_THE_SAME:
        values = {row[column] for row in rows}
        if len(values) == 1 and "" not in values:
            written_once[column] = values.pop()
            for row in rows:
                row[column] = ""

    # The ontologies' own IRIs, where they can be written short. They are
    # optional in a table, so the files are not read once more for them:
    # an ontology's IRI seldom lies in a namespace (``http://cmt``, where
    # the things are ``http://cmt#Author``).
    # The address each ontology is named by, if it has one: what the
    # manifest says, or what its file states (see ``Workspace.iri_of``).
    first_iri = workspace.iri_of(alignment.source, first)
    second_iri = workspace.iri_of(alignment.target, second)
    subject_source = prefixes.short(first_iri, look_in_the_files=False) if first_iri else None
    object_source = prefixes.short(second_iri, look_in_the_files=False) if second_iri else None

    # The head, in the specification's order. (The prefixes come first, but
    # which are in use is only known now that every short name is made.)
    head = ["curie_map:"]
    head += [
        f"  {prefix}: {_head_value(namespace)}"
        for prefix, namespace in prefixes.to_declare().items()
    ]
    head.append(f"mapping_set_id: {(about.base or PLACEHOLDER_BASE) + alignment.id}")
    head.append(
        f"mapping_set_description: {_head_value(_described(workspace, alignment, first, second))}"
    )
    head.append(f"license: {_head_value(about.license)}")
    if "subject_type" in written_once:
        head.append(f"subject_type: {written_once['subject_type']}")
    if subject_source is not None:
        head.append(f"subject_source: {_head_value(subject_source)}")
    if "object_type" in written_once:
        head.append(f"object_type: {written_once['object_type']}")
    if object_source is not None:
        head.append(f"object_source: {_head_value(object_source)}")
    head.append("mapping_tool: semantic-agent")
    head.append(f"mapping_tool_version: {_head_value(__version__)}")
    # (A date is written as it is: YAML reads it as a date, which it is.)
    head.append(f"mapping_date: {alignment.created_at.date().isoformat()}")

    log.log(DETAIL, "prefixes: %s", prefixes.in_words())

    # The table: the columns that have a value in some row, the rows sorted.
    columns = [column for column in _COLUMNS if any(row[column] for row in rows)]
    rows.sort(key=lambda row: tuple(row[column] for column in _COLUMNS))
    lines = [f"#{line}" for line in head]
    lines.append("\t".join(columns))
    lines += ["\t".join(_cell(row[column]) for column in columns) for row in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# The OAEI's form
# ---------------------------------------------------------------------------


def _named_in_the_oaei_form(workspace: Workspace, name: str, ontology: Ontology) -> tuple[str, str]:
    """Return the address that names an ontology in the OAEI's form, and a note on a way round.

    The form names each ontology by an address. The first of these that
    there is:

    1. the line ``iri`` of the ontology's table in the manifest;
    2. what its file states: its owl:Ontology, or else its one SKOS concept
       scheme;
    3. the beginning that most of the addresses of its things share. Then
       the note says so: nothing in the file names the ontology, and the
       reader of the export should know where the address came from.

    Raises:
        AlignmentError: if none of the three gives an address: the
            ontology states none, and has no thing to take one from.
    """

    iri = workspace.iri_of(name, ontology)
    if iri:
        return iri, ""

    namespace = _main_namespace(ontology)
    if not namespace:
        msg = (
            f"'{name}' states no IRI of its own and has no class, property or individual to "
            "take one from, and the OAEI's RDF Alignment format names each ontology by an "
            f"address. Say it in the manifest, with the line 'iri' under [ontologies.{name}], "
            "or export as an SSSOM table (.sssom.tsv)"
        )
        raise AlignmentError(msg)
    note = (
        f"'{name}' states no IRI of its own: in the file it is named by the beginning that "
        f"most of the addresses of its things share, {namespace}. The line 'iri' under "
        f"[ontologies.{name}] in the manifest names it otherwise"
    )
    # A way round: out of the ordinary, so it is in the less detailed log too.
    log.debug(
        "'%s' states no IRI of its own; named in the export by the beginning that most of "
        "its things share, %s",
        name,
        namespace,
    )
    return namespace, note


def _as_oaei(
    workspace: Workspace,
    alignment: Alignment,
    pairs: list[Pair],
    first: Ontology,
    second: Ontology,
) -> tuple[str, tuple[str, ...]]:
    """Write the pairs in the RDF Alignment format, as the OAEI's reference files are written.

    Returns the text of the file, and what was done in a way round, as
    sentences. The pairs stand in the order the alignment has them. No path
    of this machine is written: an ontology is named by an address (see
    ``_named_in_the_oaei_form``).

    Raises:
        AlignmentError: if an ontology cannot be named by any address.
    """

    first_iri, first_note = _named_in_the_oaei_form(workspace, alignment.source, first)
    second_iri, second_note = _named_in_the_oaei_form(workspace, alignment.target, second)
    notes = tuple(note for note in (first_note, second_note) if note)

    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<rdf:RDF xmlns="{_OAEI_NAMESPACE}"',
        '         xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"',
        '         xmlns:xsd="http://www.w3.org/2001/XMLSchema#">',
        "<Alignment>",
        "  <xml>yes</xml>",
        # Level 0: the things matched are named by their IRIs.
        "  <level>0</level>",
        # "??": a thing may be matched to none or to one; nothing is promised.
        "  <type>??</type>",
    ]
    for tag, iri in (("onto1", first_iri), ("onto2", second_iri)):
        lines += [
            f"  <{tag}>",
            f"    <Ontology rdf:about={quoteattr(iri)}>",
            f"      <location>{escape(iri)}</location>",
            "    </Ontology>",
            f"  </{tag}>",
        ]
    for pair in pairs:
        lines += [
            "  <map>",
            "    <Cell>",
            f"      <entity1 rdf:resource={quoteattr(pair.source)}/>",
            f"      <entity2 rdf:resource={quoteattr(pair.target)}/>",
            f'      <measure rdf:datatype="xsd:float">{float(pair.confidence)}</measure>',
            # ("<" and ">" are written as &lt; and &gt;, as XML asks.)
            f"      <relation>{escape(SIGN_OF[pair.relation])}</relation>",
            "    </Cell>",
            "  </map>",
        ]
    lines += ["</Alignment>", "</rdf:RDF>"]
    return "\n".join(lines) + "\n", notes
