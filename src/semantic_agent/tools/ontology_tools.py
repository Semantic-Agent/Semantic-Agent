"""Tools for looking at an ontology, for writing one out as a file, and for taking one in.

* ``list_ontologies``   which ontologies the workspace has
* ``search_entities``   find classes, properties and individuals by name
* ``describe_entity``   everything the records say about one thing
* ``class_tree``        the class hierarchy, or a part of it, as an indented tree
* ``class_schema``      the JSON Schema of the Python class built for a class
* ``inspect_ontology``  one ontology whole: a summary, then everything in it
* ``export_ontology``   one ontology, with its accepted changes, as one file
* ``add_ontology``      take an ontology file of the user's into the project

The first six only read. They work on the records (``ontology/records.py``);
no endpoint has to be running.

``export_ontology`` writes a file where it is told to, which may be anywhere
on this machine: that reaches outside the project, so its effect is
"outside". For a model it is run only after the user's yes in a chat, and
not at all where nobody can be asked (see ``levels.py``). The user is shown
the file with its full path. What makes an export impossible (a file that
is there and is not to be replaced, a file of an ontology, an ending that
names no format) is found before the user is asked.

``add_ontology`` reads a file from anywhere on this machine and copies it
into the project: it reaches outside the project too, and is asked for in
the same way. The file is only read. A file that is no ontology, and a name
that is taken, are found before the user is asked.

``inspect_ontology`` writes the text that ``semantic-agent inspect`` shows;
``export_ontology`` and ``add_ontology`` do the work of ``semantic-agent
export`` and ``semantic-agent add``. Each command runs its tool and prints
what it gives (``run_tool`` in ``cli_common.py``), so a command and its
tool cannot come to differ.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.blocks import BlockStore, written_about
from semantic_agent.ontology import (
    ClassRecord,
    IndividualRecord,
    Ontology,
    OntologyError,
    PropertyRecord,
    export_ontology,
)
from semantic_agent.ontology.formats import rdflib_format_of
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.records import short_name
from semantic_agent.ontology.tree import class_tree, classes_standing_alone
from semantic_agent.state import add_ontology, name_to_add_as, shown_path
from semantic_agent.tools.registry import (
    Arguments,
    Question,
    Tool,
    ToolContext,
    ToolError,
    the_file,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology import Expression
    from semantic_agent.workspace import Workspace

# A record of any of the three sorts of named thing.
Record = ClassRecord | PropertyRecord | IndividualRecord


# ---------------------------------------------------------------------------
# Helpers shared by the tools in this folder
# ---------------------------------------------------------------------------


def find_one_thing(context: ToolContext, ontology: Ontology, text: str, ontology_name: str) -> str:
    """Return the IRI of the one thing that ``text`` names.

    ``text`` may be an IRI, the last part of an IRI, or a label.

    Raises:
        ToolError: if nothing, or more than one thing, is called that.
    """

    matches = ontology.find_iris(text)
    if not matches:
        # What is wrong is the same for every reader; what to do about it
        # is a command for a person and a tool for a model.
        advice = context.words(
            for_a_person=f"; try 'inspect {ontology_name}'",
            for_a_model=". Use search_entities to find the right name",
        )
        msg = f"nothing is called '{text}' in ontology '{ontology_name}'" + advice
        raise ToolError(msg)
    if len(matches) > 1:
        msg = f"'{text}' names several things; use one of these IRIs: " + ", ".join(matches)
        raise ToolError(msg)
    return matches[0]


# ---------------------------------------------------------------------------
# list_ontologies
# ---------------------------------------------------------------------------


class ListOntologiesArguments(Arguments):
    """``list_ontologies`` takes no arguments."""


def list_ontologies(context: ToolContext, _arguments: ListOntologiesArguments) -> str:
    """List the ontologies of the workspace, one per line, with their size."""

    lines = []
    for name in sorted(context.workspace.config.ontologies):
        ontology = context.workspace.load_snapshot(name).ontology
        lines.append(
            f"{name}: {len(ontology.classes)} classes, {len(ontology.properties)} properties, "
            f"{len(ontology.individuals)} individuals  <{ontology.iri or 'no IRI'}>"
        )
    if not lines:
        return "The workspace has no ontologies."
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# search_entities
# ---------------------------------------------------------------------------


class SearchEntitiesArguments(Arguments):
    ontology: str = Field(description="Name of the ontology to search.")
    text: str = Field(
        description=(
            "One or more words. A thing is found if every word occurs in its "
            "name or in one of its labels. Upper and lower case do not matter."
        )
    )
    limit: int = Field(default=20, ge=1, le=200, description="At most this many results.")


def search_entities(context: ToolContext, arguments: SearchEntitiesArguments) -> str:
    """Find classes, properties and individuals whose name or label contains the words."""

    ontology = context.workspace.load_snapshot(arguments.ontology).ontology
    words = arguments.text.lower().split()
    if not words:
        msg = "give at least one word to search for"
        raise ToolError(msg)

    # Go through every thing of the ontology and keep the ones that match.
    # Each match is remembered with a rank, so that the best can come first.
    found: list[tuple[int, str, str]] = []  # (rank, name, line to print)
    every_record: list[tuple[str, Record]] = [
        *[("class", record) for record in ontology.classes.values()],
        *[("property", record) for record in ontology.properties.values()],
        *[("individual", record) for record in ontology.individuals.values()],
    ]
    for sort, record in every_record:
        name = short_name(record.iri)
        # The texts a word may occur in: the name and every label.
        texts = [name.lower()] + [label.text.lower() for label in record.labels]

        matches = all(any(word in text for text in texts) for word in words)
        if not matches:
            continue

        # Rank 0: the whole search text is exactly a name or label.
        # Rank 1: a name or label starts with it.
        # Rank 2: the words merely occur somewhere.
        wanted = arguments.text.lower().strip()
        if wanted in texts:
            rank = 0
        elif any(text.startswith(wanted) for text in texts):
            rank = 1
        else:
            rank = 2

        line = f"{sort}  {name}  <{record.iri}>"
        labels = sorted({label.text for label in record.labels} - {name})
        if labels:
            line += "  labels: " + ", ".join(labels)
        found.append((rank, name.lower(), line))

    if not found:
        return f"Nothing in '{arguments.ontology}' matches '{arguments.text}'."

    found.sort()  # by rank, then by name
    lines = [line for _rank, _name, line in found[: arguments.limit]]
    if len(found) > arguments.limit:
        # How to see the rest: an option for a person, an argument for a model.
        raise_it = context.words(for_a_person="raise --limit", for_a_model="raise 'limit'")
        lines.append(f"... and {len(found) - arguments.limit} more; {raise_it} to see them")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# describe_entity
# ---------------------------------------------------------------------------


class DescribeEntityArguments(Arguments):
    ontology: str = Field(description="Name of the ontology.")
    entity: str = Field(
        description=(
            "A class, property or individual: its IRI, the last part of its IRI, or a label."
        )
    )


def describe_entity(context: ToolContext, arguments: DescribeEntityArguments) -> str:
    """Say what the ontology's records hold about one class, property or individual."""

    ontology = context.workspace.load_snapshot(arguments.ontology).ontology
    iri = find_one_thing(context, ontology, arguments.entity, arguments.ontology)

    if iri in ontology.classes:
        text = _describe_class(ontology.classes[iri], ontology)
    elif iri in ontology.properties:
        text = _describe_property(ontology.properties[iri])
    else:
        text = _describe_individual(ontology.individuals[iri])

    # Tell the reader what has been written about this thing before.
    return text + notes_about(context, iri)


def notes_about(context: ToolContext, iri: str) -> str:
    """Return a few lines naming the written blocks about a thing, or "" if there are none.

    This is how something written down in one session is met again in the
    next: whoever looks at a thing is told what was written about it.
    """

    blocks = written_about(BlockStore(context.workspace.blocks_dir), iri)
    if not blocks:
        return ""

    # How to read one of them: a command for a person, a tool for a model.
    how_to_read = context.words(
        for_a_person="'semantic-agent block show ID'", for_a_model="show_block"
    )
    lines = [f"Written about this (read one with {how_to_read}):"]
    for block in blocks:
        mark = "verified" if any(version.verified for version in block.versions) else "not verified"
        lines.append(f"  {block.id}  {mark}  {block.title}")
    # An empty line separates the notes from what came before.
    return "\n\n" + "\n".join(lines)


def _describe_class(record: ClassRecord, ontology: Ontology) -> str:
    """Describe one class, one fact per line."""

    lines = [f"class {short_name(record.iri)}  <{record.iri}>"]
    if record.deprecated:
        lines.append("  deprecated")
    _add_common_lines(lines, record)

    # Its place in the hierarchy, as hierarchy.py reads it from the records:
    # what it is directly a kind of; everything above it, the nearest first;
    # what is directly a kind of it; and how many classes lie below it in
    # all. The second and the fourth line are left out where they would
    # only repeat the line before: where the parents are all there is
    # above, and where the children are all there is below.
    hierarchy = hierarchy_of(ontology)
    parents = hierarchy.parents_of(record.iri)
    ancestors = hierarchy.ancestors_of(record.iri)
    children = hierarchy.children_of(record.iri)
    below = len(hierarchy.descendants_of(record.iri))
    _add_line(lines, "parents", _names(parents))
    if len(ancestors) > len(parents):
        _add_line(lines, "ancestors", _names(tuple(ancestors)))
    _add_line(lines, "children", _names(children))
    if below > len(children):
        lines.append(f"  below: {below} classes")

    _add_line(lines, "subclass of", _texts(record.superclass_expressions))
    _add_line(lines, "equivalent to", _texts(record.equivalent_to))
    _add_line(lines, "disjoint with", _names(record.disjoint_with))
    for key in record.keys:
        _add_line(lines, "key", _names(key))

    # The properties that start at this class (it is their domain) and the
    # ones that end at it (it is their range). Only those stated for this
    # very class: what its parents have, it has too.
    starting = []
    ending = []
    for prop in ontology.properties.values():
        if record.iri in prop.domains:
            target = ", ".join(_names(prop.ranges)) or "anything"
            starting.append(f"{short_name(prop.iri)} (to {target})")
        if record.iri in prop.ranges:
            source = ", ".join(_names(prop.domains)) or "anything"
            ending.append(f"{short_name(prop.iri)} (from {source})")
    _add_line(lines, "properties from here", sorted(starting))
    _add_line(lines, "properties to here", sorted(ending))
    if parents and (starting or ending):
        lines.append("  (the properties of its parents apply to it as well)")
    return "\n".join(lines)


def _describe_property(record: PropertyRecord) -> str:
    """Describe one property, one fact per line."""

    lines = [f"{record.kind} property {short_name(record.iri)}  <{record.iri}>"]
    if record.deprecated:
        lines.append("  deprecated")
    _add_common_lines(lines, record)
    _add_line(lines, "characteristics", list(record.characteristics))
    _add_line(lines, "parents", _names(record.parents))
    _add_line(lines, "domain", _names(record.domains) + _texts(record.domain_expressions))
    _add_line(lines, "range", _names(record.ranges) + _texts(record.range_expressions))
    _add_line(lines, "inverse of", _names(record.inverse_of))
    _add_line(lines, "equivalent to", _names(record.equivalent_to))
    _add_line(lines, "disjoint with", _names(record.disjoint_with))
    for chain in record.chains:
        # "o" is the usual sign for "followed by" in a property chain.
        _add_line(lines, "chain", [" o ".join(_names(chain))])
    return "\n".join(lines)


def _describe_individual(record: IndividualRecord) -> str:
    """Describe one individual, one fact per line."""

    lines = [f"individual {short_name(record.iri)}  <{record.iri}>"]
    _add_line(lines, "labels", _label_texts(record))
    _add_line(lines, "types", _names(record.types))
    return "\n".join(lines)


def _add_common_lines(lines: list[str], record: ClassRecord | PropertyRecord) -> None:
    """Add the lines that classes and properties share: labels and definition."""

    _add_line(lines, "labels", _label_texts(record))
    if record.definition:
        lines.append(f"  definition: {record.definition}")


def _label_texts(record: Record) -> list[str]:
    """Write each label the Turtle way: "Margherita"@en, or "Margherita" with no language."""

    texts = []
    for label in record.labels:
        if label.language:
            texts.append(f'"{label.text}"@{label.language}')
        else:
            texts.append(f'"{label.text}"')
    return texts


def _add_line(lines: list[str], title: str, items: list[str]) -> None:
    """Add one indented line such as "  parents: Person, Agent"; nothing if ``items`` is empty."""

    if items:
        lines.append(f"  {title}: " + ", ".join(items))


def _names(iris: tuple[str, ...]) -> list[str]:
    """Shorten each IRI to its last part, e.g. ".../people#Person" to "Person"."""

    return [short_name(iri) for iri in iris]


def _texts(expressions: tuple[Expression, ...]) -> list[str]:
    """Turn each formula into readable text, e.g. "reviews some Paper"."""

    return [expression.text() for expression in expressions]


# ---------------------------------------------------------------------------
# class_tree
# ---------------------------------------------------------------------------


class ClassTreeArguments(Arguments):
    ontology: str = Field(description="Name of the ontology.")
    root: str = Field(
        default="",
        description=(
            "Show only the part of the hierarchy under this class: its IRI, the last part "
            "of its IRI, or a label. Leave empty for the whole hierarchy."
        ),
    )
    levels: int | None = Field(
        default=None, ge=1, description="Show at most this many levels. Leave out for all."
    )
    limit: int = Field(
        default=300,
        ge=1,
        le=3000,
        description=(
            "At most this many lines of tree, and at most this many names in the list "
            "of classes that stand alone."
        ),
    )


def class_tree_tool(context: ToolContext, arguments: ClassTreeArguments) -> str:
    """Write the class hierarchy, or the part under one class, as an indented tree."""

    ontology = context.workspace.load_snapshot(arguments.ontology).ontology

    roots = None
    if arguments.root:
        iri = find_one_thing(context, ontology, arguments.root, arguments.ontology)
        if iri not in ontology.classes:
            msg = f"<{iri}> is not a class, so it has no place in the class hierarchy"
            raise ToolError(msg)
        roots = [iri]

    tree = class_tree(ontology, roots=roots, max_lines=arguments.limit, max_levels=arguments.levels)

    # The result has up to three parts, with an empty line between them.
    parts = []
    if tree.lines:
        parts.append("\n".join(tree.lines))
        if not tree.complete:
            # How to see more: options for a person, arguments for a model.
            how = context.words(
                for_a_person="name a class with --root, or raise --levels or --limit.",
                for_a_model="name a class as 'root', or raise 'levels' or 'limit'.",
            )
            parts.append(
                f"Shown: the first {tree.levels} of {tree.all_levels} levels, "
                f"{tree.shown} of {tree.total} classes. To see more, {how}"
            )

    # A class with no parent and nothing below it has no line in the tree.
    # Asked for the whole hierarchy, the tool lists these classes below the
    # tree, so that a model that wants "all classes" does not miss them.
    # Under one class ('root') there are none.
    if roots is None:
        alone = classes_standing_alone(ontology)
        if alone:
            # What finds the classes that are not named: a command for a
            # person, a tool for a model.
            finds_them = context.words(
                for_a_person=f"'semantic-agent search {arguments.ontology} WORDS'",
                for_a_model="search_entities",
            )
            parts.append(_classes_alone_line(alone, arguments.limit, finds_them))

    if not parts:
        return f"The classes of '{arguments.ontology}' have no parents: there is no hierarchy."
    return "\n\n".join(parts)


def _classes_alone_line(alone: list[str], limit: int, finds_them: str) -> str:
    """Name the classes that stand alone in one line, at most ``limit`` of them.

    ``finds_them`` is what finds the classes the line does not name: the
    tool "search_entities" for a model, the command for a person.

    Example: "Classes with no parent and nothing below them (3): Apple, Bread, Cheese".
    """

    names = [short_name(iri) for iri in alone[:limit]]
    line = f"Classes with no parent and nothing below them ({len(alone)}): " + ", ".join(names)
    if len(alone) > limit:
        line += f", and {len(alone) - limit} more; {finds_them} finds any of them"
    return line


# ---------------------------------------------------------------------------
# class_schema
# ---------------------------------------------------------------------------


class ClassSchemaArguments(Arguments):
    ontology: str = Field(description="Name of the ontology.")
    class_name: str = Field(description="A class: its IRI, the last part of its IRI, or a label.")


def class_schema(context: ToolContext, arguments: ClassSchemaArguments) -> str:
    """Return the JSON Schema of the Python class that is built for an ontology class.

    The name is looked for among the classes only. A property or an
    individual of the same name is not in the way: a schema is of a class.
    """

    name = arguments.ontology
    snapshot = context.workspace.load_snapshot(name)

    # Find the class that is meant. There must be exactly one.
    matches = snapshot.ontology.find_classes(arguments.class_name)
    if not matches:
        # What is wrong is the same for every reader; what to do about it
        # is a command for a person and a tool for a model.
        advice = context.words(
            for_a_person=f"; run 'inspect {name}' to list them",
            for_a_model=". Use search_entities to find the right name",
        )
        msg = f"no class is called '{arguments.class_name}' in ontology '{name}'" + advice
        raise ToolError(msg)
    if len(matches) > 1:
        candidates = ", ".join(record.iri for record in matches)
        msg = f"'{arguments.class_name}' names several classes; use one of these IRIs: {candidates}"
        raise ToolError(msg)
    record = matches[0]

    # The snapshot already holds a Python class for every ontology class.
    # indent=2 makes the JSON readable; ensure_ascii=False keeps non-English
    # text (for example Chinese labels) as it is instead of \\u codes.
    schema = snapshot.classes.models[record.iri].model_json_schema()
    return json.dumps(schema, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# inspect_ontology
# ---------------------------------------------------------------------------


class InspectOntologyArguments(Arguments):
    ontology: str = Field(description="Name of the ontology.")


def inspect_ontology(context: ToolContext, arguments: InspectOntologyArguments) -> str:
    """Write one ontology out whole: a summary, then every class, property and individual.

    This is the text that ``semantic-agent inspect NAME`` prints. The
    ontology's files are read directly; no endpoint has to be running.

    Raises:
        ManifestError: if the project has no ontology of that name.
        OntologyError: if a file of the ontology cannot be read.

    Both are errors meant for the user, so the registry hands their message
    back: the command prints it as an error, and a model reads it.
    """

    workspace = context.workspace
    name = arguments.ontology
    snapshot = workspace.load_snapshot(name)
    ontology = snapshot.ontology  # the records

    # A short summary first. The fingerprint is long, so show its first 12 characters.
    lines = [
        f"{name}: {len(ontology.classes)} classes, {len(ontology.properties)} properties, "
        f"{len(ontology.individuals)} individuals",
        f"Ontology IRI: {ontology.iri or '(none)'}",
        f"Fingerprint: {snapshot.content_hash[:12]}",
    ]
    # The two files that hold accepted changes, if there are any. Their
    # paths are written as they are on this machine, for the person at the
    # terminal. For a model the registry shortens them (``run`` in
    # ``registry.py``).
    if workspace.ontology_overlay(name).exists():
        lines.append(f"Added statements: {workspace.ontology_overlay(name)}")
    if workspace.ontology_removed(name).exists():
        lines.append(f"Removed statements: {workspace.ontology_removed(name)}")
    if ontology.imports:
        lines.append("Imports (listed only, not loaded): " + ", ".join(ontology.imports))

    # Each class: one line with its name and IRI, then one indented line for
    # every further fact we know about it. `_add_detail` adds nothing when
    # there is nothing to say.
    lines.append("Classes:")
    for record in ontology.classes.values():
        flag = "  [deprecated]" if record.deprecated else ""
        lines.append(f"  {record.label()}  <{record.iri}>{flag}")
        _add_detail(lines, "parents", _names(record.parents))
        _add_detail(lines, "subclass of", _texts(record.superclass_expressions))
        _add_detail(lines, "equivalent to", _texts(record.equivalent_to))
        _add_detail(lines, "disjoint with", _names(record.disjoint_with))
        for key in record.keys:
            _add_detail(lines, "key", _names(key))

    # Each property: its name, its kind and characteristics, then the details.
    lines.append("Properties:")
    for prop in ontology.properties.values():
        words = ", ".join([prop.kind, *prop.characteristics])
        flag = "  [deprecated]" if prop.deprecated else ""
        lines.append(f"  {prop.label()} ({words})  <{prop.iri}>{flag}")
        _add_detail(lines, "parents", _names(prop.parents))
        _add_detail(lines, "domain", _names(prop.domains) + _texts(prop.domain_expressions))
        _add_detail(lines, "range", _names(prop.ranges) + _texts(prop.range_expressions))
        _add_detail(lines, "inverse of", _names(prop.inverse_of))
        _add_detail(lines, "equivalent to", _names(prop.equivalent_to))
        _add_detail(lines, "disjoint with", _names(prop.disjoint_with))
        for chain in prop.chains:
            # "o" is the usual sign for "followed by" in a property chain.
            _add_detail(lines, "chain", [" o ".join(_names(chain))])

    lines.append("Individuals:")
    for individual in ontology.individuals.values():
        lines.append(f"  {individual.label()}  <{individual.iri}>")
        _add_detail(lines, "types", _names(individual.types))

    return "\n".join(lines)


def _add_detail(lines: list[str], title: str, items: list[str]) -> None:
    """Add one detail line of ``inspect_ontology``, e.g. "      parents: Person, Agent".

    The line starts six spaces in, so that it stands under the name of the
    thing it belongs to. Nothing is added when ``items`` is empty.
    """

    if items:
        lines.append(f"      {title}: " + ", ".join(items))


# ---------------------------------------------------------------------------
# export_ontology
# ---------------------------------------------------------------------------


class ExportOntologyArguments(Arguments):
    ontology: str = Field(description="The name of the ontology to export, as the manifest has it.")
    to: str = Field(
        description=(
            "The file to write. Its ending names the format: .ttl (Turtle), .owl, .rdf "
            "or .xml (RDF/XML), .nt (N-Triples) or .jsonld. A path without a folder in "
            "front is counted from the project folder."
        )
    )
    force: bool = Field(
        default=False,
        description=(
            "Replace the file if it exists. Left out, an export to a file that exists is refused."
        ),
    )


def export_ontology_tool(context: ToolContext, arguments: ExportOntologyArguments) -> str:
    """Write an ontology, together with its accepted changes, as one file.

    The original ontology file is never changed; the export goes to another
    file. What is written is read back and compared before it is kept (see
    ``ontology/export.py``).

    Raises:
        ManifestError: if the project has no ontology of that name.
        OntologyError: if the export cannot be made (see ``_where_to_export``),
            or what was written does not read back as the ontology.
    """

    workspace = context.workspace
    name = arguments.ontology
    # Looked at again here, though the user may just have been asked: the
    # files may have changed since, and a person is not asked at all.
    target, _replaces = _where_to_export(context, arguments)
    statements = export_ontology(
        workspace.ontology_source(name),
        workspace.ontology_overlay(name),
        target,
        removed=workspace.ontology_removed(name),
        overwrite=arguments.force,
    )
    return f"Exported {name}: {statements} statements to {arguments.to}"


def _to_export(context: ToolContext, arguments: ExportOntologyArguments) -> Question:
    """Say what the export would write, as a question for the user.

    The user is shown the file with its full path: the assistant may have
    named it by a short one, and they say yes to a place on their disk.

    Raises:
        ManifestError, OntologyError: if the export cannot be made. Then the
            user is not asked, and the model reads the error.
    """

    target, replaces = _where_to_export(context, arguments)
    replacing = ", replacing the file that is there" if replaces else ""
    not_exported = f"'{arguments.ontology}' was not exported."
    return Question(
        shown="",  # there is nothing to read first: the question says it all
        line=(
            f"The assistant asks to export '{arguments.ontology}' to {target.resolve()}{replacing}."
        ),
        not_done=not_exported,
        undecided=not_exported,
    )


def _where_to_export(context: ToolContext, arguments: ExportOntologyArguments) -> tuple[Path, bool]:
    """Return the file an export would write, and whether it would replace one.

    Everything that makes the export impossible is looked for here, before
    the user is asked and before anything is written.

    Raises:
        ManifestError: if the project has no ontology of that name.
        OntologyError: if the ending of the file names no RDF format, the
            file is your own file of an ontology or one the project keeps
            of an ontology, it is a folder, or it exists and is not to be
            replaced.
    """

    workspace = context.workspace
    workspace.require_ontology(arguments.ontology)
    to = arguments.to  # the file as it was written: every message names it so
    target = the_file(context, to)

    # The ending chooses the format; one that names none is refused here.
    # (The message is made from the path as it was written.)
    rdflib_format_of(Path(to))

    # Never over a file of an ontology. (The removed lists and the manifest
    # are not looked for: their endings are not those of an RDF format, so
    # an export to one of them is refused in any case.)
    refuse_a_file_of_an_ontology(workspace, to, target)

    if target.is_dir():
        msg = f"{to} is a folder; name a file to write"
        raise OntologyError(msg)

    replaces = target.exists()
    if replaces and not arguments.force:
        # A person replaces a file with an option of the command; a model
        # with an argument of the tool, and then the user is asked.
        msg = f"{to} already exists; "
        raise OntologyError(
            msg + "pass --force to replace it",
            for_a_model=msg + "set force to true to ask the user to replace it",
        )
    return target, replaces


def refuse_a_file_of_an_ontology(workspace: Workspace, to: str, target: Path) -> None:
    """Make sure that an export to ``target`` would not write over a file of an ontology.

    Your own file of an ontology is never written to, by an export either;
    nor is a file that the project keeps for an ontology. That holds for
    every ontology of the project, not only one that is exported: with
    force, an export would otherwise replace another one's file. An export
    of an alignment asks here too. ``to`` is the file as it was written:
    the message names it so.

    Raises:
        OntologyError: if ``target`` is such a file.
    """

    # (`resolve()` gives the full path, so "./a.owl" and "a.owl" compare equal.)
    for other in workspace.config.ontologies:
        origin = workspace.ontology_origin(other)
        if origin.exists() and target.resolve() == origin.resolve():
            msg = f"{to} is your own file of '{other}'; export to another file"
            raise OntologyError(msg)
        kept = [workspace.ontology_base(other), workspace.ontology_overlay(other)]
        if target.resolve() in [path.resolve() for path in kept]:
            msg = f"{to} is a file that the project keeps of '{other}'; export to another file"
            raise OntologyError(msg)


# ---------------------------------------------------------------------------
# add_ontology
# ---------------------------------------------------------------------------


class AddOntologyArguments(Arguments):
    file: str = Field(
        description=(
            "The path of the ontology file to add, in any common OWL format. A path "
            "without a folder in front is counted from the project folder."
        )
    )
    name: str | None = Field(
        default=None,
        description=(
            "What to call the ontology in the project: small letters, digits, '-' and "
            "'_'. Left out, the name is made from the file's name."
        ),
    )


def add_ontology_tool(context: ToolContext, arguments: AddOntologyArguments) -> str:
    """Take an ontology file of the user's into the project.

    The file is copied into the project's workspace, and the project works
    from that copy. The user's file is only read (see ``state.py``).

    Returns three lines: what the ontology holds, where the copy is, and
    which file it was made from.

    Raises:
        StateError: if the name is taken or cannot be used, or the manifest
            or ``state.json`` cannot be written.
        OntologyError: if the file cannot be read as an ontology.
    """

    file = the_file(context, arguments.file)
    # The project is loaded again by ``add_ontology``, with the new ontology in it.
    workspace, name = add_ontology(context.workspace, file, arguments.name)
    ontology = workspace.load_snapshot(name).ontology
    lines = [
        f"Added ontology '{name}': {len(ontology.classes)} classes, "
        f"{len(ontology.properties)} properties, {len(ontology.individuals)} individuals.",
        f"  the tool's copy: {shown_path(workspace.ontology_base(name), workspace)}",
        f"  your file:       {shown_path(workspace.ontology_origin(name), workspace)}"
        "  (only read, never changed)",
    ]
    return "\n".join(lines)


def _to_add(context: ToolContext, arguments: AddOntologyArguments) -> Question:
    """Say which file would be added, and under which name, as a question for the user.

    The user is shown the file with its full path: the assistant may have
    named it by a short one.

    Raises:
        StateError, OntologyError: if the file cannot be added. Then the
            user is not asked, and the model reads the error.
    """

    file = the_file(context, arguments.file)
    # Everything that can be known without writing is looked at now: the
    # file is read, and the name is made and compared with those in use.
    name = name_to_add_as(context.workspace, file, arguments.name)
    not_added = f"the file '{file.name}' was not added."
    return Question(
        shown="",  # there is nothing to read first: the question says it all
        line=(
            f"The assistant asks to add the file {file.resolve()} to the project, "
            f"as the ontology '{name}'."
        ),
        not_done=not_added,
        undecided=not_added,
    )


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="list_ontologies",
        group="ontology",
        effect="read",
        command="ontologies",
        description=(
            "List the ontologies of the workspace: the name of each, how many "
            "classes, properties and individuals it has, and its IRI. "
            "Use this first, to learn the names the other tools expect."
        ),
        parameters=ListOntologiesArguments,
        handler=list_ontologies,
    ),
    Tool(
        name="search_entities",
        group="ontology",
        effect="read",
        command="search",
        description=(
            "Find classes, properties and individuals of an ontology by words "
            "in their name or labels. Returns one line per match: its sort, "
            "name, IRI and labels. Use this when you do not know the exact "
            "name of something."
        ),
        parameters=SearchEntitiesArguments,
        handler=search_entities,
    ),
    Tool(
        name="describe_entity",
        group="ontology",
        effect="read",
        command="describe",
        description=(
            "Describe one class, property or individual: its labels, "
            "definition, parents, ancestors and children, how many classes lie "
            "below it, the formulas it is a subclass "
            "of or equivalent to, what it is disjoint with, and the properties "
            "that start or end at it; for a property its kind, domain and range. "
            "The formulas are written in a readable form such as "
            "'hasTopping some TomatoTopping'."
        ),
        parameters=DescribeEntityArguments,
        handler=describe_entity,
    ),
    Tool(
        name="class_tree",
        group="ontology",
        effect="read",
        command="tree",
        description=(
            "Show the class hierarchy of an ontology as an indented tree, each "
            "class under its parent. Give 'root' to see only the part under one "
            "class, and 'levels' to limit the depth. Use this to see what kinds "
            "of things an ontology knows and how they are arranged, or to list "
            "everything below a class. A class with no parent and nothing below "
            "it has no place in a tree: asked for the whole hierarchy, the tool "
            "names such classes in a list below the tree."
        ),
        parameters=ClassTreeArguments,
        handler=class_tree_tool,
    ),
    Tool(
        name="class_schema",
        group="ontology",
        effect="read",
        command="schema",
        description=(
            "Return the JSON Schema of the Python class built for an ontology "
            "class: the fields an object of that class may have, taken from "
            "the properties that apply to it, and the type of each. Use this "
            "to produce data in the right shape."
        ),
        parameters=ClassSchemaArguments,
        handler=class_schema,
    ),
    Tool(
        name="inspect_ontology",
        group="ontology",
        effect="read",
        command="inspect",
        description=(
            "Write out one ontology whole. First a summary: how many classes, "
            "properties and individuals it has, its IRI, its fingerprint, the files "
            "that hold its accepted changes, and the ontologies it imports (these "
            "are named only, not loaded). Then every class, every property and "
            "every individual: one line with its name and IRI, and below it one "
            "indented line for each thing known about it. For a class these are "
            "its parents, the formulas it is a subclass of or equivalent to, what "
            "it is disjoint with, and its keys; for a property its kind, domain, "
            "range, inverse and chains; for an individual its types. Labels in "
            "other languages and definitions are left out: describe_entity gives "
            "them. For a large ontology the result is long, and a result over the "
            "limit is cut. So to find one thing use search_entities, to read "
            "about one thing describe_entity, and to see how the classes are "
            "arranged class_tree. Use this tool for a small ontology, or when "
            "the person asks to see an ontology as a whole."
        ),
        parameters=InspectOntologyArguments,
        handler=inspect_ontology,
    ),
    Tool(
        name="export_ontology",
        group="ontology",
        # A file is written where the call says, which may be anywhere on
        # this machine: that reaches outside the project.
        effect="outside",
        command="export",
        description=(
            "Ask to write one ontology, together with its accepted changes, as one "
            "file. The user is asked first, with the full path of the file, and it is "
            "done only if they say yes. The ending of the file names the format: .ttl "
            "(Turtle), .owl, .rdf or .xml (RDF/XML), .nt (N-Triples) or .jsonld. A path "
            "without a folder in front is counted from the project folder. A file that "
            "exists is replaced only if you set force to true, and the user is then "
            "told that it is replaced. An export is never written over a file of an "
            "ontology. The original ontology file is not changed. Use it when the user "
            "wants an ontology as a file, for another program or to pass it on."
        ),
        parameters=ExportOntologyArguments,
        handler=export_ontology_tool,
        question=_to_export,
    ),
    Tool(
        name="add_ontology",
        group="ontology",
        # A file is read from where the call says, which may be anywhere on
        # this machine: that reaches outside the project.
        effect="outside",
        command="add",
        description=(
            "Ask to take an ontology file of the user's into the project. The user is "
            "asked first, with the full path of the file and the name the ontology "
            "would get, and it is done only if they say yes. The file is copied into "
            "the project and the project works from the copy; the user's file is only "
            "read. A path without a folder in front is counted from the project "
            "folder. Give a name, or leave it out and it is made from the file's "
            "name; a name that is in use is refused. The answer says how many "
            "classes, properties and individuals the ontology has; its name then "
            "works in every other tool. Use it when the user wants to work on an "
            "ontology the project does not have yet."
        ),
        parameters=AddOntologyArguments,
        handler=add_ontology_tool,
        question=_to_add,
    ),
]
