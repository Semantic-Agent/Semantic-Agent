"""The ``semantic-agent subsumption ...`` commands.

Subsumption is what one class of an ontology is to another: subclass of it,
superclass of it, equivalent to it, or neither (see
``ontology/subsumption.py``)::

    semantic-agent subsumption candidates NAME   the pairs in which the first class may be
                                                 a subclass of the second, by their words
    semantic-agent subsumption superclasses NAME LABEL   for a new concept, the classes that
                                                 may be its superclasses, by its words
    semantic-agent subsumption judge NAME X Y    say what the class X is to the class Y
    semantic-agent subsumption judge NAME --new LABEL Y...   say what a new concept is to
                                                 each class that is named
    semantic-agent subsumption propose NAME      judge every candidate, and propose each
                                                 subclass statement that comes of it

``candidates`` and ``superclasses`` ask no model. ``judge`` asks one where the ontology does not
state the answer, and ``propose`` asks one about every candidate: both name
the model and how many requests they may make before anything is sent.

``candidates``, ``superclasses`` and ``propose`` take the whole ontology, or a part of it:
``--root CLASS`` for a class and its descendants, ``--block ID`` for the
classes a block is about.

None of these commands does work of its own: each runs its tool
(``tools/subsumption_tools.py``) and prints what it gives (``run_tool`` in
``cli_common.py``), so a command and its tool cannot come to differ. What
``judge`` adds is to take one pair as two words, where the tool takes a list
of pairs. What ``superclasses`` adds is to take a label as it is typed,
with or without quotation marks, and further labels with ``--also``, where
the tool takes a list of labels.
"""

from __future__ import annotations

from typing import Annotated

import typer

from semantic_agent.cli_common import (
    ProjectDir,
    fail,
    load_workspace,
    person_name,
    run_tool,
    run_tool_as,
)
from semantic_agent.ontology.candidate_superclasses import USUAL_LIMIT

# The group of sub-commands. `cli.py` attaches it to the main application.
subsumption_app = typer.Typer(
    help="Say what one class of an ontology is to another, and find and propose the "
    "subclass statements an ontology may lack.",
    no_args_is_help=True,
)

OntologyName = Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")]

# The two options that name a part of the ontology, on `subsumption
# candidates` and `subsumption propose`. Each is handed to the tool under
# the same word.
Root = Annotated[
    str | None,
    typer.Option(
        "--root",
        metavar="CLASS",
        help="Only pairs of this class and its descendants.",
    ),
]
Block = Annotated[
    str | None,
    typer.Option(
        "--block",
        metavar="ID",
        help="Only pairs of the classes that this block of the ontology is about.",
    ),
]

# The three options of a judgment, on `subsumption judge` and `subsumption
# propose`.
Model = Annotated[
    str | None,
    typer.Option(
        "--model",
        help="One of the declared models, by name, or NAME:MODEL-ID, to make the "
        "judgments. Without it: the line judge_model under [agents] in the settings, "
        "or else the model of agents.",
    ),
]
Effort = Annotated[
    str | None,
    typer.Option(
        "--effort",
        metavar="LEVEL",
        help="How hard that model thinks: one of the levels it takes, such as low, "
        "medium or high. Without it: the line judge_effort under [agents], or else "
        "the level of the model's table.",
    ),
]
Anew = Annotated[
    bool,
    typer.Option("--anew", help="Ask the model again, also where an answer is kept already."),
]


@subsumption_app.command("candidates")
def subsumption_candidates(
    name: OntologyName,
    root: Root = None,
    block: Block = None,
    workspace: ProjectDir = None,
) -> None:
    """List the pairs of classes in which the first may be a subclass of the second.

    A pair is found by its words: every word of a name or label of the
    second class is among the words of a name or label of the first, which
    has more, as in "Early Bronze age" and "Bronze age". A pair the
    ontology settles already is left out: one class above the other, or
    the two declared equivalent or disjoint. No model is asked, and
    nothing is kept.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/subsumption_tools.py).
    run_tool(ws, "find_subsumption_candidates", ontology=name, root=root, block=block)


@subsumption_app.command("superclasses")
def subsumption_superclasses(
    name: OntologyName,
    label: Annotated[
        list[str],
        typer.Argument(
            metavar="LABEL...",
            help="The label of the new concept. Several words are one label, with or "
            "without quotation marks.",
        ),
    ],
    also: Annotated[
        list[str] | None,
        typer.Option(
            "--also",
            metavar="LABEL",
            help="Another label of the same concept, such as a translation or a synonym. "
            "Can be given up to four times.",
        ),
    ] = None,
    limit: Annotated[
        int, typer.Option("--limit", help="At most this many candidates.")
    ] = USUAL_LIMIT,
    root: Root = None,
    block: Block = None,
    workspace: ProjectDir = None,
) -> None:
    """List the classes that may be superclasses of a new concept, by the words of its label.

    A class is a candidate if it shares words with the label, or if one of
    its direct subclasses does: a new concept often shares words with the
    classes that will be its siblings. The number in front orders the
    list. No model is asked, and nothing is kept.

    Words find about half of all superclasses. Where no candidate fits,
    walk down the hierarchy with 'tree' and 'describe'.
    """

    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if not 1 <= limit <= 50:
        fail("--limit must be between 1 and 50")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/subsumption_tools.py), which takes
    # a list of labels: the words typed are the first, and each --also one more.
    run_tool(
        ws,
        "find_candidate_superclasses",
        ontology=name,
        labels=[" ".join(label), *(also or [])],
        limit=limit,
        root=root,
        block=block,
    )


@subsumption_app.command("judge")
def subsumption_judge(
    name: OntologyName,
    classes: Annotated[
        list[str],
        typer.Argument(
            metavar="X Y",
            help="Two classes, each by its IRI, short name or label: what is X to Y? With "
            "--new: one to five classes that the new concept is held against.",
        ),
    ],
    new: Annotated[
        str | None,
        typer.Option(
            "--new",
            metavar="LABEL",
            help="The label of a new concept, which the ontology does not have yet: say "
            "what it is to each class that is named.",
        ),
    ] = None,
    definition: Annotated[
        str | None,
        typer.Option(
            "--definition", metavar="TEXT", help="With --new: the definition of the new concept."
        ),
    ] = None,
    model: Model = None,
    effort: Effort = None,
    anew: Anew = False,
    workspace: ProjectDir = None,
) -> None:
    """Say what the class X is to the class Y: subclass, superclass, equivalent, or neither.

    What the ontology states is answered from it, also through classes in
    between and for classes it declares disjoint. Anything else is put to
    a model, which is shown both classes in full: that sends their names,
    labels and definitions to the model's service. The answer is kept, so
    a second call sends nothing. Nothing is proposed and nothing is changed.

    With --new LABEL the first of the two is a new concept, which the
    ontology does not have yet: 'subsumption judge NAME --new "Early Copper
    Age" Copper_age Bronze_age' says what the concept is to each class
    named. Every class is then put to the model, with the label and the
    definition of the concept.
    """

    ws = load_workspace(workspace)

    if new is not None:
        # A new concept against the classes that are named: the tool
        # judge_new_concept. A judgment says who asked for it: the person
        # named in the settings.
        run_tool_as(
            person_name(ws, None),
            ws,
            "judge_new_concept",
            ontology=name,
            label=new,
            definition=definition or "",
            candidates=classes,
            model=model,
            effort=effort,
            anew=anew,
        )
        return

    # Two classes of the ontology: the tool judge_subsumption, which takes
    # a list of pairs. The command gives it one.
    if definition is not None:
        fail("--definition is for a new concept: use it with --new LABEL")
    if len(classes) != 2:
        fail(
            f"name two classes: subsumption judge NAME X Y. {len(classes)} "
            f"{'was' if len(classes) == 1 else 'were'} named. For a new concept, which the "
            "ontology does not have yet, name it with --new LABEL"
        )
    first, second = classes
    run_tool_as(
        person_name(ws, None),
        ws,
        "judge_subsumption",
        ontology=name,
        pairs=[{"entity": first, "other": second}],
        model=model,
        effort=effort,
        anew=anew,
    )


@subsumption_app.command("propose")
def subsumption_propose(
    name: OntologyName,
    root: Root = None,
    block: Block = None,
    model: Model = None,
    effort: Effort = None,
    max_judgments: Annotated[
        int | None,
        typer.Option(
            "--max-judgments",
            min=1,
            help="At most this many new judgments in this call. Without it: the line "
            "max_judgments under [agents] in the settings, 50 unless you set it.",
        ),
    ] = None,
    anew: Anew = False,
    workspace: ProjectDir = None,
) -> None:
    """Judge every candidate pair, and propose each subclass statement that comes of it.

    Three steps, always the same: the candidate pairs by words (those of
    'subsumption candidates'); a model's judgment for each, which sends the
    names, labels and definitions of both classes to the model's service;
    then one proposal for each subclass statement the model is sure of.

    A statement that follows from the others is left out, and so is one
    that an earlier proposal holds already, waiting or rejected. Pairs the
    model judged equivalent, or was not sure of, are named and not
    proposed. A call that reaches the limit on new judgments proposes
    nothing yet: run it again to go on, since what is judged is kept.
    Nothing in the ontology changes until you accept a proposal.
    """

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/subsumption_tools.py). A judgment
    # says who asked for it: the person named in the settings.
    run_tool_as(
        person_name(ws, None),
        ws,
        "propose_subsumptions",
        ontology=name,
        root=root,
        block=block,
        model=model,
        effort=effort,
        max_judgments=max_judgments,
        anew=anew,
    )
