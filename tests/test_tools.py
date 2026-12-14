"""Tests for tools: the registry, and the tools that look at an ontology.

The registry tests use a tiny tool made up for the purpose, so that they do
not depend on any real tool. The other tests run the real tools on a small
ontology, ``library``, in a temporary workspace.
"""

import json
from pathlib import Path

import pytest
from pydantic import Field

from semantic_agent.agents.record import RunStore, StepRecord, new_run
from semantic_agent.tools import (
    Arguments,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
    default_registry,
)
from semantic_agent.tools.registry import MOST_CHARACTERS, for_a_person_only
from semantic_agent.workspace import Workspace, write_manifest

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

:Person a owl:Class ; rdfs:label "Person"@en , "Personne"@fr ;
    skos:definition "A human being."@en .
:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
:Book a owl:Class .
:ShortStoryBook a owl:Class ; rdfs:subClassOf :Book ; rdfs:label "Story collection"@en .
:writes a owl:ObjectProperty , owl:FunctionalProperty ; rdfs:domain :Author ; rdfs:range :Book .
:anna a owl:NamedIndividual , :Author .
"""


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    """The context of a tool that runs in a workspace holding the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return ToolContext(workspace=Workspace.load(tmp_path))


def run(context: ToolContext, name: str, **arguments: object) -> ToolResult:
    """Run one of the program's tools."""

    return default_registry().run(context, name, arguments)


# ----- the registry, tried with a made-up tool -------------------------------------


class GreetArguments(Arguments):
    name: str = Field(description="Who to greet.")
    times: int = Field(default=1, ge=1, description="How often.")


def greet(context: ToolContext, arguments: GreetArguments) -> str:
    if arguments.name == "nobody":
        msg = "there is nobody to greet"
        raise ToolError(msg)
    if arguments.name == "bug":
        return str(1 / 0)  # a mistake in the tool itself
    return " ".join([f"Hello {arguments.name}, from {context.caller}."] * arguments.times)


GREET = Tool(
    name="greet",
    group="examples",
    effect="read",
    description="Say hello.",
    parameters=GreetArguments,
    handler=greet,
)


class NoArguments(Arguments):
    pass


def count(_context: ToolContext, _arguments: NoArguments) -> str:
    # 10,000 lines of ten characters each: far more than a model is given.
    return "\n".join(f"line {number:05}" for number in range(10_000))


COUNT = Tool(
    name="count",
    group="examples",
    effect="read",
    description="Count to ten thousand.",
    parameters=NoArguments,
    handler=count,
)


def test_a_long_result_is_cut_for_a_model_and_says_so(context: ToolContext) -> None:
    registry = ToolRegistry([COUNT])

    result = registry.run(context, "count", {})

    assert result.ok
    kept, _, note = result.text.rpartition("\n")
    # What is kept is within the limit and ends with a whole line.
    assert len(kept) <= MOST_CHARACTERS
    assert kept.startswith("line 00000\nline 00001\n")
    assert len(kept.splitlines()[-1]) == len("line 00000")
    # The last line says that the result was cut, how much there was, and what to do.
    assert note.startswith("[Cut here: the result has 109,999 characters")
    assert "Ask for less" in note


def test_a_result_within_the_limit_is_given_whole(context: ToolContext) -> None:
    registry = ToolRegistry([GREET])

    result = registry.run(context, "greet", {"name": "Ada", "times": 100})

    assert result.text.count("Hello Ada") == 100
    assert "Cut here" not in result.text


def test_a_person_at_the_terminal_gets_a_long_result_whole(context: ToolContext) -> None:
    registry = ToolRegistry([COUNT])

    result = registry.run_for_a_person(context, "count", {})

    assert result.ok
    assert len(result.text.splitlines()) == 10_000


def look_at_the_shelves(context: ToolContext, _arguments: NoArguments) -> tuple[str, str | None]:
    # A tool that looks whether something is in order returns two things:
    # what it saw, and the problem, if there is one.
    return f"The shelves of {context.workspace.root}:\n  shelf 1  empty", "1 shelf is empty"


SHELVES = Tool(
    name="look_at_the_shelves",
    group="examples",
    effect="read",
    description="Look at the shelves.",
    parameters=NoArguments,
    handler=look_at_the_shelves,
)


def test_a_tool_that_finds_a_problem_has_still_worked(context: ToolContext) -> None:
    registry = ToolRegistry([SHELVES])

    for_a_model = registry.run(context, "look_at_the_shelves", {})
    for_a_person = registry.run_for_a_person(context, "look_at_the_shelves", {})

    # A model reads the problem as the last line of the text, and no full path.
    assert for_a_model.ok
    assert for_a_model.text == "The shelves of <workspace>:\n  shelf 1  empty\n1 shelf is empty"
    # A terminal command gets the two apart, to print the problem as an
    # error, and the text as it is.
    assert for_a_person.ok
    assert for_a_person.text == f"The shelves of {context.workspace.root}:\n  shelf 1  empty"
    assert for_a_person.problem == "1 shelf is empty"


def test_a_person_at_the_terminal_gets_an_error_with_its_full_path(context: ToolContext) -> None:
    result = default_registry().run_for_a_person(context, "show_block", {"block": "b-0000000000"})

    assert not result.ok
    assert str(context.workspace.root) in result.text


def test_a_tool_runs_with_checked_arguments(context: ToolContext) -> None:
    registry = ToolRegistry([GREET])

    result = registry.run(context, "greet", {"name": "Ada", "times": 2})

    assert result == ToolResult(
        ok=True, text="Hello Ada, from command line. Hello Ada, from command line."
    )


def test_bad_arguments_come_back_as_an_explanation(context: ToolContext) -> None:
    registry = ToolRegistry([GREET])

    missing = registry.run(context, "greet", {})
    misspelt = registry.run(context, "greet", {"name": "Ada", "tims": 2})
    wrong_type = registry.run(context, "greet", {"name": "Ada", "times": "often"})

    assert not missing.ok
    assert "name: Field required" in missing.text
    assert not misspelt.ok
    assert "tims: Extra inputs are not permitted" in misspelt.text
    assert not wrong_type.ok
    assert "times:" in wrong_type.text


def test_an_argument_must_have_the_type_its_schema_names(context: ToolContext) -> None:
    registry = ToolRegistry([GREET])

    # The schema shown to a model says that `times` is an integer. None of
    # these is one, though each could be bent into the number 1 or 2.
    for not_an_integer in (True, "2", 2.0):
        result = registry.run(context, "greet", {"name": "Ada", "times": not_an_integer})

        assert not result.ok
        assert "times: Input should be a valid integer" in result.text


def test_an_unknown_tool_comes_back_as_an_explanation(context: ToolContext) -> None:
    result = ToolRegistry([GREET]).run(context, "wave", {})

    assert result == ToolResult(ok=False, text="there is no tool called 'wave'. Tools: greet")


def test_an_error_meant_for_the_user_comes_back_as_text(context: ToolContext) -> None:
    result = ToolRegistry([GREET]).run(context, "greet", {"name": "nobody"})

    assert result == ToolResult(ok=False, text="there is nobody to greet")


def test_a_result_does_not_say_where_the_project_is(context: ToolContext) -> None:
    folder = context.workspace.root

    result = ToolRegistry([GREET]).run(
        context, "greet", {"name": f"reader of {folder}/library.ttl"}
    )

    assert result.text == "Hello reader of <workspace>/library.ttl, from command line."


def test_an_iri_that_holds_the_path_of_the_project_is_left_whole(context: ToolContext) -> None:
    # An ontology can name its things after the place of its file. Such an IRI
    # is part of the ontology: shortened, it could not be given back to a tool.
    iri = f"file://{context.workspace.root}/library.ttl#Novel"

    result = ToolRegistry([GREET]).run(context, "greet", {"name": f"<{iri}>"})

    assert result.text == f"Hello <{iri}>, from command line."


def test_a_project_named_as_a_dot_leaves_the_full_stops_of_a_result(
    context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With "--project ." the project folder is ".", which is no path to hide.
    monkeypatch.chdir(context.workspace.root)
    here = ToolContext(workspace=Workspace.load(Path(".")))

    result = ToolRegistry([GREET]).run(here, "greet", {"name": "Dr. A. Reader"})

    assert result.text == "Hello Dr. A. Reader, from command line."


def test_a_result_writes_the_home_folder_as_a_tilde(
    context: ToolContext,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An ontology may be read from a file outside the project, somewhere in
    # the home folder. Its path must not reach a model in full either.
    home = tmp_path_factory.mktemp("home") / "reader"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    result = ToolRegistry([GREET]).run(
        context, "greet", {"name": f"cannot read {home}/Ontologies/zoo.ttl"}
    )

    assert result.text == "Hello cannot read ~/Ontologies/zoo.ttl, from command line."


def test_a_folder_that_only_begins_like_the_home_folder_is_left(
    context: ToolContext,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path_factory.mktemp("home") / "reader"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # "reader2" is another folder: its name goes on where the home folder's ends.
    other = f"{home}2/notes.txt"

    result = ToolRegistry([GREET]).run(context, "greet", {"name": other})

    assert result.text == f"Hello {other}, from command line."


def test_an_iri_that_holds_the_home_folder_is_left_whole(
    context: ToolContext,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path_factory.mktemp("home") / "reader"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    iri = f"file://{home}/Ontologies/zoo.ttl#Animal"

    result = ToolRegistry([GREET]).run(context, "greet", {"name": f"<{iri}>"})

    assert result.text == f"Hello <{iri}>, from command line."


def test_a_project_inside_the_home_folder_is_still_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The usual case: the project lies somewhere below the home folder.
    home = tmp_path / "home" / "reader"
    project = home / "work" / "project"
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    write_manifest(project, "")
    inside = ToolContext(workspace=Workspace.load(project))

    result = ToolRegistry([GREET]).run(
        inside, "greet", {"name": f"{project}/library.ttl and {home}/Ontologies/zoo.ttl"}
    )

    assert result.text == (
        "Hello <workspace>/library.ttl and ~/Ontologies/zoo.ttl, from command line."
    )


def test_a_bug_in_a_tool_is_not_hidden(context: ToolContext) -> None:
    with pytest.raises(ZeroDivisionError):
        ToolRegistry([GREET]).run(context, "greet", {"name": "bug"})


def test_two_tools_cannot_share_a_name() -> None:
    with pytest.raises(ValueError, match="two tools called 'greet'"):
        ToolRegistry([GREET, GREET])


def test_a_tool_describes_its_arguments_as_json_schema() -> None:
    schema = GREET.schema()

    assert schema["required"] == ["name"]
    assert schema["properties"]["name"]["description"] == "Who to greet."
    assert schema["properties"]["times"]["default"] == 1
    assert schema["additionalProperties"] is False


class ShoutArguments(Arguments):
    name: str = Field(description="Who to greet.")
    # How loud is for the person to say, not for a model.
    loud: bool = for_a_person_only(default=False, description="True: in capitals.")


def shout(_context: ToolContext, arguments: ShoutArguments) -> str:
    text = f"Hello {arguments.name}."
    return text.upper() if arguments.loud else text


SHOUT = Tool(
    name="shout",
    group="examples",
    effect="read",
    description="Say hello, loudly if a person wants it so.",
    parameters=ShoutArguments,
    handler=shout,
)


def test_an_argument_for_a_person_only_is_not_shown_to_a_model() -> None:
    assert SHOUT.only_for_a_person() == ("loud",)
    # What a model is given names one argument ...
    assert list(SHOUT.schema()["properties"]) == ["name"]
    # ... and what a person is shown names both.
    assert list(SHOUT.schema(for_a_person=True)["properties"]) == ["name", "loud"]
    # A tool without such an argument is shown whole.
    assert list(GREET.schema()["properties"]) == ["name", "times"]


def test_a_model_that_sends_an_argument_for_a_person_only_is_refused(
    context: ToolContext,
) -> None:
    registry = ToolRegistry([SHOUT])

    for_a_model = registry.run(context, "shout", {"name": "Ann", "loud": True})
    without_it = registry.run(context, "shout", {"name": "Ann"})
    for_a_person = registry.run_for_a_person(context, "shout", {"name": "Ann", "loud": True})

    assert not for_a_model.ok
    # The refusal names the rule.
    assert for_a_model.text == (
        "'loud' of 'shout' is an argument for a person only: a model does not set it. Leave it out."
    )
    assert without_it.text == "Hello Ann."
    assert for_a_person.text == "HELLO ANN."


def test_an_argument_for_a_person_only_must_have_a_default() -> None:
    # A model is not shown it and cannot give it, so the tool must run without it.
    class MustSayHowLoud(Arguments):
        name: str = Field(description="Who to greet.")
        loud: bool = for_a_person_only(description="True: in capitals.")

    cannot_be_called = Tool(
        name="shout",
        group="examples",
        effect="read",
        description="Say hello, loudly or not, as a person says.",
        parameters=MustSayHowLoud,
        handler=shout,
    )

    with pytest.raises(ValueError, match="'loud' of 'shout' is for a person only and has no"):
        ToolRegistry([cannot_be_called])


def test_every_real_tool_is_ready_to_show_to_a_model() -> None:
    tools = default_registry().all()

    assert tools
    for tool in tools:
        # Models are only allowed these characters in a tool's name.
        assert tool.name.replace("_", "").isalnum()
        assert len(tool.description) > 40  # says enough to choose it by
        # Every argument explains itself.
        for name, argument in tool.schema().get("properties", {}).items():
            assert argument.get("description"), f"{tool.name}.{name} has no description"


# ----- list_ontologies -------------------------------------------------------------


def test_list_ontologies_gives_names_and_sizes(context: ToolContext) -> None:
    result = run(context, "list_ontologies")

    assert result.ok
    assert result.text.startswith("library: 4 classes, 1 properties, 1 individuals")


# ----- search_entities -------------------------------------------------------------


def test_search_finds_things_by_words_in_names_and_labels(context: ToolContext) -> None:
    by_name = run(context, "search_entities", ontology="library", text="book")
    by_label = run(context, "search_entities", ontology="library", text="story")
    by_other_language = run(context, "search_entities", ontology="library", text="personne")
    two_words = run(context, "search_entities", ontology="library", text="short book")

    # Each line starts with a score. The same words: 1. A name that has the
    # word among others comes after, with less.
    assert by_name.text.splitlines() == [
        f"1.00  class  Book  <{NS}Book>",
        f"0.26  class  ShortStoryBook  <{NS}ShortStoryBook>  labels: Story collection",
    ]
    # One word of the two of its label.
    assert by_label.text == (
        f"0.50  class  ShortStoryBook  <{NS}ShortStoryBook>  labels: Story collection"
    )
    assert by_other_language.text == f"1.00  class  Person  <{NS}Person>  labels: Personne"
    # Two of the three words of ShortStoryBook; Book shares one of the two typed.
    assert two_words.text.splitlines() == [
        f"0.63  class  ShortStoryBook  <{NS}ShortStoryBook>  labels: Story collection",
        f"0.41  class  Book  <{NS}Book>",
    ]


def test_search_finds_properties_and_individuals_too(context: ToolContext) -> None:
    assert run(context, "search_entities", ontology="library", text="writes").text == (
        f"1.00  property  writes  <{NS}writes>"
    )
    assert run(context, "search_entities", ontology="library", text="anna").text == (
        f"1.00  individual  anna  <{NS}anna>"
    )


def test_search_says_when_nothing_matches_or_more_is_left(context: ToolContext) -> None:
    nothing = run(context, "search_entities", ontology="library", text="pizza")
    limited = run(context, "search_entities", ontology="library", text="book", limit=1)

    assert nothing.ok
    assert nothing.text == "Nothing in 'library' matches 'pizza'."
    assert "... and" in limited.text
    assert "raise 'limit'" in limited.text


def test_an_unknown_ontology_is_explained(context: ToolContext) -> None:
    result = run(context, "search_entities", ontology="films", text="book")

    assert not result.ok
    assert "no ontology named 'films'" in result.text
    assert "(declared: library)" in result.text  # it says which names exist


# ----- describe_entity -------------------------------------------------------------


def test_describe_a_class(context: ToolContext) -> None:
    person = run(context, "describe_entity", ontology="library", entity="Person").text
    author = run(context, "describe_entity", ontology="library", entity="author").text

    assert person.splitlines() == [
        f"class Person  <{NS}Person>",
        '  labels: "Person"@en, "Personne"@fr',
        "  definition: A human being.",
        "  subclasses: Author",
    ]
    # What it is a subclass of, on one line: the named class, then the formula.
    assert "  subclass of: Person, writes some Book" in author
    # The properties it is the domain of, each with its range.
    assert "  domain of: writes (range Book)" in author
    assert "  (the properties of its superclasses apply to it as well)" in author
    book = run(context, "describe_entity", ontology="library", entity="Book").text
    assert "  range of: writes (domain Author)" in book


def test_describe_a_property_and_an_individual(context: ToolContext) -> None:
    writes = run(context, "describe_entity", ontology="library", entity="writes").text
    anna = run(context, "describe_entity", ontology="library", entity=NS + "anna").text

    assert writes.splitlines() == [
        f"object property writes  <{NS}writes>",
        "  characteristics: functional",
        "  domain: Author",
        "  range: Book",
    ]
    assert anna.splitlines() == [f"individual anna  <{NS}anna>", "  types: Author"]


def test_describe_explains_an_unknown_name(context: ToolContext) -> None:
    result = run(context, "describe_entity", ontology="library", entity="Poem")

    assert not result.ok
    assert "nothing is called 'Poem'" in result.text
    assert "search_entities" in result.text  # it says what to try instead


# ----- class_schema ----------------------------------------------------------------


def test_class_schema_gives_the_fields_of_a_class(context: ToolContext) -> None:
    result = run(context, "class_schema", ontology="library", class_name="Author")

    schema = json.loads(result.text)
    assert schema["title"] == "Author"
    assert "writes" in schema["properties"]


def test_class_schema_refuses_what_is_not_a_class(context: ToolContext) -> None:
    result = run(context, "class_schema", ontology="library", class_name="writes")

    assert result == ToolResult(
        ok=False,
        text=(
            "no class is called 'writes' in ontology 'library'. "
            "Use search_entities to find the right name"
        ),
    )


# ----- show_cost: the tokens of the chat or run a tool is called in ------------------


def a_step(input_tokens: int, output_tokens: int, cached_tokens: int) -> StepRecord:
    """One step of a run, of which only the tokens matter here."""

    return StepRecord(
        sent="",
        reply="",
        stop="end",
        model="scripted",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


def test_show_cost_counts_the_tokens_of_the_run_it_is_called_in(context: ToolContext) -> None:
    # A run of two steps, kept in the project. A tool called in that run is
    # told so by its caller's name (see ``Run.caller``).
    recorded = new_run("explorer", "Which books?", "scripted", "Answer.", [])
    recorded.steps = [
        a_step(input_tokens=1000, output_tokens=50, cached_tokens=0),
        a_step(input_tokens=1400, output_tokens=70, cached_tokens=900),
    ]
    RunStore(context.workspace.runs_dir).save(recorded)
    in_that_run = ToolContext(workspace=context.workspace, caller=recorded.caller)

    result = default_registry().run(in_that_run, "show_cost", {})

    assert result.ok
    assert result.text == (
        "Tokens so far: 2400 in (900 of them cached), 120 out. "
        "The conversation is now about 1400 tokens long."
    )


def test_show_cost_called_from_outside_a_chat_says_where_the_tokens_of_a_run_are(
    context: ToolContext,
) -> None:
    # `context` is that of the terminal: no chat and no run.
    result = run(context, "show_cost")

    assert not result.ok
    assert result.text == (
        "show_cost counts the tokens of the chat or run it is called in, and it was not "
        "called in one. The tool show_run, or 'semantic-agent run show ID', gives the "
        "tokens of a run that is kept"
    )


def test_show_cost_takes_only_a_run_s_own_name_for_a_run(context: ToolContext) -> None:
    # A caller's name that merely holds something like an id is not a run.
    someone = ToolContext(workspace=context.workspace, caller="a person who typed r-0123456789")

    result = default_registry().run(someone, "show_cost", {})

    assert not result.ok
    assert "it was not called in one" in result.text
