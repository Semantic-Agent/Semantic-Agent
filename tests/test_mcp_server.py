"""Tests for the MCP adapter: the tools, offered to other chat programs.

The MCP library has a client that can talk to a server inside the same
program, so most tests need no separate process. The last test starts the
real command, ``semantic-agent mcp``, and talks to it over standard input
and output, exactly as Claude Code would.
"""

import os
import re
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

from semantic_agent.mcp_server import CALLER, NOT_OFFERED, build_server, instructions_for
from semantic_agent.tools import Arguments, Tool, ToolContext, ToolRegistry, default_registry
from semantic_agent.workspace import Workspace, write_manifest

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class ; rdfs:label "Book"@en .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


def text_of(result: object) -> str:
    """Return the text of what a tool call gave back."""

    return "\n".join(part.text for part in result.content)  # type: ignore[attr-defined]


# The MCP library is written with "async" functions, which have to be run by
# an event loop. Each test defines one such function and runs it with anyio.


def test_every_tool_of_the_registry_is_offered_but_the_one_about_our_own_chat(
    workspace: Workspace,
) -> None:
    async def scenario() -> list[str]:
        async with Client(build_server(workspace)) as client:
            listed = await client.list_tools()
            # Each tool carries its description and the schema of its arguments.
            search = next(tool for tool in listed.tools if tool.name == "search_entities")
            assert search.description is not None
            assert "Find classes, properties and individuals" in search.description
            assert search.input_schema["required"] == ["ontology", "text"]
            return [tool.name for tool in listed.tools]

    names = anyio.run(scenario)

    # `show_cost` counts the tokens of the chat it is called in. A chat
    # program keeps its own conversation and its own count, so it is not
    # offered that tool. `judge_candidates`, `judge_pairs`, `judge_subsumption`,
    # `write_file` and `edit_file` put a file on the user's disk or change one
    # there, which a program that is not theirs gets no way to do.
    # `judge_new_concept` and `propose_subsumptions` ask one of the user's models, which costs their
    # money: a program that is not theirs does not start that.
    # `add_note` is for the notes of a run of the large matcher.
    assert sorted(NOT_OFFERED) == [
        "add_note",
        "edit_file",
        "judge_candidates",
        "judge_new_concept",
        "judge_pairs",
        "judge_subsumption",
        "propose_subsumptions",
        "show_cost",
        "write_file",
    ]
    # The four tools that decide are not offered either, nor the seven
    # that reach outside the project (a server started or stopped, an
    # ontology or an alignment written as a file, a file read from
    # anywhere, a specialist run on a model, a file outside the project
    # read): through MCP the user cannot be asked for their yes.
    decide = {"accept_proposal", "reject_proposal", "verify_block", "unverify_block"}
    reach_outside = {
        "start_endpoint",
        "stop_endpoint",
        "export_ontology",
        "add_ontology",
        "run_agent",
        "read_outside_file",
        "export_alignment",
    }
    left_out = {*NOT_OFFERED, *decide, *reach_outside}
    every_tool = [tool.name for tool in default_registry().all()]
    assert names == [name for name in every_tool if name not in left_out]


def decides(context: ToolContext, arguments: Arguments) -> str:
    return "decided"


# A made-up tool that decides, as accepting a proposal does. A chat program
# cannot be asked for the user's yes, so it is treated like the -p mode.
A_TOOL_THAT_DECIDES = Tool(
    name="decide_something",
    group="test",
    effect="decide",
    description="Stands in for a tool that decides.",
    parameters=Arguments,
    handler=decides,
    command="proposal accept",
)


def test_a_tool_that_decides_is_not_offered_to_a_chat_program(workspace: Workspace) -> None:
    registry = ToolRegistry([*default_registry().all(), A_TOOL_THAT_DECIDES])

    async def scenario() -> tuple[list[str], bool, str]:
        async with Client(build_server(workspace, registry)) as client:
            listed = await client.list_tools()
            called = await client.call_tool("decide_something", {})
            return [tool.name for tool in listed.tools], called.is_error, text_of(called)

    names, is_error, text = anyio.run(scenario)

    # It is not shown, and a call to it is a call to a tool that is not there.
    assert "decide_something" not in names
    assert is_error
    assert text.startswith("there is no tool called 'decide_something'.")


def test_a_tool_that_is_not_offered_cannot_be_called_either(workspace: Workspace) -> None:
    async def scenario() -> tuple[bool, str]:
        async with Client(build_server(workspace)) as client:
            result = await client.call_tool("show_cost", {})
            return result.is_error, text_of(result)

    is_error, text = anyio.run(scenario)

    assert is_error
    assert text.startswith("there is no tool called 'show_cost'. Tools: ")
    assert "show_cost," not in text.split("Tools: ")[1]


def test_a_tool_can_be_called(workspace: Workspace) -> None:
    async def scenario() -> tuple[bool, str]:
        async with Client(build_server(workspace)) as client:
            result = await client.call_tool(
                "search_entities", {"ontology": "library", "text": "novel"}
            )
            return result.is_error, text_of(result)

    is_error, text = anyio.run(scenario)

    assert not is_error
    assert text == f"1.00  class  Novel  <{NS}Novel>"


def test_a_failed_call_comes_back_as_an_explanation(workspace: Workspace) -> None:
    async def scenario() -> list[tuple[bool, str]]:
        async with Client(build_server(workspace)) as client:
            unknown_ontology = await client.call_tool(
                "search_entities", {"ontology": "films", "text": "x"}
            )
            bad_arguments = await client.call_tool("search_entities", {"ontology": "library"})
            unknown_tool = await client.call_tool("fly", {})
            return [
                (result.is_error, text_of(result))
                for result in (unknown_ontology, bad_arguments, unknown_tool)
            ]

    unknown_ontology, bad_arguments, unknown_tool = anyio.run(scenario)

    assert unknown_ontology[0]
    assert "no ontology named 'films'" in unknown_ontology[1]
    assert bad_arguments[0]
    assert "text: Field required" in bad_arguments[1]
    assert unknown_tool[0]
    assert "there is no tool called 'fly'" in unknown_tool[1]


def test_records_say_they_were_made_through_mcp(workspace: Workspace) -> None:
    async def scenario() -> None:
        async with Client(build_server(workspace)) as client:
            await client.call_tool("get_block_about", {"ontology": "library", "entity": "Book"})

    anyio.run(scenario)

    (block_file,) = workspace.blocks_dir.glob("b-*.json")
    assert f'"created_by": "{CALLER}"' in block_file.read_text(encoding="utf-8")


def test_results_do_not_reveal_where_the_workspace_is(workspace: Workspace) -> None:
    async def scenario() -> str:
        async with Client(build_server(workspace)) as client:
            # This error message names the folder the block was looked for in.
            result = await client.call_tool("show_block", {"block": "b-0000000000"})
            return text_of(result)

    text = anyio.run(scenario)

    assert "no block 'b-0000000000' in <workspace>/.semantic-space/blocks" in text
    assert str(workspace.root) not in text


def test_tool_calls_made_at_the_same_moment_take_turns(workspace: Workspace) -> None:
    # A chat program may ask for several tools at once. Here eight calls
    # write the same block file; without taking turns they could spoil it.
    async def scenario() -> list[bool]:
        async with Client(build_server(workspace)) as client:
            failed: list[bool] = []

            async def one_call() -> None:
                result = await client.call_tool(
                    "get_block_about", {"ontology": "library", "entity": "Book"}
                )
                failed.append(result.is_error)

            async with anyio.create_task_group() as group:
                for _ in range(8):
                    group.start_soon(one_call)
            return failed

    assert anyio.run(scenario) == [False] * 8
    assert len(list(workspace.blocks_dir.glob("b-*.json"))) == 1


def test_the_model_is_told_how_to_work(workspace: Workspace) -> None:
    instructions = instructions_for(workspace)

    assert "You cannot change an ontology" in instructions
    assert "Only the person" in instructions  # deciding is not for the model
    assert "The ontologies of this workspace: library." in instructions

    async def scenario() -> str | None:
        async with Client(build_server(workspace)) as client:
            return client.instructions

    # The chat program receives the same text when it connects.
    assert anyio.run(scenario) == instructions


def test_a_chat_program_is_only_told_about_tools_it_is_offered(workspace: Workspace) -> None:
    async def scenario() -> set[str]:
        async with Client(build_server(workspace)) as client:
            listed = await client.list_tools()
            return {tool.name for tool in listed.tools}

    offered = anyio.run(scenario)

    # The tools the text names, as whole words.
    instructions = instructions_for(workspace)
    named = {
        tool.name
        for tool in default_registry().all()
        if re.search(rf"\b{tool.name}\b", instructions)
    }
    assert named == {"query_memory", "search_entities", "write_block"}
    assert named <= offered


def test_the_real_command_speaks_mcp(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A home folder whose settings file is not valid. The program we start
    # must not look there: like every test, it has a system workspace of its
    # own (the `system_home` fixture). If it read this file it would refuse
    # to start, and on the developer's machine it would read the real one.
    home = tmp_path / "home"
    (home / ".semantic-agent").mkdir(parents=True)
    (home / ".semantic-agent" / "config.toml").write_text("this is not TOML [", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))

    # Start "python -m semantic_agent mcp" as a separate program, the way a
    # chat program would, and use one tool through it. The MCP library hands
    # a program it starts only a few variables (HOME, PATH and the like), so
    # the test's own environment is passed on in full: with it goes the
    # variable that says where this test's system workspace is.
    command = StdioServerParameters(
        command=sys.executable,
        args=["-m", "semantic_agent", "mcp", "--project", str(workspace.root)],
        env=dict(os.environ),
    )

    async def scenario() -> tuple[int, str]:
        async with Client(command) as client:
            listed = await client.list_tools()
            result = await client.call_tool("list_ontologies", {})
            return len(listed.tools), text_of(result)

    count, text = anyio.run(scenario)

    # All but the one about our own chat, the four that decide, and the
    # six that reach outside the project.
    assert count == len(default_registry().all()) - len(NOT_OFFERED) - 4 - 7
    assert text.startswith("library: 2 classes")
