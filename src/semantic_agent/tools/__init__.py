"""Tools: the things an agent can do.

A tool is a function with a name, a description and typed arguments, defined
once and usable by an agent, by a chat program through MCP, from the command
line and from Python. How
tools work is explained in ``registry.py``.

The files in this folder:

* ``registry.py``        Tool, ToolContext, ToolResult, ToolRegistry
* ``levels.py``          whether an assistant may call a tool by itself, in each mode
* ``ontology_tools.py``  look at an ontology: list, search, describe, schema, inspect
* ``subsumption_tools.py``  what one class is to another, by statement or by a model's
                            judgment; the subclass statements an ontology may lack;
                            the candidate superclasses of a new concept, and a
                            second opinion on what it is to a class
* ``block_tools.py``     take and read blocks, the recorded pieces of an ontology
* ``proposal_tools.py``  propose changes: add, remove, replace; read proposals
* ``memory_tools.py``    read long-term memory, the endpoint
* ``project_tools.py``   look at the project as a whole: check it, its status, its settings
* ``endpoint_tools.py``  look at the endpoints: are they running?
* ``run_tools.py``       read the records of runs and chats, and what this one has cost
* ``note_tools.py``      add to the notes of a run: for the large matcher alone
* ``assistant_file_tools.py``  write a file into the assistant's own folder of the project,
                               and change pieces of one there

To add a tool, write three things in the file of its group: a class for its
arguments, the function that does the work, and an entry in that file's
``TOOLS`` list. To add a group, add a file and name its ``TOOLS`` list in
``default_registry`` below.

Other parts of the program import from here, for example::

    from semantic_agent.tools import ToolContext, default_registry

    registry = default_registry()
    result = registry.run(
        ToolContext(workspace), "search_entities", {"ontology": "pizza", "text": "topping"}
    )
    print(result.ok, result.text)
"""

from semantic_agent.tools import (
    agent_tools,
    alignment_tools,
    assistant_file_tools,
    block_tools,
    endpoint_tools,
    file_tools,
    memory_tools,
    note_tools,
    ontology_tools,
    project_tools,
    proposal_tools,
    run_tools,
    subsumption_tools,
)
from semantic_agent.tools.registry import (
    Arguments,
    Effect,
    Question,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
)


def default_registry() -> ToolRegistry:
    """Return a registry that holds every tool of the program."""

    return ToolRegistry(
        [
            *ontology_tools.TOOLS,
            *subsumption_tools.TOOLS,
            *block_tools.TOOLS,
            *proposal_tools.TOOLS,
            *alignment_tools.TOOLS,
            *memory_tools.TOOLS,
            *project_tools.TOOLS,
            *endpoint_tools.TOOLS,
            *run_tools.TOOLS,
            *note_tools.TOOLS,
            *agent_tools.TOOLS,
            *file_tools.TOOLS,
            *assistant_file_tools.TOOLS,
        ]
    )


# The names other parts of the program are meant to import from this package.
__all__ = [
    "Arguments",
    "Effect",
    "Question",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "default_registry",
]
