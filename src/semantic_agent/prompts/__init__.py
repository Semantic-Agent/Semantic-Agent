"""The texts a language model is given as instructions.

They are kept as plain Markdown files next to this one, so that they can be
read, compared and changed like any other text:

* ``base.md``        what every model is told: where it is, and how to work
* ``mcp.md``         added when the tools are used from another chat program
* ``ending-run.md``  added in a run: how to end it (finish or give_up)
* ``chat.md``        added in a chat: how a conversation with a person works
* ``<agent>.md``     one per agent: its task, and how to do it well
* ``<agent>-notes.md``  added for an agent that keeps notes on its run, unless they are off
* ``judge-same.md``  the text of a judgment: which candidate means the same as a thing
* ``group-could-be.md``, ``group-decide.md``  the same question about several things at
  once, in two rounds: which candidates are possible, and which one it is

``read_prompt("base")`` returns the text of ``base.md``.
"""

from importlib import resources


def read_prompt(name: str) -> str:
    """Return the text of the prompt file ``<name>.md``."""

    # `resources.files` finds a file that is shipped inside the package,
    # wherever the package happens to be installed.
    text = resources.files("semantic_agent.prompts").joinpath(f"{name}.md").read_text("utf-8")
    return text.strip()
