"""Lets you run the command line with ``python -m semantic_agent``.

Python runs this file when the package is started with ``-m``. It simply hands
over to the same command-line application that the ``semantic-agent`` command
uses (see ``cli.py``).
"""

from semantic_agent.cli import app

if __name__ == "__main__":
    app()
