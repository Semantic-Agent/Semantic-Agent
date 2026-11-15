"""Semantic Agent: agents that work on OWL ontologies through a shared toolbox.

This file makes the folder a Python package and exposes one thing:
``semantic_agent.__version__``.
"""

from importlib.metadata import version

# The version number is written in exactly one place: pyproject.toml.
# When the package is installed, that number is stored in the package's
# metadata, and this line reads it back. This way the two can never disagree.
__version__ = version("semantic-agent")

# The names that `from semantic_agent import *` would import.
__all__ = ["__version__"]
