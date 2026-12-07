"""The base class of the errors that are meant for the user.

Most things that go wrong in this program are not bugs: a file is missing,
a manifest has a mistake, a block has changed. For those we raise an error
whose message is written for the person (or the language model) who asked,
and can be shown to them as it is.

Each part of the program has its own error class for this
(``ManifestError``, ``SystemConfigError``, ``StateError``, ``LockError``,
``OntologyError``, ``BlockError``, ``ProposalError``, ``EndpointError``,
``MemoryQueryError``, ``ToolError``, ``ProviderError``, ``RunError``). They
all derive from
``SemanticAgentError``, so that code which only wants to *show* the message,
such as the command line or the tool runner, can catch them all at once::

    try:
        ...
    except SemanticAgentError as error:
        print(f"Error: {error}")

An error that is not a ``SemanticAgentError`` is a bug, and is left alone
so that it shows up with its full traceback.
"""


class SemanticAgentError(Exception):
    """Something went wrong that the user can understand and act on.

    The message is written for the user and is shown as it is.
    """
