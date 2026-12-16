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

A few errors end with advice: what to type next. A language model that ran
into the same error through a tool cannot type a command; it needs to be
told a tool. Such an error is given the same message a second time, in
words for a model (``for_a_model``), and the tool runner hands a model
those (``tools/registry.py``).
"""


class SemanticAgentError(Exception):
    """Something went wrong that the user can understand and act on.

    The message is written for the user and is shown as it is.

    ``for_a_model`` is the same message in words for a language model, for
    the few errors whose advice names a command: what is wrong said the
    same way, and a tool in place of the command. Left empty, a model is
    given the message itself.
    """

    def __init__(self, message: str = "", *, for_a_model: str = "") -> None:
        super().__init__(message)
        self.for_a_model = for_a_model


def how_to_add_a_part(missing: str, part: str) -> str:
    """Say that a library is missing, and how to get it: the message of an error.

    The libraries for the models and for MCP are optional parts of the tool.
    ``missing`` begins the sentence, such as "the openai library is", and
    ``part`` is the name of the part that holds it, such as "openai".

    Both ways to have the tool are named, since each gets a part in its own
    way. An installed tool has the parts that stood in the brackets when it
    was installed last, so the others are named again with the new one.
    """

    return (
        f"{missing} not installed. Install semantic-agent again with the part '{part}' beside "
        f'those you use (README, "Install"); in a checkout of the code, run '
        f"'uv sync --extra {part}'"
    )
