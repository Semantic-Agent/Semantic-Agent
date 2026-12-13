"""Which tools and agents are switched on in a project: the files of switches, and the profiles.

A **file of switches** lists tools and agents, each with the word "on" or
"off" beside it::

    others = "on"

    [tools]
    list_ontologies = "on"
    save_alignment  = "off"

    [agents]
    assistant = "on"
    matcher   = "off"

``others`` says what holds for a tool or an agent that the file does not
list: one that was built after the file was made. With ``"on"`` a project
gets new tools as they come. With ``"off"`` it stays as it was on the day
its file was made.

**What "off" means.** A tool that is off is not given to any agent of the
project: it is not among the tools of a chat or of a run, its description
is not sent to a model, and the MCP server does not offer it. A person is
not held back: their own commands still work, and so does ``tool run``. An
agent that is off cannot be started by anybody.

**Where the files are**::

    ~/.semantic-agent/                  the system workspace
        switches.toml                   holds for every project
        profiles/NAME.toml              a profile that every project can use
    PROJECT/.semantic-space/            a project's workspace
        switches.toml                   holds for this project, while no profile is in use
        profiles/NAME.toml              a profile of this project

A **profile** is a file of switches with a name. One profile can be in use
in a project at a time. It is named in the project's manifest::

    [switches]
    profile = "matching"

or for one run only, with the option ``--profile NAME``, which holds in
place of the manifest's. A profile is looked for among the project's
first, then among the system's.

**Which files hold.** At most two:

1. the system's ``switches.toml``, unless the project has turned the system
   workspace off; and
2. the profile in use, or, while no profile is in use, the project's own
   ``switches.toml``. The profile takes that file's place.

Off in either is off. Every file is optional; with none, everything is on.

**A line that cannot be.** A word that is neither "on" nor "off", and a key
that is not known, refuse the file: the error names the line. The name of
a tool or agent that does not exist is passed over, so that a file made
earlier still loads after a tool was renamed; the command ``switches``
lists such names.

How the parts fit together:

* ``SwitchesFile``            the contents of one file, checked
* ``read_switches_file``      reads one file
* ``FileThatHolds``           one file that holds for a project, and where it is from
* ``Switches``                the files that hold, and the answers: is this
                              tool on, and which file says it is not
* ``switches_of``             finds and reads the files for a project
* ``system_switches``         the same outside any project: the system's file alone
* ``profiles_of``             the profiles there are
* ``switches_file_as_text``   writes a file's text, with every tool and agent in it
* ``write_switches_file``     puts that text on disk (``switches --create``)
* ``use_profile``             writes the profile in use into the manifest
                              (``switches --use`` and ``--use-none``)
* ``switches_as_listing``     what the command ``switches`` prints

This file knows nothing about the tools and agents themselves: whoever
calls it passes their names in. ``agents/catalog.py`` uses the answers to
put an agent's tools together, and ``agents/describe.py`` to refuse an
agent that is off.
"""

from __future__ import annotations

import logging
import re
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import StrictModel, describe_problems
from semantic_agent.system import system_dir
from semantic_agent.workspace import (
    PROFILE_NAME_PATTERN,
    PROFILE_NAME_RULE,
    ManifestError,
    Workspace,
    check_manifest,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import date
    from pathlib import Path

log = logging.getLogger(__name__)

SWITCHES_NAME = "switches.toml"
PROFILES_DIR_NAME = "profiles"

# The two words a switch can have.
OnOrOff = Literal["on", "off"]

# The two tables of a file: what is switched is a tool or an agent.
Kind = Literal["tools", "agents"]


class SwitchesError(SemanticAgentError):
    """A file of switches cannot be read or written, or a profile is not there."""


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------


class SwitchesFile(StrictModel):
    """The contents of one file of switches.

    The names of tools and agents are not checked here: a name that is
    not known is passed over (see the top of this file).
    """

    # What holds for a tool or an agent that the file does not list.
    others: OnOrOff = "on"
    # `default_factory=dict` means: if the table is missing, use an empty dict.
    tools: dict[str, OnOrOff] = Field(default_factory=dict)
    agents: dict[str, OnOrOff] = Field(default_factory=dict)

    def says(self, kind: Kind, name: str) -> OnOrOff:
        """Return what this file says about the tool or agent called ``name``."""

        table = self.tools if kind == "tools" else self.agents
        return table.get(name, self.others)


def read_switches_file(path: Path) -> SwitchesFile:
    """Read and check the file of switches at ``path``.

    Raises:
        SwitchesError: if the file cannot be read, is not valid TOML, or
            holds a line that cannot be. The error names the file and the line.
    """

    try:
        data = tomllib.loads(read_text_file(path, SwitchesError))
    except FileNotFoundError:
        msg = f"there is no file of switches at {path}"
        raise SwitchesError(msg) from None
    except tomllib.TOMLDecodeError as error:
        msg = f"{path} is not valid TOML: {error}"
        raise SwitchesError(msg) from error

    try:
        return SwitchesFile.model_validate(data)
    except ValidationError as error:
        msg = (
            f'{path} is not valid:\n{describe_problems(error)}\nA switch is written "on" or "off".'
        )
        raise SwitchesError(msg) from error


# ---------------------------------------------------------------------------
# The files that hold for a project
# ---------------------------------------------------------------------------


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class FileThatHolds:
    """One file of switches that holds for a project."""

    path: Path
    # Where it is from, in one word for a listing: "system", "project" or "profile".
    where: str
    contents: SwitchesFile


@dataclass(frozen=True)
class Switches:
    """The files of switches that hold for a project, and what they say together.

    With no file at all (``Switches()``) everything is on.
    """

    files: tuple[FileThatHolds, ...] = ()
    # The profile in use, and what named it: "--profile" or the manifest's
    # path. Both are None while no profile is in use.
    profile: str | None = None
    profile_named_by: str | None = None

    def off_in(self, kind: Kind, name: str) -> list[FileThatHolds]:
        """Return the files that switch the tool or agent called ``name`` off.

        An empty list means that it is on.
        """

        return [file for file in self.files if file.contents.says(kind, name) == "off"]

    def tool_is_on(self, name: str) -> bool:
        """Say whether the tool called ``name`` is given to agents."""

        return not self.off_in("tools", name)

    def agent_is_on(self, name: str) -> bool:
        """Say whether the agent called ``name`` can be started."""

        return not self.off_in("agents", name)

    def where_off(self, kind: Kind, name: str) -> str:
        """Name the file, or the two files, that switch ``name`` off, for a message."""

        return " and ".join(str(file.path) for file in self.off_in(kind, name))

    def count_off(self, kind: Kind, names: Iterable[str]) -> int:
        """Count how many of ``names`` are switched off."""

        return sum(1 for name in names if self.off_in(kind, name))


def switches_of(workspace: Workspace) -> Switches:
    """Find and read the files of switches that hold for the project.

    Which files those are is said at the top of this file. They are read
    afresh at every call: when a chat starts, when a run starts, when the
    MCP server starts.

    Raises:
        SwitchesError: if a file has a mistake, or if a profile is named
            and there is no such file. The error lists the profiles there
            are, and says how to go on without one.
    """

    files: list[FileThatHolds] = []

    # 1. The system's file, unless this project stands by itself.
    if workspace.uses_system:
        system_file = _the_file_if_there(system_dir() / SWITCHES_NAME, "system")
        if system_file is not None:
            files.append(system_file)

    # 2. The profile in use, or the project's own file. What is named for
    # this run comes before what the manifest names.
    profile = workspace.profile_of_this_run
    named_by = "--profile"
    if profile is None:
        profile = workspace.config.switches.profile
        named_by = str(workspace.manifest)

    if profile is None:
        own_file = _the_file_if_there(workspace.switches_file, "project")
        if own_file is not None:
            files.append(own_file)
        return Switches(files=tuple(files))

    path = _the_profile(workspace, profile, named_by)
    files.append(FileThatHolds(path, "profile", read_switches_file(path)))
    log.debug("switches: the profile %s is in use (%s), named by %s", profile, path, named_by)
    _log_what_was_read(files[-1])
    return Switches(files=tuple(files), profile=profile, profile_named_by=named_by)


def system_switches() -> Switches:
    """Return what holds outside any project: the system's file of switches alone.

    Raises:
        SwitchesError: if that file has a mistake.
    """

    system_file = _the_file_if_there(system_dir() / SWITCHES_NAME, "system")
    return Switches(files=(system_file,) if system_file is not None else ())


def _the_file_if_there(path: Path, where: str) -> FileThatHolds | None:
    """Read the file of switches at ``path``, or return None if there is none."""

    if not path.is_file():
        log.log(DETAIL, "switches: no file at %s", path)
        return None
    file = FileThatHolds(path, where, read_switches_file(path))
    _log_what_was_read(file)
    return file


def _log_what_was_read(file: FileThatHolds) -> None:
    """Write into the debug log that a file of switches was read, and what it switches off."""

    contents = file.contents
    tools_off = sum(1 for switch in contents.tools.values() if switch == "off")
    agents_off = sum(1 for switch in contents.agents.values() if switch == "off")
    log.debug(
        "switches: read %s: %d tool(s) and %d agent(s) off, others %s",
        file.path,
        tools_off,
        agents_off,
        contents.others,
    )


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

# What a profile may be called. The rule is written in ``workspace.py``,
# which checks the name in the manifest with it. Here it is used for a name
# given with an option, which never passes through the manifest's checks.
_PROFILE_NAME = re.compile(PROFILE_NAME_PATTERN)


def check_profile_name(name: str) -> None:
    """Make sure that ``name`` can be a profile's name.

    The name becomes the name of a file, so nothing that could lead out of
    the profiles folder is allowed in it.

    Raises:
        SwitchesError: if it cannot.
    """

    if not _PROFILE_NAME.fullmatch(name):
        msg = f"'{name}' cannot be a profile: {PROFILE_NAME_RULE}"
        raise SwitchesError(msg)


def system_profiles_dir() -> Path:
    """Return the folder of the profiles that every project can use. It may not exist."""

    return system_dir() / PROFILES_DIR_NAME


def profiles_of(workspace: Workspace | None) -> dict[str, Path]:
    """Return the profiles there are, by name, each with its file, in order of name.

    Those of the project and those of the system workspace. Where both
    have a profile of one name, the project's is the one that is used.
    ``workspace`` is None outside any project: the system's alone.
    """

    found: dict[str, Path] = {}
    # The system's first, so that a project's of the same name replaces it.
    if workspace is None or workspace.uses_system:
        found.update(_profiles_in(system_profiles_dir()))
    if workspace is not None:
        found.update(_profiles_in(workspace.profiles_dir))
    return dict(sorted(found.items()))


def _profiles_in(folder: Path) -> dict[str, Path]:
    """Return the profiles in ``folder``: its files NAME.toml whose name a profile can have."""

    if not folder.is_dir():
        return {}
    return {
        path.stem: path
        for path in folder.glob("*.toml")
        if path.is_file() and _PROFILE_NAME.fullmatch(path.stem)
    }


def _the_profile(workspace: Workspace, name: str, named_by: str) -> Path:
    """Return the file of the profile called ``name``.

    Raises:
        SwitchesError: if the name cannot be a profile's, or there is no
            such profile. A run then does not go on with other tools than
            were meant; the error says what to do.
    """

    check_profile_name(name)
    there_are = profiles_of(workspace)
    if name in there_are:
        return there_are[name]

    # What there is to choose from, and the two ways on: another profile, or
    # none. Where there is no profile at all, "name one of them" would ask
    # for what cannot be done: the first way is then to make one, and the
    # end of the message says how.
    if there_are:
        listed = "Profiles: " + ", ".join(there_are)
        another = "Name one of them"
        with_the_command = " with 'semantic-agent switches --use NAME'"
    else:
        listed = "There are no profiles yet"
        another = "Make one first"
        with_the_command = ""
    if named_by == "--profile":
        way_on = f"{another}, or leave --profile out"
    else:
        way_on = (
            f"{another}{with_the_command}, or go back to "
            "the project's own switches with 'semantic-agent switches --use-none'"
        )
    msg = (
        f"there is no profile called '{name}' (named by {named_by}). {listed}. {way_on}. "
        f"A profile is a file {PROFILES_DIR_NAME}/NAME.toml in {workspace.space} or in "
        f"{system_dir()}; 'semantic-agent switches --create --profile NAME' makes one"
    )
    # A model that reads this cannot put it right: only the user can.
    raise SwitchesError(
        msg,
        for_a_model=(
            f"the project names a profile of switches, '{name}', that is not there; "
            "only the user can put that right"
        ),
    )


# ---------------------------------------------------------------------------
# Writing a file
# ---------------------------------------------------------------------------


def switches_file_as_text(
    tools: Sequence[str],
    agents: Sequence[str],
    switches: Switches,
    *,
    command: str,
    today: date,
) -> str:
    """Write the text of a file of switches that lists every tool and every agent.

    Each has the switch it has by ``switches``, so that the new file by
    itself changes nothing. ``command`` is the command that makes the file
    and ``today`` the day: both are written into its first lines.
    """

    lines = [
        f"# Which tools and agents are switched on. Made by '{command}'",
        f"# on {today.isoformat()}.",
        "#",
        '# Turn a line to "off" to switch that tool or agent off. A tool that is off is',
        "# not given to any agent, and the MCP server does not offer it; your own",
        "# commands still work. An agent that is off cannot be started.",
        "# 'semantic-agent switches' shows what is on and off, and which file says so.",
        "",
        "# What holds for a tool or an agent that is not listed here: one that is",
        '# built after this file was made. "on", or "off".',
        'others = "on"',
        "",
        "[tools]",
        *_lines_of("tools", tools, switches),
        "",
        "[agents]",
        *_lines_of("agents", agents, switches),
    ]
    return "\n".join(lines) + "\n"


def _lines_of(kind: Kind, names: Sequence[str], switches: Switches) -> list[str]:
    """Write one line ``name = "on"`` or ``name = "off"`` for each name, in two columns."""

    width = max(len(name) for name in names)
    return [
        f'{name:<{width}} = "{"off" if switches.off_in(kind, name) else "on"}"' for name in names
    ]


def write_switches_file(path: Path, text: str, *, lock_on: Path, force: bool) -> None:
    """Put ``text`` on disk as the file of switches ``path``.

    ``lock_on`` is the workspace the file belongs to, the project's or the
    system's: one program writes there at a time (see lock.py). The
    folder is made if it does not exist yet.

    Raises:
        SwitchesError: if there is a file already and ``force`` is not
            set, or if the file cannot be written.
    """

    try:
        with project_lock(lock_on):
            if path.exists() and not force:
                msg = f"{path} already exists; pass --force to replace it"
                raise SwitchesError(msg)
            # parents=True also creates missing parent folders;
            # exist_ok=True means "no error if the folder is already there".
            path.parent.mkdir(parents=True, exist_ok=True)
            write_safely(path, text.encode("utf-8"))
    except OSError as error:
        msg = f"cannot write {path}: {error}"
        raise SwitchesError(msg) from error
    log.debug("wrote the file of switches %s", path)


def use_profile(workspace: Workspace, name: str | None) -> None:
    """Write into the manifest which profile the project uses; None means: none.

    Only the line ``profile`` of the table ``[switches]`` changes.
    Everything else in the manifest stays as it is, comments and layout
    included (the ``tomlkit`` library keeps them).

    Raises:
        SwitchesError: if there is no profile of that name, or the
            manifest cannot be read or written. It is then left as it was.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    if name is not None:
        # Refuse a profile that is not there before anything is written.
        _the_profile(workspace, name, "--use")

    manifest = workspace.manifest
    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        # tomlkit's own types are loose, so the document is treated as `Any`:
        # it behaves like nested dictionaries.
        document: Any
        try:
            document = tomlkit.parse(read_text_file(manifest, ManifestError))
        except (FileNotFoundError, TOMLKitError) as error:
            msg = f"cannot read {manifest}: {error}"
            raise SwitchesError(msg) from error

        if name is not None:
            if "switches" not in document:
                document["switches"] = tomlkit.table()
            document["switches"]["profile"] = name
        elif "switches" in document:
            document["switches"].pop("profile", None)
            # A table that holds nothing more is taken out with its line.
            if not document["switches"]:
                del document["switches"]

        # Check the result before writing it: a manifest we cannot load
        # again would lock the user out of their project.
        try:
            # (A model's table that is wrong is left out, as when the
            # manifest is read: it does not stop this change.)
            check_manifest(document.unwrap(), manifest)
        except ValidationError as error:
            msg = f"this would make {manifest} invalid:\n{describe_problems(error)}"
            raise SwitchesError(msg) from error

        write_safely(manifest, tomlkit.dumps(document).encode("utf-8"))

    if name is not None:
        log.debug("the project now uses the profile %s: written into %s", name, manifest)
    else:
        log.debug("the project now uses no profile: written into %s", manifest)


# ---------------------------------------------------------------------------
# What the command "switches" prints
# ---------------------------------------------------------------------------


def switches_as_listing(
    switches: Switches,
    tools: Sequence[str],
    agents: Sequence[str],
    *,
    workspace: Workspace | None,
    folder: Path,
) -> str:
    """Write as text every tool and agent, whether it is on, and which file says it is off.

    The text looks like this::

        Switches files
          system   /home/ann/.semantic-agent/switches.toml
          project  /data/coins/.semantic-space/switches.toml
          profile  none in use
        Off in either file is off. A tool that is off is not given to any agent;
        your own commands still work. An agent that is off cannot be started.

        Tools: 45 on, 2 off
          list_ontologies    on
          save_alignment     off  project
          ...

        Agents: 6 on, 1 off
          assistant  on
          matcher    off  system

        Profiles
          matching  /data/coins/.semantic-space/profiles/matching.toml

    Args:
        switches: the files that hold, as ``switches_of`` read them.
        tools: the name of every tool, in the order of ``tool list``.
        agents: the name of every agent.
        workspace: the project; None outside any project.
        folder: outside any project, the folder that is in none, which the
            listing then names.
    """

    by_where = {file.where: file for file in switches.files}

    # The files.
    lines = ["Switches files"]
    system_path = system_dir() / SWITCHES_NAME
    if workspace is not None and not workspace.uses_system:
        lines.append("  system   turned off for this project (system_workspace = false)")
    elif "system" in by_where:
        lines.append(f"  system   {system_path}")
    else:
        lines.append(
            f"  system   {system_path}  "
            "(not there; 'semantic-agent switches --create --system' makes it)"
        )
    if workspace is None:
        lines.append(f"  project  none: {folder.resolve()} is not in a project")
    elif switches.profile is not None:
        if workspace.switches_file.is_file():
            lines.append(
                f"  project  {workspace.switches_file.resolve()}  "
                "(not read: the profile stands in its place)"
            )
        lines.append(
            f"  profile  {switches.profile}: {by_where['profile'].path.resolve()}  "
            f"(named by {switches.profile_named_by})"
        )
    else:
        if "project" in by_where:
            lines.append(f"  project  {workspace.switches_file.resolve()}")
        else:
            lines.append(
                f"  project  {workspace.switches_file.resolve()}  "
                "(not there; 'semantic-agent switches --create' makes it)"
            )
        lines.append("  profile  none in use")
    lines.append("Off in either file is off. A tool that is off is not given to any agent;")
    lines.append("your own commands still work. An agent that is off cannot be started.")

    # Every tool, then every agent.
    groups: tuple[tuple[str, Kind, Sequence[str]], ...] = (
        ("Tools", "tools", tools),
        ("Agents", "agents", agents),
    )
    for title, kind, names in groups:
        off = switches.count_off(kind, names)
        lines.append("")
        lines.append(f"{title}: {len(names) - off} on, {off} off")
        width = max(len(name) for name in names)
        for name in names:
            said_by = switches.off_in(kind, name)
            if said_by:
                where = ", ".join(_where_with_reason(file, kind, name) for file in said_by)
                lines.append(f"  {name:<{width}}  off  {where}")
            else:
                lines.append(f"  {name:<{width}}  on")

    # Names that are no tool or agent: passed over, and said here.
    not_known = [
        (name, file.path)
        for file in switches.files
        for known, listed in ((tools, file.contents.tools), (agents, file.contents.agents))
        for name in listed
        if name not in known
    ]
    if not_known:
        lines.append("")
        lines.append("Not the name of a tool or an agent, and passed over")
        width = max(len(name) for name, _path in not_known)
        for name, path in not_known:
            lines.append(f"  {name:<{width}}  in {path}")

    # The profiles there are.
    there_are = profiles_of(workspace)
    lines.append("")
    if there_are:
        lines.append("Profiles")
        width = max(len(name) for name in there_are)
        for name, path in there_are.items():
            in_use = "  (in use)" if name == switches.profile else ""
            lines.append(f"  {name:<{width}}  {path.resolve()}{in_use}")
    else:
        lines.append(
            "Profiles: none yet; 'semantic-agent switches --create --profile NAME' makes one"
        )
    return "\n".join(lines)


def _where_with_reason(file: FileThatHolds, kind: Kind, name: str) -> str:
    """Say which file switches ``name`` off: by a line of its own, or by its line ``others``."""

    table = file.contents.tools if kind == "tools" else file.contents.agents
    if name in table:
        return file.where
    return f"{file.where} (others)"
