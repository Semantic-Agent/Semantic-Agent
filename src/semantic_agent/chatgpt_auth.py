"""Keep ChatGPT registrations and renewable sessions on this user's machine.

``chatgpt_oauth.py`` holds the sign-in in the browser and the HTTP layer. This
module remembers what came of it, in one private file, and keeps the sessions
in that file usable: it builds the request that renews a session, knows which
of OpenAI's answers mean that a session has ended, and asks OpenAI which
models an account may use. The file::

    ~/.config/semantic-agent/chatgpt/
        accounts.json     who is signed in, and their tokens; readable by you only
        lock              held while the file is read or replaced

The file is kept apart on purpose. It is not in a project, and not in the
system workspace ``~/.semantic-agent/``: those hold settings that may be
shared or put under version control, and tokens must never be. (If
``XDG_CONFIG_HOME`` is set, the folder is under it instead of ``~/.config``.)

Three words used below:

* A **registration** is what OpenAI issued when this tool first signed in
  for an account: a client ID. It is kept after sign-out, so that signing
  in again does not register the tool anew. Only a sign-out that is asked
  to forget the saved accounts removes it.
* A **session** is a registration with tokens: an access token, which is
  sent with requests and lasts about an hour, and a refresh token, with
  which a new access token is fetched when the old one runs out.
* The **active** registration is the one whose session requests use.

The functions, in the order of the file:

* ``sign_in``          run the browser sign-in and save its result;
* ``signed_in``        say whether anybody is signed in, without sending anything;
* ``active_session``   return the access token to use now, renewing it first
  if it is about to run out;
* ``available_models`` ask OpenAI which models the account may use;
* ``sign_out``         end every session, at OpenAI and here; if asked,
  forget the saved accounts as well.

Every process locks the file before reading or replacing credentials,
including while it renews a session. A renewal replaces the refresh token,
so two programs renewing at once would each invalidate the other's.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from semantic_agent import chatgpt_oauth as oauth
from semantic_agent.agents.provider import ProviderError
from semantic_agent.debug import DETAIL
from semantic_agent.lock import LockError, wait_for_lock

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


# What this file writes down in debug mode (see debug.py).
#
# A rule for every line written here, at either level: it says which step
# was taken and how it went. It never holds a token, the ID OpenAI issued
# to this tool, or the name of an account (see also chatgpt_oauth.py).
log = logging.getLogger(__name__)

# In the classes below, `repr=False` keeps a field out of the object's
# printed form, so that a token cannot slip into a log or a traceback.


class Tokens(BaseModel):
    """The tokens of one session."""

    access: str = Field(repr=False, min_length=1)  # sent with every request
    # Fetches a new access token. None if the person did not allow the tool
    # to stay signed in; the session then ends when the access token does.
    refresh: str | None = Field(default=None, repr=False, min_length=1)
    expires_at: float  # when the access token runs out, in seconds since 1970
    scope: str  # the permissions OpenAI granted, separated by spaces


class Registration(BaseModel):
    """One account this tool has signed in for, with its session if there is one."""

    subject: str = ""  # OpenAI's identifier of the account; empty until first verified
    label: str = "Unfinished sign-in"  # what the account is called when shown
    id_token: str | None = Field(default=None, repr=False)  # the last verified ID token
    tokens: Tokens | None = Field(default=None, repr=False)  # None when signed out


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Session:
    """What a request needs: whose session it is, and the access token to send."""

    client_id: str
    label: str
    access_token: str = field(repr=False)


class Accounts(BaseModel):
    """The whole of ``accounts.json``."""

    # The name of this installation, made once and kept. OpenAI is told it
    # at every sign-in. It is not a secret.
    host_id: str = Field(default_factory=lambda: uuid4().urn)
    active: str | None = None  # the client ID whose session requests use
    registrations: dict[str, Registration] = Field(default_factory=dict)  # by client ID

    def save(self) -> None:
        """Write the file, so that it is never seen half-written or readable by others.

        This holds for the very first file too. The contents are written to
        a new file, which is then renamed over the old one. So the file is
        never seen half-written, and it never exists with wider permissions:
        a temporary file is created readable by its owner only ("mode 0600").
        """

        directory = _directory()
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(self.model_dump_json().encode())
                # Make sure the bytes are on disk before the rename.
                stream.flush()
                os.fsync(stream.fileno())
                temporary.replace(directory / "accounts.json")  # the rename
                log.log(
                    DETAIL,
                    "wrote the saved sign-ins to %s, readable by their owner only",
                    directory / "accounts.json",
                )
            finally:
                # After the rename there is nothing left under the temporary
                # name; if something failed before it, remove the leftover.
                temporary.unlink(missing_ok=True)


def sign_in_folder() -> Path:
    """Return the private folder that holds the saved sign-in. It may not exist yet.

    For whoever must know where the tokens are without reading them: the
    tools that read a file for a model never read anything in this place
    (see ``files.py``).
    """

    return _directory()


def _directory() -> Path:
    """Return the private folder that holds ``accounts.json``. It may not exist yet."""

    # XDG_CONFIG_HOME is the usual way to move the folder for per-user
    # settings. It only counts if it is a full path.
    config = Path(os.environ.get("XDG_CONFIG_HOME", ""))
    if not config.is_absolute():
        config = Path.home() / ".config"
    return config / "semantic-agent" / "chatgpt"


@contextmanager
def _locked_accounts() -> Iterator[Accounts]:
    """Read ``accounts.json`` and hold its lock for as long as the ``with`` block runs.

    The caller changes the object it is given and calls ``save()`` on it;
    nothing is written by leaving the block. While one process is inside,
    another that asks for the lock waits, as long as it would wait for a
    project's lock (see ``lock.py``), and then gives up.

    Raises:
        ProviderError: if the folder or the file cannot be used, or another
            program holds the lock for too long.
    """

    directory = _directory()
    try:
        # mode 0o700: a folder that only its owner can enter.
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (directory / "lock").open("a") as lock:
            # Wait for the lock on this file. It is given back when the
            # file is closed, also if the program crashes.
            wait_for_lock(
                lock,
                "Another semantic-agent program is using the saved ChatGPT sign-in and has "
                "not finished. Try again in a moment.",
            )
            try:
                state = Accounts.model_validate_json((directory / "accounts.json").read_bytes())
            except FileNotFoundError:
                log.log(DETAIL, "there is no saved sign-in in %s yet", directory)
                state = Accounts()
            except ValidationError:
                # Validation details could include tokens.
                log.debug("the saved sign-ins in %s cannot be read as such", directory)
                # Neither a sign-in nor a sign-out can mend the file: say how.
                raise ProviderError(
                    f"Cannot read the saved ChatGPT sign-in {directory / 'accounts.json'}. "
                    f"Remove that file, then {oauth.LOGIN_HELP}."
                ) from None
            else:
                log.log(
                    DETAIL,
                    "read the saved sign-ins in %s: %d registration(s), %s",
                    directory,
                    len(state.registrations),
                    "one of them active" if state.active else "none of them active",
                )
            yield state
    except LockError as error:
        # The agent loop and the chat expect a provider's own kind of error.
        raise ProviderError(str(error)) from None
    except OSError:
        raise ProviderError(f"Cannot access the private ChatGPT session in {directory}.") from None


def _tokens(data: dict[str, Any], previous: Tokens | None = None) -> Tokens | None:
    """Read the tokens out of OpenAI's reply to a token request.

    ``previous`` is given when a session is renewed: the tokens it had. A
    renewal's reply may leave the scope out, which then stays as it was; and
    should it ever leave the refresh token out, the one we have stays in use.

    Returns:
        The tokens, or None if the reply does not grant use of the plan.

    Raises:
        ProviderError: if the reply lacks something tokens need.
    """

    # Without the plan's permission there is nothing to keep.
    scope = data.get("scope", previous.scope if previous else "")
    if not isinstance(scope, str) or oauth.PLAN_SCOPE not in scope.split():
        return None

    # OpenAI sends a new refresh token with every renewal, and the old one
    # stops working. If a reply has none, the old one is still the valid one.
    refresh = data.get("refresh_token")
    if refresh is None and previous is not None:
        refresh = previous.refresh

    try:
        if data["token_type"].lower() != "bearer":
            raise ValueError
        return Tokens(
            access=data["access_token"],
            refresh=refresh,
            expires_at=time.time() + int(data["expires_in"]),
            scope=scope,
        )
    except (AttributeError, KeyError, ValueError, TypeError):
        raise ProviderError("OpenAI returned incomplete ChatGPT plan credentials.") from None


def _how_long(tokens: Tokens) -> str:
    """Say for how long a session's access token is good, for the debug log.

    Only the time is said, and whether the session can be given new tokens;
    nothing of the tokens themselves.
    """

    seconds = int(tokens.expires_at - time.time())
    if tokens.refresh is None:
        after = "after that the person has to sign in again"
    else:
        after = "after that it can be given new ones"
    if seconds <= 0:
        return f"its access token has run out; {after}"
    return f"its access token is good for another {seconds} s; {after}"


def sign_in(
    choose: Callable[[dict[str, str], str | None], str | None],
    show_link: Callable[[str, int], None],
) -> str:
    """Sign in to a saved or a new registration. Return the selected client ID.

    ``choose`` is shown the saved accounts (client ID and label) and the
    active one, and returns the client ID to sign in for, or None for a new
    registration. ``show_link`` shows the person the link to open.

    Raises:
        ProviderError: if something needed is not installed, the sign-in is
            declined or fails, or what OpenAI returns cannot be trusted.
    """

    # Check optional dependencies before asking the user to authorize the app.
    try:
        from jwt.algorithms import has_crypto
    except ImportError:
        has_crypto = False
    if not has_crypto or find_spec("httpx2") is None:
        raise ProviderError(oauth.INSTALL_HELP)
    # Step 1: read what is saved, and make sure this installation has its name.
    with _locked_accounts() as before:
        before.save()  # The installation's ID survives a cancelled first sign-in.

    # Step 2: the person chooses an account and signs in, in the browser.
    # The lock is not held meanwhile: this can take minutes, and
    # other terminals can still refresh or sign out while the person uses the browser.
    labels = {key: reg.label for key, reg in before.registrations.items()}
    selected = choose(labels, before.active)
    saved = before.registrations.get(selected) if selected else None
    if selected is None:
        log.debug("signing in for a new registration; %d are saved already", len(labels))
    else:
        log.debug("signing in for one of the %d registration(s) saved already", len(labels))
    grant = oauth.browser_grant(
        before.host_id,
        selected,
        show_link,
        ask_consent=bool(saved and saved.id_token and saved.tokens is None),
    )
    # Step 3: with the lock held, exchange the code for tokens, check who
    # signed in, and save.
    with _locked_accounts() as state:
        # The file may have been replaced while the browser was open.
        if state.host_id != before.host_id:
            raise ProviderError(
                "The saved ChatGPT sign-ins were replaced while the browser was open. "
                "Start signing in again."
            )
        if selected is None:
            if grant.client_id in state.registrations:
                raise ProviderError(
                    "This ChatGPT registration already exists. Select it at sign-in."
                )
            state.registrations[grant.client_id] = Registration()
            state.save()  # Keep the issued ID even if the one-time code expires.
        registration = state.registrations[grant.client_id]
        data = oauth.token_exchange(grant.form)
        id_token = data.get("id_token")
        if not isinstance(id_token, str):
            raise ProviderError("OpenAI returned no ChatGPT identity. Start sign-in again.")
        subject, label = oauth.verified_identity(id_token, grant)
        # A registration belongs to the account it was first used for.
        if registration.subject and registration.subject != subject:
            raise ProviderError("The selected ChatGPT registration belongs to another account.")
        registration.subject = subject
        registration.label = label
        registration.id_token = id_token
        registration.tokens = _tokens(data)
        # It becomes the active registration only once it has tokens: a
        # sign-in that is not granted the plan leaves the one in use as it was.
        if registration.tokens is not None:
            state.active = grant.client_id
        state.save()
        if registration.tokens is None:
            log.debug("signed in, but OpenAI did not grant the use of the plan")
            raise ProviderError(
                f"Signed in, but plan usage was not granted. To enable it, {oauth.LOGIN_HELP}."
            )
        log.debug("signed in, with the use of the plan: %s", _how_long(registration.tokens))
        return grant.client_id


def signed_in() -> str | None:
    """Return the client ID of the active sign-in, or None if nobody is signed in.

    Nothing is sent to OpenAI and nothing is renewed. If there is no saved
    sign-in at all, nothing is created either: somebody who never uses a
    ChatGPT plan gets no folder for one.
    """

    if not (_directory() / "accounts.json").exists():
        return None
    with _locked_accounts() as state:
        selected = state.active
        registration = state.registrations.get(selected) if selected else None
        if registration is None or registration.tokens is None:
            log.log(DETAIL, "nobody is signed in to a ChatGPT plan")
            return None
        log.log(DETAIL, "somebody is signed in to a ChatGPT plan")
        return selected


def active_session(expected: str | None = None, *, renew_early: bool = True) -> Session:
    """Return the session to use now, renewing it first if its access token has run out.

    The file's lock is held meanwhile, so that two programs do not renew the
    same session at once.

    ``expected`` is the client ID a running conversation started with; if
    another account has become active since, the conversation must not go
    on under it. ``renew_early`` renews a session one minute before it runs
    out, so that a request about to be sent does not run out on the way.

    Raises:
        ProviderError: if nobody is signed in, the session has ended, or it
            cannot be renewed.
    """

    with _locked_accounts() as state:
        selected = state.active
        if expected is not None and selected != expected:
            log.debug("another account became the active one since this conversation began")
            raise ProviderError("The active ChatGPT account changed. Reopen the chat or run.")
        reg = state.registrations.get(selected) if selected else None
        if selected is None or reg is None or reg.tokens is None:
            log.debug("nobody is signed in to a ChatGPT plan")
            raise ProviderError(f"To use your ChatGPT plan, {oauth.LOGIN_HELP}.")
        tokens = reg.tokens
        now = time.time()
        log.log(DETAIL, "the saved session: %s", _how_long(tokens))

        # A session that cannot be renewed ends when its access token does.
        if tokens.refresh is None and tokens.expires_at <= now:
            log.debug("the session has run out and cannot be given new tokens: it is ended here")
            reg.tokens = None
            state.save()
            raise ProviderError(f"ChatGPT access expired. Please {oauth.LOGIN_HELP}.")
        # Renew the session if its access token has run out, or is about to.
        if renew_early:
            renew_by = now + 60
        else:
            renew_by = now
        if tokens.refresh is not None and tokens.expires_at <= renew_by:
            log.debug("the access token has run out, or is about to: asking OpenAI for new tokens")
            try:
                data = oauth.token_exchange(
                    {
                        "grant_type": "refresh_token",
                        "refresh_token": tokens.refresh,
                        "client_id": selected,
                        "resource": oauth.RESOURCE,
                    }
                )
            except oauth.NetworkError as error:
                # Renewal starts a minute early. A network failure during that minute
                # can still leave a usable access token for the current request.
                if error.before_send and tokens.expires_at > time.time():
                    log.debug(
                        "OpenAI could not be reached for new tokens; the access token is "
                        "still good for %d s and is used",
                        tokens.expires_at - time.time(),
                    )
                    return Session(selected, reg.label, tokens.access)
                raise
            except oauth.PlanError as error:
                # These codes mean that the refresh token is no longer good:
                # the person has to sign in again. Any other error is passed on.
                if error.code not in {
                    "invalid_grant",
                    "invalid_refresh_token",
                    "token_expired",
                    "refresh_token_expired",
                    "refresh_token_invalidated",
                    "refresh_token_reused",
                }:
                    raise
                log.debug(
                    "OpenAI refused new tokens (%s): the session is ended here, and the "
                    "person has to sign in again",
                    error.code,
                )
                reg.tokens = None
                reg.id_token = None
                state.save()
                raise ProviderError(
                    f"ChatGPT access expired or was revoked. Please {oauth.LOGIN_HELP}."
                ) from None
            reg.tokens = _tokens(data, tokens)
            state.save()
            if reg.tokens is None:
                log.debug("OpenAI no longer grants the use of the plan: the session is ended here")
                raise ProviderError(
                    f"ChatGPT plan permission is no longer granted. Please {oauth.LOGIN_HELP}."
                )
            tokens = reg.tokens
            log.debug("the session has new tokens: %s", _how_long(tokens))
        return Session(selected, reg.label, tokens.access)


def available_models(client_id: str) -> list[tuple[str, str]]:
    """Return the model IDs and display names for this account in catalog order.

    Raises:
        ProviderError: if OpenAI cannot be asked, or lists nothing to choose from.
    """

    session = active_session(client_id)
    endpoint = f"{oauth.RESOURCE}/models"
    with oauth.connection("list the models for this ChatGPT account", endpoint) as client:
        request = client.build_request(
            "GET", endpoint, headers={"Authorization": f"Bearer {session.access_token}"}
        )
        data = oauth.response_object(oauth.send(client, request))
    models = data.get("models")
    if not isinstance(models, list):
        raise ProviderError("OpenAI returned an unreadable ChatGPT model catalog.")
    # Keep the models that OpenAI marks as meant to be listed.
    choices = []
    for model in models:
        if isinstance(model, dict) and model.get("visibility") == "list":
            slug = model.get("slug")
            if isinstance(slug, str) and slug:
                choices.append((slug, model.get("display_name") or slug))
    log.log(
        DETAIL,
        "OpenAI lists %d model(s) for the account; %d of them are meant to be chosen from",
        len(models),
        len(choices),
    )
    if not choices:
        raise ProviderError("OpenAI lists no selectable ChatGPT models for this account.")
    return choices


def sign_out(*, forget: bool = False) -> int:
    """End every session, at OpenAI and on this machine. Return how many accounts were forgotten.

    The tokens are removed here whatever OpenAI answers, also when it cannot
    be reached.

    Every registration that holds tokens is signed out, not only the active
    one: the tokens of an account signed in to before would otherwise stay
    in the file, still valid.

    ``forget`` removes the registrations as well: the saved accounts, which
    a later sign-in would otherwise offer to choose from. This too is done
    whatever OpenAI answers. The name of this installation stays in the
    file. The next sign-in then registers the tool anew. Without ``forget``
    nothing is forgotten, and 0 is returned.

    Raises:
        ProviderError: if OpenAI could not confirm that a session is
            ended. The tokens are removed from this machine all the same,
            and so are the saved accounts if that was asked.
    """

    with _locked_accounts() as state:
        # The registrations to sign out: each one that holds tokens, and the
        # active one.
        signed_in_ones = [
            (client_id, reg)
            for client_id, reg in state.registrations.items()
            if reg.tokens is not None or client_id == state.active
        ]
        nothing_to_forget = not forget or not state.registrations
        if not signed_in_ones and state.active is None and nothing_to_forget:
            if forget:
                log.debug("nobody is signed in and no account is saved: there is nothing to do")
            else:
                log.debug("nobody is signed in: there is nothing to sign out of")
            return 0
        unconfirmed = False
        forgotten = 0
        try:
            for client_id, reg in signed_in_ones:
                if reg.tokens is not None and reg.tokens.refresh is not None:
                    try:
                        oauth.revoke(client_id, reg.tokens.refresh)
                    except ProviderError:
                        # The others are still asked; the person is told at the end.
                        log.debug("OpenAI did not confirm that the session is ended")
                        unconfirmed = True
        finally:
            # Whatever OpenAI answered: forget the tokens here.
            for _client_id, reg in signed_in_ones:
                reg.tokens = None
                reg.id_token = None
            state.active = None
            if forget:
                # The registrations go too, those that held no tokens
                # included. The installation's name (host_id) stays.
                forgotten = len(state.registrations)
                state.registrations.clear()
            state.save()
            if forget:
                log.debug(
                    "the tokens of %d registration(s) are removed from this machine; the %d "
                    "saved registration(s) are removed too, as asked with --forget: the next "
                    "sign-in registers the tool anew",
                    len(signed_in_ones),
                    forgotten,
                )
            else:
                # The registrations themselves stay, for the next sign-in.
                log.debug(
                    "the tokens of %d registration(s) are removed from this machine; "
                    "the registrations are kept",
                    len(signed_in_ones),
                )
        if unconfirmed:
            message = (
                "Signed out locally. Remote revocation could not be confirmed. "
                "You can disconnect semantic-agent in ChatGPT Settings → Security and login."
            )
            if forget:
                message += " The saved accounts are removed."
            raise ProviderError(message)
        return forgotten
