"""The browser and HTTP parts of signing in with a ChatGPT plan.

Signing in follows OpenAI's "Sign in with ChatGPT" flow for tools that run
on the user's own machine. In five steps:

1. We start a small web server that only this machine can reach
   (127.0.0.1, the "loopback" address), and print a link to it.
2. The link sends the browser on to OpenAI, where the person signs in and
   allows this tool to use their plan. The first time, OpenAI also
   registers the tool and issues it a client ID of its own.
3. OpenAI sends the browser back to our server with a one-time code.
4. We exchange the code for tokens. Only this program can do that: it holds
   a secret, the "PKCE verifier", which it has sent to nobody. OpenAI was
   given only the secret's fingerprint.
5. One of the tokens, the ID token, says who signed in. We check OpenAI's
   signature on it. A separate permission, the scope ``PLAN_SCOPE``, is
   what allows requests on the person's plan.

What this module holds, in the order of the file:

* ``NetworkError``, ``connection``, ``send``: one HTTP client per operation,
  network failures turned into messages a person can act on, and one
  careful retry. (The retry and its debug line are ``send``'s. Three small
  requests do without them and are sent directly: reading OpenAI's
  published settings, reading its signing keys, and ending a session.)
* ``PlanError``, ``check_response``, ``response_object``: reading OpenAI's
  replies and errors.
* ``Grant``, ``browser_grant``: steps 1 to 3.
* ``token_exchange``: step 4, and renewing a session later.
* ``verified_identity``: step 5.
* ``revoke``: ending a session at OpenAI.

Keeping the tokens on disk is the business of ``chatgpt_auth.py``, which also
builds the request that renews a session and asks which models an account may
use. The first two parts above serve more than signing in: every request on a
plan goes through them, the model's replies included (see
``agents/chatgpt_provider.py``), which is why ``PlanError`` speaks of the
limits of a plan.

Nothing here puts a token, a code or a raw reply from OpenAI into a message:
an error message may end up in a log that is shared.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import secrets
import socket
import ssl
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlencode, urlsplit

from semantic_agent.agents.provider import ProviderError
from semantic_agent.debug import DETAIL
from semantic_agent.errors import how_to_add_a_part

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs. The two libraries are optional extras, so they are
# imported inside the functions that need them.
if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import httpx2
    import jwt

# What this file writes down in debug mode (see debug.py).
#
# A rule for every line written here, at either level: it says which step
# was taken, with which host, and how it went. It never holds a token, a
# sign-in code, the sign-in link, the ID OpenAI issued to this tool, or the
# name of an account. A test signs in, chats and signs out in debug mode,
# and searches the logs for each of these.
log = logging.getLogger(__name__)

# Who signs people in, and who issues and signs the tokens.
ISSUER = "https://auth.openai.com"

# Where requests on a plan are sent. The tokens are issued for this address only.
RESOURCE = "https://api.openai.com/v1"

# The permission that allows requests on the person's ChatGPT plan. Being
# signed in is not enough: this must be among the granted scopes.
PLAN_SCOPE = "chatgpt.tokens.use.direct"

# Where the person sees and manages what this tool used of their plan.
USAGE_URL = "https://chatgpt.com/settings/usage"

# Two instructions that several messages end with.
INSTALL_HELP = how_to_add_a_part("the libraries for signing in with ChatGPT are", "chatgpt")
LOGIN_HELP = "run 'semantic-agent chatgpt login' to sign in with ChatGPT"

# How long we wait for the browser to come back from OpenAI, in seconds.
CALLBACK_TIMEOUT = 600


class NetworkError(ProviderError):
    """A connection to OpenAI failed before its result could be confirmed."""

    def __init__(self, message: str, *, before_send: bool = False) -> None:
        super().__init__(message)
        # True if the failure happened before the request went out. Then
        # OpenAI has seen nothing of it, and nothing was used up.
        self.before_send = before_send


def _socket_error(error: BaseException | None) -> OSError | None:
    """Return the operating system's error underneath ``error``, if there is one.

    The HTTP library wraps the system's error (no such host, connection
    refused, bad certificate) in its own. We follow the chain of causes
    down to it, because it says best what went wrong.
    """

    # The connection pool can suppress an explicit cause and retain it as context.
    # `seen` stops us if the chain ever leads back to an error we already looked at.
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError):
            return error
        error = error.__cause__ or error.__context__
    return None


def _network_detail(error: httpx2.RequestError) -> str:
    """Say in one sentence what went wrong with the network, and what to check."""

    import httpx2

    cause = _socket_error(error)
    if isinstance(cause, socket.gaierror):
        return "DNS lookup failed. Check this computer's DNS and any configured proxy hostname."
    if isinstance(cause, ssl.SSLCertVerificationError):
        return (
            "TLS certificate verification failed. Check this computer's trusted CA "
            "certificates, and SSL_CERT_FILE or SSL_CERT_DIR if set."
        )
    if isinstance(cause, ssl.SSLError):
        return "The TLS handshake failed. Check the HTTPS settings on this computer and its proxy."
    if isinstance(error, httpx2.ProxyError):
        return "The proxy rejected the connection. Check HTTPS_PROXY or ALL_PROXY in this shell."
    if isinstance(error, httpx2.ReadTimeout):
        return "Timed out waiting for the server's reply."
    if isinstance(error, httpx2.TimeoutException):
        return "The network request timed out. Check this computer's network and proxy settings."
    if isinstance(cause, ConnectionRefusedError):
        return "The connection was refused. Check this computer's network and proxy settings."
    if isinstance(error, (httpx2.ReadError, httpx2.WriteError, httpx2.RemoteProtocolError)):
        return "The connection was interrupted before a complete reply arrived."
    if isinstance(error, httpx2.DecodingError):
        return "The server's response could not be decoded."
    if isinstance(error, httpx2.SSEError):
        return "The server sent an unreadable or oversized event in the ChatGPT reply."
    # The raw exception can include request data or credentials from a proxy URL.
    return f"Check this computer's network and proxy settings ({type(error).__name__})."


@contextmanager
def connection(operation: str, endpoint: str) -> Iterator[httpx2.Client]:
    """Open an HTTP client for one operation, and close it when the ``with`` block ends.

    A failure of the network inside the block comes out as a ``NetworkError``
    whose message says what was being done, with which host, what went wrong
    and what to check.

    ``operation`` says what is being done, in words that complete "Could
    not ..."; ``endpoint`` is the address, of which only the host name is
    shown. Redirects are not followed: a token is sent to the address we
    name and to no other.

    Raises:
        ProviderError: if the HTTP library is not installed.
        NetworkError: if the client cannot be set up, or a request fails.
    """

    try:
        import httpx2
    except ImportError:
        raise ProviderError(INSTALL_HELP) from None
    # The beginning of every message about this operation.
    stage = f"Could not {operation} ({urlsplit(endpoint).hostname})."
    log.log(DETAIL, "connecting to %s, to %s", urlsplit(endpoint).hostname, operation)
    try:
        client = httpx2.Client(timeout=30, follow_redirects=False)
    except OSError:
        raise NetworkError(
            f"{stage} Could not load this computer's TLS trust settings. "
            "Check SSL_CERT_FILE or SSL_CERT_DIR if set.",
            before_send=True,
        ) from None
    except (httpx2.InvalidURL, ValueError):
        raise NetworkError(
            f"{stage} Invalid proxy configuration. Check HTTPS_PROXY and ALL_PROXY.",
            before_send=True,
        ) from None
    except ImportError:
        # The HTTP library raises this for a socks5:// proxy: it would need
        # a package that semantic-agent does not install.
        raise NetworkError(
            f"{stage} A SOCKS proxy is set, and semantic-agent cannot use one. "
            "Check HTTPS_PROXY and ALL_PROXY: use an HTTP proxy there, or none.",
            before_send=True,
        ) from None
    try:
        with client:
            yield client
    except httpx2.RequestError as error:
        # These three kinds of failure happen while connecting, so the
        # request itself never went out.
        before_send = isinstance(
            error, (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.ProxyError)
        )
        # `_network_detail` leaves out whatever the raw error could give away.
        detail = _network_detail(error)
        if before_send:
            log.debug("%s %s The request was not sent.", stage, detail)
        else:
            log.debug("%s %s The request may have been sent.", stage, detail)
        raise NetworkError(f"{stage} {detail}", before_send=before_send) from None


class PlanError(ProviderError):
    """OpenAI answered a request with an error.

    The message is chosen here, from OpenAI's name for the error and the HTTP
    status: what happened, and what to do. OpenAI's own text is never
    repeated. The name and the status are kept on the error, so that a
    caller can tell which error it was and act on it.
    """

    def __init__(self, code: str, status: int | None = None) -> None:
        self.code = code  # OpenAI's name for the error; empty if it gave none
        self.status = status  # the HTTP status; None for an error inside a stream

        # Choose the message. The order matters: the most telling sign first.
        if code == "subscription_sharing_usage_limit_exceeded":
            message = f"ChatGPT plan limit reached. Review your usage at {USAGE_URL}"
        elif status == 429:
            message = f"OpenAI is limiting ChatGPT requests. Try again later or check {USAGE_URL}"
        elif code == "subscription_sharing_user_not_eligible":
            message = "This account or workspace is ineligible for ChatGPT plan usage."
        elif status == 401 or code == "subscription_sharing_invalid_user":
            message = f"OpenAI declined this ChatGPT session. Please {LOGIN_HELP}."
        elif code == "subscription_sharing_usage_unavailable" or status == 503:
            message = "ChatGPT plan usage is temporarily unavailable. Try again later."
        elif code in ("invalid_grant", "invalid_client"):
            message = f"OpenAI declined the ChatGPT authorization. Please {LOGIN_HELP}."
        elif status == 403:
            message = "OpenAI denied access. Check your ChatGPT account and workspace permissions."
        else:
            message = "OpenAI declined the ChatGPT plan request"
            if status is not None:
                message += f" (HTTP {status})"
            message += ". Check the selected account, permissions and model."
        super().__init__(message)


def check_response(response: httpx2.Response) -> None:
    """Raise PlanError if OpenAI answered with an error; return quietly otherwise."""

    if response.is_success:
        return
    response.read()  # An error before a stream opens also has an ordinary HTTP body.
    try:
        body = response.json()
    except ValueError:
        body = {}
    error = body.get("error") if isinstance(body, dict) else None
    # OAuth errors carry a string. Responses errors carry an object with a code.
    code = error.get("code") if isinstance(error, dict) else error
    if isinstance(code, str) and code:
        log.debug(
            "OpenAI answered with status %d and the error code '%s'", response.status_code, code
        )
    else:
        log.debug("OpenAI answered with status %d and no error code", response.status_code)
    raise PlanError(code if isinstance(code, str) else "", response.status_code)


def response_object(response: httpx2.Response) -> dict[str, Any]:
    """Return the JSON object in a reply from OpenAI.

    Raises:
        PlanError: if OpenAI answered with an error.
        ProviderError: if the reply is not a JSON object.
    """

    check_response(response)
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ProviderError("OpenAI returned an unreadable response.")
    return data


def _can_retry(error: httpx2.TransportError, method: str) -> bool:
    """Say whether a failed request may safely be sent a second time."""

    import httpx2

    cause = _socket_error(error)
    # A certificate or TLS problem will be the same the second time.
    if isinstance(cause, ssl.SSLError):
        return False
    # So will a host name that does not exist. EAI_AGAIN is the one name
    # lookup failure that means "try again".
    if isinstance(cause, socket.gaierror) and cause.errno != socket.EAI_AGAIN:
        return False
    # A connect failure happens before the HTTP request goes out. Once sent, a
    # one-time code or rotating refresh token may already have been consumed.
    if isinstance(error, (httpx2.ConnectError, httpx2.ConnectTimeout)):
        return True
    return method == "GET" and isinstance(
        error, (httpx2.ReadError, httpx2.ReadTimeout, httpx2.RemoteProtocolError)
    )


def send(
    client: httpx2.Client, request: httpx2.Request, *, stream: bool = False
) -> httpx2.Response:
    """Send ``request`` and return the response, trying once more if that is safe.

    A second try is safe in two cases (see ``_can_retry``): the first never
    reached OpenAI, because the connection could not be made; or the request
    only reads (a GET) and broke off while the answer came. A request that
    may have arrived and changes something is not sent again: it may have
    used up a one-time code, or a refresh token.

    With ``stream=True`` the response comes back as soon as its first lines
    have arrived; the caller reads the rest, and closes the response.

    Raises:
        httpx2.TransportError: if the request fails and may not be sent
            again, or fails twice. ``connection`` turns it into a
            ``NetworkError``.
    """

    import httpx2

    started = time.monotonic()
    try:
        response = client.send(request, stream=stream)
    except httpx2.TransportError as error:
        if not _can_retry(error, request.method):
            raise
        log.debug(
            "a request to %s did not get through (%s): it is sent once more",
            request.url.host,
            type(error).__name__,
        )
        time.sleep(0.25)
        response = client.send(request, stream=stream)
    # The address is written without what follows a "?", and nothing of
    # what the request carries.
    log.log(
        DETAIL,
        "%s %s%s: status %d (%.2f s)",
        request.method,
        request.url.host,
        request.url.path,
        response.status_code,
        time.monotonic() - started,
    )
    return response


# `frozen=True` makes the object read-only after it is created.
# `repr=False` keeps a field out of the object's printed form, so that a
# secret cannot slip into a log or a traceback.
@dataclass(frozen=True)
class Grant:
    """What the browser brought back from OpenAI: enough to ask for tokens once."""

    client_id: str  # the ID OpenAI issued to this tool on this machine
    nonce: str = field(repr=False)  # a random value the ID token must repeat
    form: dict[str, str] = field(repr=False)  # the fields of the token request


def browser_grant(
    host_id: str,
    registered: str | None,
    show_link: Callable[[str, int], None],
    *,
    ask_consent: bool,
) -> Grant:
    """Show the person a link, and wait until their browser comes back from OpenAI.

    These are steps 1 to 3 of the sign-in (see the top of this file).

    ``host_id`` names this installation. ``registered`` is the client ID
    from an earlier sign-in, or None for a first one, which registers the
    tool. ``show_link`` is given the link and the port, and shows them to
    the person. ``ask_consent`` asks OpenAI to show its permission page again.

    Raises:
        ProviderError: if the local server cannot be started, the person
            declines or does not come back in time, or what comes back does
            not fit this sign-in.
    """

    # Four random values, made new for every sign-in:
    #   verifier   the secret that proves, at the token exchange, that we
    #              are the program that started this sign-in (PKCE). OpenAI
    #              is sent only its SHA-256 fingerprint, the "challenge".
    #   state      comes back with the browser; a callback without it is
    #              not an answer to this sign-in.
    #   nonce      must come back inside the ID token.
    #   start_path the address of our link, so that it cannot be guessed.
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    start_path = "/login/" + secrets.token_urlsafe(16)

    # What OpenAI sent back with the browser. Empty until the callback arrives.
    callback: dict[str, str] = {}

    class Callback(BaseHTTPRequestHandler):
        """Answers the two requests our local server expects, and no others."""

        timeout = 2  # seconds a browser may take to send its request

        def do_GET(self) -> None:
            path = urlsplit(self.path)
            # The printed link: send the browser on to OpenAI.
            if self.path == start_path:
                log.log(DETAIL, "the browser opened the sign-in link: it is sent on to OpenAI")
                self.send_response(302)
                self.send_header("Location", authorize_url)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            # Anything else than the way back from OpenAI is not for us.
            if path.path != "/auth/callback":
                log.log(DETAIL, "the listener was asked for something it does not serve: 404")
                self.send_error(404)
                return
            # The way back. It must carry our `state`, and every field once
            # only; otherwise it is not the answer to this sign-in, and we
            # go on waiting for the real one.
            query = parse_qs(path.query, keep_blank_values=True)
            if query.get("state") != [state] or any(len(values) != 1 for values in query.values()):
                log.debug(
                    "a callback arrived that is not the answer to this sign-in (another "
                    "state, or a field given twice): answered 400, still waiting"
                )
                self.send_error(400, "Invalid sign-in callback")
                return
            callback.update({key: values[0] for key, values in query.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Return to the semantic-agent terminal to finish signing in.\n")

        def end_headers(self) -> None:
            # Added to every answer: the browser must not keep these pages,
            # nor tell the next site where it came from.
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def log_message(self, *_args: object) -> None:
            pass  # The default request log would include the authorization code.

    # Port 0 lets the operating system pick a free port.
    try:
        server = HTTPServer(("127.0.0.1", 0), Callback)
    except OSError:
        raise ProviderError(
            "Cannot open the local callback listener for ChatGPT sign-in."
        ) from None
    with server:
        origin = f"http://127.0.0.1:{server.server_port}"
        redirect = origin + "/auth/callback"
        params = {
            "client_id": registered or "dynamic_agent_client",
            "ext_agent_host_id": host_id,
            "response_type": "code",
            "redirect_uri": redirect,
            "scope": f"openid profile email offline_access resource.invoke {PLAN_SCOPE}",
            "resource": RESOURCE,
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": challenge.decode().rstrip("="),
        }
        if registered is None:
            params["agent_name_hint"] = "semantic-agent"
        elif ask_consent:
            params["prompt"] = "consent"
        # The address the browser is sent on to. It holds nothing secret:
        # anyone who can open the printed link can read it. (So nothing of a
        # saved session is put into it to say which account is meant; on a
        # returning sign-in OpenAI shows its own choice of accounts.)
        authorize_url = f"{ISSUER}/api/accounts/authorize?{urlencode(params)}"
        show_link(origin + start_path, server.server_port)
        if registered is None:
            kind = "a first sign-in on this machine"
        else:
            kind = "a sign-in for a registration saved before"
        log.debug(
            "the sign-in link is shown (%s); waiting for the browser to come back from "
            "OpenAI, on 127.0.0.1 port %d, for at most %d s",
            kind,
            server.server_port,
            CALLBACK_TIMEOUT,
        )

        # Serve one request at a time until the callback has arrived or
        # time is up. The short timeout lets us look at the clock between
        # requests.
        waiting_since = time.monotonic()
        deadline = waiting_since + CALLBACK_TIMEOUT
        server.timeout = 0.5
        while not callback:
            if time.monotonic() >= deadline:
                log.debug("nobody came back within %d s: the sign-in is given up", CALLBACK_TIMEOUT)
                raise ProviderError(f"ChatGPT sign-in timed out. Please {LOGIN_HELP}.")
            server.handle_request()
        log.debug(
            "the browser came back from OpenAI after %.1f s", time.monotonic() - waiting_since
        )

    # The browser is back. Check what it brought before using any of it.
    if "error" in callback:
        log.debug("it came back with an error: the sign-in was declined or cancelled")
        raise ProviderError("ChatGPT sign-in was declined or cancelled.")
    # A first sign-in comes back with the newly issued client ID; a later
    # one must come back with the ID it went out with.
    client_id = callback.get("client_id", registered)
    if not client_id or client_id == "dynamic_agent_client" or not callback.get("code"):
        log.debug("it came back without a registration, or without a sign-in code")
        raise ProviderError(
            "OpenAI did not finish registering semantic-agent on this machine. "
            "Try signing in again."
        )
    if registered is not None and registered != client_id:
        log.debug("it came back with another registration than the one it went out with")
        raise ProviderError("OpenAI returned a different registration. Start sign-in again.")
    if registered is None:
        log.debug("it brought a one-time sign-in code, and a registration issued just now")
    else:
        log.debug("it brought a one-time sign-in code, for the registration it went out with")
    return Grant(
        client_id,
        nonce,
        {
            "grant_type": "authorization_code",
            "code": callback["code"],
            "code_verifier": verifier,
            "redirect_uri": redirect,
            "client_id": client_id,
            "resource": RESOURCE,
        },
    )


def token_exchange(form: dict[str, str]) -> dict[str, Any]:
    """Send a token request to OpenAI and return its reply.

    ``form`` holds the fields of the request: either the one-time code of a
    sign-in (``Grant.form``), or a refresh token, to renew a session.

    Raises:
        PlanError: if OpenAI refuses.
        NetworkError: if OpenAI cannot be reached.
    """

    endpoint = f"{ISSUER}/api/accounts/oauth/token"
    if form["grant_type"] == "refresh_token":
        operation = "renew the saved ChatGPT session"
    else:
        operation = "exchange the sign-in code"
    started = time.monotonic()
    with connection(operation, endpoint) as client:
        data = response_object(send(client, client.build_request("POST", endpoint, data=form)))
    log.debug("OpenAI answered the request to %s (%.2f s)", operation, time.monotonic() - started)
    # The names of the fields only: their values are the tokens.
    log.log(
        DETAIL,
        "its reply has these fields (their values are not written): %s",
        ", ".join(sorted(data)),
    )
    return data


def _issuer_endpoint(client: httpx2.Client, name: str) -> str:
    """Look an address up in OpenAI's published sign-in settings.

    OpenAI publishes where its signing keys and its other services are. We
    use an address from there only if the settings name OpenAI as their
    issuer and the address is at OpenAI too.
    """

    metadata = response_object(client.get(f"{ISSUER}/.well-known/openid-configuration"))
    if metadata.get("issuer") != ISSUER:
        raise ProviderError(
            "OpenAI's published sign-in settings do not name OpenAI as the one who signs "
            "people in, so they are not used. Check whether a network proxy is changing "
            "what OpenAI sends."
        )
    endpoint = metadata.get(name)
    if not isinstance(endpoint, str) or not endpoint.startswith(ISSUER + "/"):
        raise ProviderError(
            f"OpenAI's published sign-in settings give no usable address for '{name}'. "
            "Check whether a network proxy is changing what OpenAI sends."
        )
    log.log(DETAIL, "OpenAI's published sign-in settings were read: its %s is %s", name, endpoint)
    return endpoint


def _identity_error(detail: str) -> ProviderError:
    """Make the error for an ID token that cannot be trusted; ``detail`` says why."""

    # The explanation can be shared for troubleshooting. Keep tokens and claim values private.
    log.debug("the identity returned by OpenAI could not be verified: %s", detail)
    return ProviderError(f"Could not verify the identity returned by OpenAI. {detail}")


def _signing_key(kid: str) -> jwt.PyJWK:
    """Fetch the public key that OpenAI signed an ID token with.

    ``kid`` is the key's identifier, which the token names in its header.
    """

    import jwt

    with connection("fetch OpenAI's sign-in settings and signing keys", ISSUER) as client:
        endpoint = _issuer_endpoint(client, "jwks_uri")
        # A cached list can predate a new signing key. Ask for revalidation once on a miss.
        for headers in ({}, {"Cache-Control": "no-cache"}):
            data = response_object(client.get(endpoint, headers=headers))
            try:
                keys = jwt.PyJWKSet.from_dict(data)
            except (jwt.PyJWTError, TypeError, ValueError):
                raise _identity_error("OpenAI's published key list could not be read.") from None
            try:
                key = keys[kid]
            except KeyError:
                log.debug(
                    "the key that signed the identity token is not in the list OpenAI "
                    "published: the list is asked for again, past any stored copy"
                )
                continue
            if (
                key.key_type != "RSA"
                or key.public_key_use not in (None, "sig")
                or key.algorithm_name != "RS256"
            ):
                raise _identity_error(
                    "OpenAI's key for this token is not of the kind that signs identity tokens."
                )
            log.log(DETAIL, "the key that signed the identity token is in OpenAI's published list")
            return key
    raise _identity_error(
        "OpenAI's published keys do not include the one that signed the identity token. "
        "Try again in a moment."
    )


def verified_identity(id_token: str, grant: Grant) -> tuple[str, str]:
    """Check an ID token, and return who signed in.

    The token is believed only if OpenAI signed it, it is made out to the
    registration of ``grant``, it is valid at this moment, and it repeats
    the random value of this very sign-in (so that a token from another
    attempt cannot be passed off as this one's).

    Returns:
        OpenAI's identifier of the account, and what to call the account
        when showing it: its e-mail address if OpenAI has verified it, the
        identifier otherwise.

    Raises:
        ProviderError: if a library is not installed, or the token fails
            one of the checks; the message says which.
    """

    try:
        import jwt
    except ImportError:
        raise ProviderError(INSTALL_HELP) from None
    try:
        header = jwt.get_unverified_header(id_token)
    except (jwt.PyJWTError, TypeError, ValueError):
        raise _identity_error("The identity token could not be read.") from None
    if header.get("alg") != "RS256":
        raise _identity_error("The identity token is signed in a way this tool does not accept.")
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid:
        raise _identity_error("The identity token does not say which key signed it.")
    key = _signing_key(kid)

    # Check the signature and the standard fields in one go: who issued the
    # token, whom it is for, and that it is valid now (with five seconds of
    # allowance for clocks that differ).
    try:
        claims = jwt.decode(
            id_token,
            key,
            algorithms=["RS256"],
            audience=grant.client_id,
            issuer=ISSUER,
            options={"require": ["iss", "aud", "sub", "exp", "iat", "nonce"]},
            leeway=5,
        )
    except jwt.MissingRequiredClaimError as error:
        raise _identity_error(f"The identity token lacks the field '{error.claim}'.") from None
    except (jwt.ExpiredSignatureError, jwt.ImmatureSignatureError) as error:
        timing = (
            "has expired" if isinstance(error, jwt.ExpiredSignatureError) else "is not valid yet"
        )
        raise _identity_error(
            f"The identity token {timing}. Check the clock of this computer (date -u), "
            "then sign in again."
        ) from None
    except jwt.InvalidIssuerError:
        raise _identity_error("The identity token was not issued by OpenAI.") from None
    except jwt.InvalidAudienceError:
        raise _identity_error("The identity token was not made out to this registration.") from None
    except jwt.InvalidSignatureError:
        raise _identity_error("The identity token is not signed with OpenAI's key.") from None
    except jwt.exceptions.InvalidSubjectError:
        raise _identity_error("The identity token does not name an account.") from None
    except (jwt.PyJWTError, TypeError, ValueError, OverflowError) as error:
        raise _identity_error(
            f"The identity token cannot be read ({type(error).__name__})."
        ) from None

    # Three checks the library does not make for us. The nonce ties the
    # token to this very sign-in. The "authorized party" must be this tool
    # whenever the token names one, or is meant for several audiences.
    if claims["nonce"] != grant.nonce:
        raise _identity_error(
            "The identity token belongs to another sign-in than this one. "
            "Start signing in again, and use the new link."
        )
    if isinstance(claims["aud"], list) and len(claims["aud"]) > 1 and "azp" not in claims:
        raise _identity_error(
            "The identity token is made out to several programs and does not say "
            "which of them asked for it."
        )
    if claims.get("azp", grant.client_id) != grant.client_id:
        raise _identity_error("The identity token was asked for by another program than this one.")
    subject = claims["sub"]
    if not isinstance(subject, str) or not subject:
        raise _identity_error("The identity token does not name an account.")
    # What to call the account when showing it: its e-mail address if
    # OpenAI has verified it, and the account identifier otherwise.
    log.debug(
        "the identity token is verified: OpenAI's signature, the issuer, this registration, "
        "the time and this sign-in all fit"
    )
    email = claims.get("email") if claims.get("email_verified") is True else None
    if isinstance(email, str) and email:
        return subject, email
    return subject, subject


def revoke(client_id: str, refresh_token: str) -> None:
    """Ask OpenAI to end the session that ``refresh_token`` renews.

    If OpenAI cannot be reached, or answers that it is in trouble itself (a
    status of 500 or more), it is asked once more after a moment.

    Raises:
        NetworkError, PlanError: if OpenAI did not confirm. The caller
            removes its own copy of the tokens either way (see ``sign_out``
            in ``chatgpt_auth.py``).
    """

    try:
        _revoke_once(client_id, refresh_token)
    except (NetworkError, PlanError) as error:
        if isinstance(error, PlanError) and (error.status is None or error.status < 500):
            raise
        log.debug("OpenAI did not confirm the end of the session: it is asked once more")
        time.sleep(0.25)
        _revoke_once(client_id, refresh_token)
    log.debug("OpenAI confirmed the end of the session")


def _revoke_once(client_id: str, refresh_token: str) -> None:
    """Ask OpenAI once to end the session that ``refresh_token`` renews."""

    with connection("revoke ChatGPT access", ISSUER) as client:
        endpoint = _issuer_endpoint(client, "revocation_endpoint")
        check_response(
            client.post(
                endpoint,
                data={
                    "client_id": client_id,
                    "token": refresh_token,
                    "token_type_hint": "refresh_token",
                },
            )
        )
