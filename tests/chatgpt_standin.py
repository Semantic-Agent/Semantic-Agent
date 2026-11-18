"""A stand-in for OpenAI's side of signing in with a ChatGPT plan, for the tests.

No test may reach OpenAI: it would need a real account, and it would use a
real plan. So the tests of ``test_chatgpt.py`` run the program's own code
all the way, its HTTP client included, and replace only what is on OpenAI's
side by one object of the class below, ``PlanServer``.

It plays three parts:

* **The person's browser** (``browser``). It follows the sign-in link that
  the program prints, "signs in", and comes back to the program's callback
  address, as a real browser would after OpenAI's page. The program's little
  web server on 127.0.0.1 is real; the browser's requests to it are real
  HTTP requests.
* **OpenAI's sign-in service**, ``auth.openai.com`` (``_sign_in_service``):
  its published settings, its signing keys, the token exchange, renewing a
  session, and ending one.
* **OpenAI's model service**, ``api.openai.com`` (``_model_service``): the
  list of models, and replies to a conversation.

The fixture ``plan`` in ``test_chatgpt.py`` makes every request that the
program sends to the two OpenAI hosts arrive at ``PlanServer.handle``.

A test steers the stand-in by setting its attributes before it acts (to make
OpenAI decline, sign with another key, leave something out), and afterwards
reads what the stand-in recorded (``requests``, ``authorization``,
``refreshes``, ``visits``). The attributes are explained where they are set,
in ``__init__``.

Identity tokens are signed with an RSA key made for the test, and the
stand-in publishes the matching public key, so the program's signature check
is the real one.
"""

import base64
import hashlib
import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from semantic_agent import chatgpt_oauth as oauth


class PlanServer:
    """OpenAI, as far as signing in and using a plan are concerned. See the top of this file."""

    def __init__(self) -> None:
        # ----- how this OpenAI behaves; a test changes these -----

        # The key the published key list belongs to, and the key identity
        # tokens are really signed with. A test that sets another
        # `signing_key` gets tokens whose signature does not check out.
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.signing_key = self.key
        # The key identifier written into a token's header. None leaves it out.
        self.token_kid: str | None = "key"
        # Where the published settings say the signing keys are.
        self.jwks_uri = f"{oauth.ISSUER}/keys/sign-in"
        # True: the key list is out of date until it is asked for afresh.
        self.stale_keys = False
        # The client ID issued to a tool that signs in for the first time.
        self.new_client_id = "issued-id"
        # False: a renewal's reply carries no new refresh token.
        self.rotates_refresh_token = True
        # True: the browser first comes back with a wrong `state`.
        self.try_wrong_state = False
        # False: nobody opens the link that the terminal prints.
        self.follow_links = True
        # The permissions that are granted.
        self.scope = f"openid profile email offline_access resource.invoke {oauth.PLAN_SCOPE}"
        # Fields of the identity token to replace; None removes a field.
        self.claims: dict[str, Any] = {}
        # True: the person says no on OpenAI's page.
        self.decline = False
        # An error code to answer a renewal with, in place of new tokens.
        self.refresh_error = ""
        # The HTTP status that ending a session is answered with.
        self.revoke_status = 200
        # The events of the replies to come from the model, one list per reply.
        self.streams: list[list[dict[str, Any]]] = []
        # Replies, or failures, to give once for a path, in place of the usual one.
        self.overrides: dict[str, list[httpx2.RequestError | httpx2.Response]] = {}

        # ----- what happened; a test reads these -----

        # The fields of the last sign-in request the browser was sent to OpenAI with.
        self.authorization: dict[str, str] = {}
        # How often a session was renewed.
        self.refreshes = 0
        # Every request the program sent to OpenAI, in order.
        self.requests: list[httpx2.Request] = []
        # The browser's visits. Each gives the HTTP statuses the program's
        # callback answered with. They run beside the test, because the
        # program is waiting for the browser while the browser calls it.
        self.browsers = ThreadPoolExecutor(max_workers=1)
        self.visits: list[Future[list[int]]] = []

    # ---------------------------------------------------------------------
    # The person's browser
    # ---------------------------------------------------------------------

    def browser(self, url: str) -> list[int]:
        """Follow the sign-in link ``url``, as the person's browser would.

        Returns:
            The HTTP statuses the program's callback answered with.
        """

        # The link points to the program's own server on this machine.
        start = urlsplit(url)
        assert start.scheme == "http" and start.hostname == "127.0.0.1" and not start.query

        # That server sends the browser on to OpenAI's sign-in page.
        landing = httpx2.get(url, trust_env=False, follow_redirects=False)
        assert landing.status_code == 302 and landing.headers["Cache-Control"] == "no-store"
        parts = urlsplit(landing.headers["Location"])
        assert (
            f"{parts.scheme}://{parts.netloc}{parts.path}"
            == f"{oauth.ISSUER}/api/accounts/authorize"
        )
        self.authorization = {key: values[0] for key, values in parse_qs(parts.query).items()}
        redirect = self.authorization["redirect_uri"]
        assert redirect == f"http://{start.netloc}/auth/callback"

        # "The person signs in." OpenAI then sends the browser back to the
        # program with a one-time code, or with an error if they said no.
        params = {"state": self.authorization["state"], "code": "one-time-code"}
        if self.authorization["client_id"] == "dynamic_agent_client":
            params["client_id"] = self.new_client_id
        if self.decline:
            params = {"error": "access_denied", "state": params["state"]}

        statuses = []
        if self.try_wrong_state:
            wrong = dict(params, state="unrelated", code="unrelated-code")
            rejected = httpx2.get(f"{redirect}?{urlencode(wrong)}", trust_env=False)
            statuses.append(rejected.status_code)
        accepted = httpx2.get(f"{redirect}?{urlencode(params)}", trust_env=False)
        statuses.append(accepted.status_code)
        return statuses

    # ---------------------------------------------------------------------
    # OpenAI's two services
    # ---------------------------------------------------------------------

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Answer a request that the program sent to OpenAI."""

        self.requests.append(request)

        # A test may have queued a reply, or a failure, for this path.
        replies = self.overrides.get(request.url.path)
        if replies:
            reply = replies.pop(0)
            if isinstance(reply, httpx2.RequestError):
                raise reply
            return reply

        if request.url.host == "auth.openai.com":
            return self._sign_in_service(request)
        return self._model_service(request)

    def _sign_in_service(self, request: httpx2.Request) -> httpx2.Response:
        """auth.openai.com: signing keys, published settings, ending a session, tokens."""

        # The list of public keys that identity tokens are signed with.
        if str(request.url) == self.jwks_uri:
            jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
            stale = self.stale_keys and request.headers.get("Cache-Control") != "no-cache"
            kid = "retired-key" if stale else "key"
            return httpx2.Response(200, json={"keys": [dict(jwk, kid=kid, use="sig", alg="RS256")]})

        # The published settings: where the keys are, and where a session is ended.
        if request.url.path.endswith("/openid-configuration"):
            return httpx2.Response(
                200,
                json={
                    "issuer": oauth.ISSUER,
                    "jwks_uri": self.jwks_uri,
                    "revocation_endpoint": f"{oauth.ISSUER}/api/accounts/oauth/revoke",
                },
            )

        # Ending a session.
        if request.url.path.endswith("/revoke"):
            assert parse_qs(request.content.decode())["token_type_hint"] == ["refresh_token"]
            return httpx2.Response(self.revoke_status)

        # Everything else must be a request for tokens.
        assert request.url.path == "/api/accounts/oauth/token"
        return self._token_reply(request)

    def _token_reply(self, request: httpx2.Request) -> httpx2.Response:
        """Answer a request for tokens: a renewal, or the exchange of a one-time code."""

        form = {key: values[0] for key, values in parse_qs(request.content.decode()).items()}
        expected_id = self.authorization["client_id"]
        if expected_id == "dynamic_agent_client":
            expected_id = self.new_client_id
        assert form["client_id"] == expected_id and form["resource"] == oauth.RESOURCE

        tokens = {
            "access_token": "plan-access",
            "refresh_token": "plan-refresh",
            "token_type": "Bearer",
            "expires_in": 3600,
            "scope": self.scope,
        }
        # Without "offline_access" the tool may not stay signed in: no refresh token.
        if "offline_access" not in self.scope.split():
            del tokens["refresh_token"]

        # A renewal.
        if form["grant_type"] == "refresh_token":
            self.refreshes += 1
            assert form["refresh_token"] == "plan-refresh"
            if self.refresh_error:
                return httpx2.Response(400, json={"error": self.refresh_error})
            if not self.rotates_refresh_token:
                del tokens["refresh_token"]
                return httpx2.Response(200, json=dict(tokens, access_token="renewed"))
            return httpx2.Response(
                200, json=dict(tokens, access_token="renewed", refresh_token="rotated")
            )

        # The exchange of the one-time code. The code must be the one the
        # browser brought back, and the secret the program sends now must
        # have the fingerprint it sent with the sign-in request (PKCE).
        assert form["grant_type"] == "authorization_code" and form["code"] == "one-time-code"
        assert form["redirect_uri"] == self.authorization["redirect_uri"]
        digest = hashlib.sha256(form["code_verifier"].encode()).digest()
        assert (
            base64.urlsafe_b64encode(digest).decode().rstrip("=")
            == self.authorization["code_challenge"]
        )
        return httpx2.Response(200, json=dict(tokens, id_token=self._identity_token(form)))

    def _identity_token(self, form: dict[str, str]) -> str:
        """Make and sign the identity token that says who signed in."""

        now = int(time.time())
        claims = {
            "sub": "user-1",
            "email": "reader@example.org",
            "email_verified": True,
            "iss": oauth.ISSUER,
            "aud": form["client_id"],
            "iat": now,
            "exp": now + 3600,
            "nonce": self.authorization["nonce"],
            **self.claims,  # what the test wants to be different
        }
        return jwt.encode(
            {name: value for name, value in claims.items() if value is not None},
            self.signing_key,
            algorithm="RS256",
            headers={"kid": self.token_kid} if self.token_kid is not None else None,
        )

    def _model_service(self, request: httpx2.Request) -> httpx2.Response:
        """api.openai.com: the models of the account, and replies to a conversation."""

        assert request.url.host == "api.openai.com"
        assert request.headers["Authorization"] == "Bearer plan-access"

        # The models the account may use: two to choose from, and one that is
        # not meant to be listed.
        if request.url.path == "/v1/models":
            return httpx2.Response(
                200,
                json={
                    "models": [
                        {"slug": "hidden", "visibility": "hide"},
                        {"slug": "plan-model", "display_name": "Test model", "visibility": "list"},
                        {
                            "slug": "other-model",
                            "display_name": "Other model",
                            "visibility": "list",
                        },
                    ]
                },
            )

        # A turn of a conversation: answer with the next reply a test prepared,
        # as a stream of events.
        assert request.method == "POST" and request.url.path == "/v1/responses"
        rows = self.streams.pop(0)
        stream = "".join(f"data: {json.dumps(row)}\n\n" for row in rows)
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

    def reply(self, item: dict[str, Any]) -> None:
        """Prepare the model's next reply: one item, then the event that completes it."""

        self.streams.append(
            [
                {"type": "response.output_item.done", "output_index": 0, "item": item},
                {
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "output": [],
                        "model": "plan-model",
                        "usage": {"input_tokens": 23, "output_tokens": 5},
                    },
                },
            ]
        )
