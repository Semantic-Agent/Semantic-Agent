"""Tests for signing in with ChatGPT and using a ChatGPT plan from the terminal.

Nothing here reaches OpenAI. The program's own code runs all the way, its
HTTP client and its little sign-in server included; only OpenAI's side is
played by a stand-in, ``PlanServer`` in ``chatgpt_standin.py``. That file
explains what the stand-in does and how a test steers it.

Every test asks for the ``plan`` fixture below, which puts the stand-in in
place and gives the test a private folder for the saved sign-in.

The tests are in six groups:

1. the whole way through: sign in, chat, reopen the chat, run an agent;
2. signing in: what is checked before a sign-in is believed;
3. showing the sign-in link: on a desktop, over SSH, and when nobody opens it;
4. the saved session: renewing it, ending it, where it is kept;
5. talking to the model: networks that fail, and replies that are cut
   short or arrive in an unexpected form;
6. changing the plan's model inside a chat.

Two words used throughout: the **access token** is sent with requests and
runs out after an hour; the **refresh token** fetches a new one. In these
tests they are the texts "plan-access" and "plan-refresh"; after a renewal,
"renewed" and "rotated".
"""

import json
import re
import socket
import ssl
import stat
import subprocess
import sys
import time
import webbrowser
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import DEVNULL
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import httpx2
import pytest
import typer
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import ValidationError
from typer.testing import CliRunner

from chatgpt_standin import PlanServer
from conftest import write_models_file
from semantic_agent import chatgpt_auth as auth
from semantic_agent import chatgpt_oauth as oauth
from semantic_agent import cli_login, debug, lock
from semantic_agent.agents import AGENTS, Exchange, ProviderError, ToolAnswer, ToolCall
from semantic_agent.agents.chatgpt_provider import ChatGPTConversation, ChatGPTProvider
from semantic_agent.agents.provider import UNREADABLE_CALL
from semantic_agent.cli import app
from semantic_agent.settings import ModelConfig
from semantic_agent.system import load_system_config, system_config_path, system_models_path
from semantic_agent.workspace import write_manifest

runner = CliRunner()

# What another program runs to hold the lock of the saved sign-in: take the
# lock on the file named on its command line, say so, and keep it until its
# input is closed.
HOLD_THE_LOCK = """
import fcntl
import sys

with open(sys.argv[1], "a") as lock_file:
    fcntl.flock(lock_file, fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.read()
"""


# ---------------------------------------------------------------------------
# Setting up
# ---------------------------------------------------------------------------


@pytest.fixture
def plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[PlanServer]:
    """Put the stand-in for OpenAI in place, and give the test a private sign-in folder.

    After the test, every visit the stand-in's browser made must have ended
    with the program's callback answering 200.
    """

    # The saved sign-in goes into the test's own folder, not the developer's.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "private"))
    # No API key: what a test does must work on the plan alone.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.example.org/v1")
    # A plain terminal: not reached over SSH, and without a desktop.
    for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli_login, "platform", "linux")

    server = PlanServer()
    send_http = httpx2.HTTPTransport.handle_request

    def route(transport: httpx2.HTTPTransport, request: httpx2.Request) -> httpx2.Response:
        # Requests to this machine are real: they go to the program's own
        # sign-in server. Everything else would go to OpenAI, and goes to
        # the stand-in.
        if request.url.host == "127.0.0.1":
            return send_http(transport, request)
        return server.handle(request)

    # Exercise the CLI's HTTP client and error handling. Only OpenAI is a stand-in.
    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", route)
    monkeypatch.setattr(oauth, "CALLBACK_TIMEOUT", 5)
    echo = typer.echo

    def see_output(message: object = None, *args: Any, **kwargs: Any) -> None:
        # Whatever the program prints is printed. When it prints the
        # sign-in link, the stand-in's browser follows it, as the person would.
        echo(message, *args, **kwargs)
        if (
            isinstance(message, str)
            and message.startswith("http://127.0.0.1:")
            and server.follow_links
        ):
            server.visits.append(server.browsers.submit(server.browser, message))

    def unexpected_browser(*args: object, **kwargs: object) -> bool:
        pytest.fail("This terminal should only display the sign-in link.")

    monkeypatch.setattr(typer, "echo", see_output)
    monkeypatch.setattr(webbrowser, "open", unexpected_browser)
    monkeypatch.setattr(cli_login, "Popen", unexpected_browser)
    try:
        yield server
    finally:
        server.browsers.shutdown()
        for visit in server.visits:
            assert visit.result()[-1] == 200


def login(selection: str = "1\n") -> str:
    """Run ``semantic-agent chatgpt login`` to the end and return what it printed.

    ``selection`` is what the person types at the questions. The usual
    answer "1" chooses the first model offered.
    """

    result = runner.invoke(app, ["chatgpt", "login"], input=selection)
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def new_chat() -> ChatGPTConversation:
    """Begin a conversation on the plan, as the chat and the agent loop do."""

    return ChatGPTProvider("plan-model").start("Test", [])


def accounts_file(tmp_path: Path) -> Path:
    """Return the path of the file that holds the saved sign-in in a test."""

    return tmp_path / "private/semantic-agent/chatgpt/accounts.json"


def let_the_access_token_run_out(path: Path) -> None:
    """Change the saved sign-in so that its access token has expired."""

    data = json.loads(path.read_text())
    data["registrations"]["issued-id"]["tokens"]["expires_at"] = 0
    path.write_text(json.dumps(data))


def model_requests(plan: PlanServer) -> list[httpx2.Request]:
    """Return the requests that were sent to the model, in order."""

    return [request for request in plan.requests if request.url.path == "/v1/responses"]


def tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """A reply item in which the model calls one of our tools."""

    return {
        "type": "function_call",
        "namespace": "semantic_agent",
        "name": name,
        "call_id": "call-1",
        "arguments": json.dumps(arguments),
    }


def message(text: str) -> dict[str, Any]:
    """A reply item in which the model says something."""

    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


# ---------------------------------------------------------------------------
# 1. The whole way through
# ---------------------------------------------------------------------------


def test_browser_login_through_chat_resume_and_an_agent_run(
    plan: PlanServer, tmp_path: Path
) -> None:
    project = tmp_path / "library-project"
    write_manifest(project, '[ontologies.library]\nsource = "library.ttl"\n')
    (project / "library.ttl").write_text(
        "<https://example.org/Book> a <http://www.w3.org/2002/07/owl#Class> .\n"
    )

    # Sign in and choose the model. The sign-in request asks for the plan's
    # permission, and the model is saved in the system settings.
    selection = login()
    assert "Test model (plan-model)" in selection and "hidden" not in selection
    assert plan.authorization["code_challenge_method"] == "S256"
    assert plan.authorization["agent_name_hint"] == "semantic-agent"
    assert oauth.PLAN_SCOPE in plan.authorization["scope"].split()
    assert load_system_config().models["chatgpt"].provider == "chatgpt"

    # A chat in which the model calls a tool and then answers.
    plan.reply(tool_call("list_ontologies", {}))
    plan.reply(message("The library has one class."))
    cmd = ["chat", "--plain", "--project", str(project), "--model", "chatgpt"]
    chat = runner.invoke(app, cmd, input="Which ontologies are here?\n/quit\n")
    assert chat.exit_code == 0, (chat.output, chat.exception)
    assert "Using ChatGPT plan · reader@example.org · plan-model" in chat.output
    assert "The library has one class." in chat.output
    # The first request declared our tools; the second carried the tool's answer.
    first, second = [json.loads(request.content) for request in model_requests(plan)]
    assert first["store"] is False and first["stream"] is True and first["instructions"]
    tools = first["tools"][0]
    assert tools["type"] == "namespace" and tools["name"] == "semantic_agent"
    assert "list_ontologies" in [tool["name"] for tool in tools["tools"]]
    answer = second["input"][-1]
    assert answer["type"] == "function_call_output" and answer["call_id"] == "call-1"
    assert "library: 1 classes" in answer["output"]
    (record,) = (project / ".semantic-space/runs").glob("*.json")
    assert json.loads(record.read_text())["steps"][0]["input_tokens"] == 23

    # The chat is reopened: the model is handed what was said and done before.
    plan.reply(message("You asked about the library."))
    resumed = runner.invoke(app, [*cmd, "--continue"], input="What did I ask?\n/quit\n")
    assert resumed.exit_code == 0 and "You asked about the library." in resumed.output
    history = json.loads(plan.requests[-1].content)["input"]
    assert (
        answer in history
        and {"role": "assistant", "content": "The library has one class."} in history
    )

    # An agent run on the same plan.
    plan.reply(tool_call("finish", {"answer": "A library.", "terms": []}))
    agent = runner.invoke(
        app,
        [
            "agent",
            "run",
            "explorer",
            "What is here?",
            "--model",
            "chatgpt",
            "--project",
            str(project),
        ],
    )
    assert agent.exit_code == 0, (agent.output, agent.exception)
    assert "Finished." in agent.output and "Using ChatGPT plan" in agent.output

    # No token was written into the project or the settings, or printed.
    for file in [*project.rglob("*.json"), system_models_path()]:
        assert "plan-access" not in file.read_text() and "plan-refresh" not in file.read_text()
    assert "plan-access" not in selection + chat.output + agent.output


@pytest.mark.parametrize("field", ["api_key_env", "base_url", "max_tokens"])
def test_plan_config_refuses_api_key_routing_and_unsupported_options(field: str) -> None:
    with pytest.raises(ValidationError, match="omit base_url"):
        ModelConfig.model_validate(
            {
                "provider": "chatgpt",
                "model": "plan-model",
                field: 512 if field == "max_tokens" else "unused",
            }
        )


# ---------------------------------------------------------------------------
# 2. Signing in: what is checked before a sign-in is believed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "value", "reason"),
    [
        ("iss", "other issuer", "was not issued by OpenAI"),
        ("aud", "other client", "was not made out to this registration"),
        ("aud", ["issued-id", "another client"], "made out to several programs"),
        ("azp", "other party", "asked for by another program"),
        ("exp", 1, "has expired"),
        ("iat", 4_102_444_800, "not valid yet"),
        ("nonce", "wrong nonce", "belongs to another sign-in"),
        ("nonce", None, "lacks the field 'nonce'"),
        ("sub", "", "does not name an account"),
        ("sub", 123, "does not name an account"),
    ],
)
def test_identity_must_match_this_sign_in(
    plan: PlanServer, claim: str, value: object, reason: str
) -> None:
    # The identity token has one field that is wrong.
    plan.claims[claim] = value

    result = runner.invoke(app, ["chatgpt", "login"])

    # The sign-in is refused with the reason, and without quoting the wrong value.
    assert result.exit_code == 1 and reason in result.output
    if isinstance(value, str) and value:
        assert value not in result.output
    if claim in ("exp", "iat"):
        assert "date -u" in result.output
    # Nothing was asked of the model service, and nobody is signed in.
    assert not any(request.url.host == "api.openai.com" for request in plan.requests)
    with pytest.raises(ProviderError, match="semantic-agent chatgpt login"):
        auth.active_session()


def test_ssh_login_refreshes_a_stale_public_key_list_once(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSH_CONNECTION", "test-ssh-session")
    plan.stale_keys = True
    plan.claims["aud"] = ["issued-id"]

    assert "ChatGPT plan connected" in login()

    # The key list was read twice: the second time asking for a fresh copy.
    reads = [request for request in plan.requests if str(request.url) == plan.jwks_uri]
    assert [request.headers.get("Cache-Control") for request in reads] == [None, "no-cache"]
    assert auth.active_session().client_id == "issued-id"


@pytest.mark.parametrize(
    ("kid", "reason", "reads"),
    [
        (None, "does not say which key signed it", 0),
        ("unpublished", "do not include the one that signed", 2),
    ],
)
def test_missing_signing_key_is_reported_without_using_another_key(
    plan: PlanServer, kid: str | None, reason: str, reads: int
) -> None:
    plan.token_kid = kid

    result = runner.invoke(app, ["chatgpt", "login"])

    assert result.exit_code == 1 and reason in result.output
    assert sum(str(request.url) == plan.jwks_uri for request in plan.requests) == reads
    assert "unpublished" not in result.output
    with pytest.raises(ProviderError, match="semantic-agent chatgpt login"):
        auth.active_session()


def test_discovery_cannot_send_the_verifier_to_another_issuer(plan: PlanServer) -> None:
    # The published settings name a key list that is not at OpenAI.
    plan.jwks_uri = "https://unrelated.example/signing-keys"

    result = runner.invoke(app, ["chatgpt", "login"])

    assert result.exit_code == 1 and "no usable address for 'jwks_uri'" in result.output
    assert all(request.url.host == "auth.openai.com" for request in plan.requests)


def test_bad_signature_cannot_authorize_plan_calls(plan: PlanServer) -> None:
    # The identity token is signed with a key that OpenAI does not publish.
    plan.signing_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    result = runner.invoke(app, ["chatgpt", "login"])

    assert result.exit_code == 1 and "is not signed with OpenAI's key" in result.output
    assert not any(request.url.host == "api.openai.com" for request in plan.requests)
    assert sum(str(request.url) == plan.jwks_uri for request in plan.requests) == 1


def test_failed_returning_sign_in_preserves_the_last_verified_session(plan: PlanServer) -> None:
    login()
    previous = auth.active_session()

    # Signing in again for the same account fails.
    plan.claims["nonce"] = "value-from-another-attempt"
    result = runner.invoke(app, ["chatgpt", "login"], input="1\n")

    assert result.exit_code == 1 and "belongs to another sign-in" in result.output
    assert "value-from-another-attempt" not in result.output
    # The session from before is still there, and still the one in use.
    assert auth.active_session() == previous


def test_returning_login_checks_state_and_keeps_saved_tokens_out_of_both_links(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    first_state = plan.authorization["state"]
    accounts = json.loads(accounts_file(tmp_path).read_text())
    saved_identity = accounts["registrations"]["issued-id"]["id_token"]

    # Sign in again; this time the browser first comes back with a wrong state.
    plan.try_wrong_state = True
    output = login("1\n0\n")

    assert plan.authorization["state"] != first_state
    # Neither the printed link nor the request to OpenAI carries the saved identity.
    assert "Open this link" in output and saved_identity not in output
    assert (
        "id_token_hint" not in plan.authorization
        and saved_identity not in plan.authorization.values()
    )
    # The wrong state was turned away, the right one accepted.
    assert plan.visits[-1].result() == [400, 200]


@pytest.mark.parametrize("decline", [True, False])
def test_browser_consent_and_plan_permission_gate_inference(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch, decline: bool
) -> None:
    # An API key is there, but it belongs to another kind of billing.
    monkeypatch.setenv("OPENAI_API_KEY", "api-billing-is-separate")
    # The person says no, or says yes without granting use of the plan.
    plan.decline = decline
    plan.scope = "openid profile email"

    result = runner.invoke(app, ["chatgpt", "login"])

    assert result.exit_code == 1 and ("declined" if decline else "not granted") in result.output
    with pytest.raises(ProviderError, match="semantic-agent chatgpt login"):
        new_chat()
    assert not any(request.url.host == "api.openai.com" for request in plan.requests)


# ---------------------------------------------------------------------------
# 3. Showing the sign-in link
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("system", "display", "opener"),
    [
        ("linux", "DISPLAY", "xdg-open"),
        ("linux", "WAYLAND_DISPLAY", "xdg-open"),
        ("darwin", "", "open"),
    ],
)
def test_desktop_login_opens_the_link_and_serves_the_callback_while_the_launcher_waits(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch, system: str, display: str, opener: str
) -> None:
    monkeypatch.setattr(cli_login, "platform", system)
    if display:
        monkeypatch.setenv(display, "test-display")
    plan.follow_links = False  # Only the automatic launch can complete this sign-in.
    launched: list[str] = []

    def launch(command: list[str], **options: object) -> SimpleNamespace:
        # Stands in for starting the desktop's "open this link" program.
        assert options == dict(
            stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL, start_new_session=True
        )
        assert command[0] == opener
        launched.append(command[1])
        visit = plan.browsers.submit(plan.browser, command[1])
        plan.visits.append(visit)
        return SimpleNamespace(wait=lambda: visit.result(timeout=4))

    monkeypatch.setattr(cli_login, "Popen", launch)

    output = login()

    assert "Opening ChatGPT sign-in in your desktop browser" in output
    assert launched == [line for line in output.splitlines() if line.startswith("http://")]
    assert len(launched) == 1 and "YOUR_SSH_HOST" not in output


@pytest.mark.parametrize("missing_opener", [True, False])
def test_failed_desktop_launch_can_finish_from_the_printed_link(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch, missing_opener: bool
) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    attempted: list[str] = []

    def fail_to_open(command: list[str], **options: object) -> SimpleNamespace:
        attempted.append(command[1])
        if missing_opener:
            raise FileNotFoundError(command[0])
        # A launcher can start successfully and then fail to open a window.
        return SimpleNamespace(wait=lambda: 1)

    monkeypatch.setattr(cli_login, "Popen", fail_to_open)

    output = login()

    assert attempted == [line for line in output.splitlines() if line.startswith("http://")]
    assert len(attempted) == 1 and "ChatGPT plan connected" in output


@pytest.mark.parametrize("ssh_variable", ["SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"])
def test_ssh_login_skips_the_browser_and_prints_a_tunnel_for_the_actual_callback_port(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch, ssh_variable: str
) -> None:
    monkeypatch.setenv(ssh_variable, "test-ssh-session")
    monkeypatch.setenv("DISPLAY", "localhost:10.0")  # X forwarding is still a remote session.

    output = login()

    port = urlsplit(plan.authorization["redirect_uri"]).port
    assert f"-L 127.0.0.1:{port}:127.0.0.1:{port} YOUR_SSH_HOST" in output
    (link,) = [line for line in output.splitlines() if line.startswith("http://")]
    assert link.startswith(f"http://127.0.0.1:{port}/login/") and len(link) < 80


def test_unopened_link_times_out_and_login_can_be_retried(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nobody opens the link, and the program stops waiting at once.
    plan.follow_links = False
    monkeypatch.setattr(oauth, "CALLBACK_TIMEOUT", 0)

    expired = runner.invoke(app, ["chatgpt", "login"])

    assert expired.exit_code == 1 and "timed out" in expired.output and not plan.requests
    (old_link,) = [line for line in expired.output.splitlines() if line.startswith("http://")]

    # A second try, with the link opened, works, and has a link of its own.
    plan.follow_links = True
    monkeypatch.setattr(oauth, "CALLBACK_TIMEOUT", 5)
    retried = login()
    assert old_link not in retried and "YOUR_SSH_HOST" not in retried


# ---------------------------------------------------------------------------
# 4. The saved session
# ---------------------------------------------------------------------------


def test_refresh_is_atomic_and_logout_reuses_the_registration(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    path = accounts_file(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600  # readable by its owner only
    original_host = plan.authorization["ext_agent_host_id"]

    # Two programs need the session at the same moment, and it has run out.
    let_the_access_token_run_out(path)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(auth.active_session, ["issued-id", "issued-id"]))

    # It was renewed once, and both got the new access token.
    assert plan.refreshes == 1 and all(result.access_token == "renewed" for result in results)
    assert "rotated" in path.read_text()

    # Signing out ends the session at OpenAI and removes the tokens here.
    result = runner.invoke(app, ["chatgpt", "logout"])
    assert result.exit_code == 0 and "rotated" not in path.read_text()
    assert "token=rotated" in plan.requests[-1].content.decode()
    with pytest.raises(ProviderError):
        auth.active_session()

    # Signing in again uses the registration from before: no new one is made.
    login("1\n0\n")  # Return to the saved account. Keep model settings.
    assert plan.authorization["ext_agent_host_id"] == original_host
    assert plan.authorization["client_id"] == "issued-id"
    assert "agent_name_hint" not in plan.authorization and "id_token_hint" not in plan.authorization


def test_a_renewal_without_a_new_refresh_token_keeps_the_old_one(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    path = accounts_file(tmp_path)
    plan.rotates_refresh_token = False

    # The access token runs out twice. Each time the session is renewed.
    for _renewal in (1, 2):
        let_the_access_token_run_out(path)
        assert auth.active_session("issued-id").access_token == "renewed"

    # The second renewal was possible because the first kept the refresh token.
    assert plan.refreshes == 2
    saved = json.loads(path.read_text())["registrations"]["issued-id"]["tokens"]
    assert saved["refresh"] == "plan-refresh"


@pytest.mark.parametrize(
    ("remaining", "failure_type", "can_send"),
    [
        (50, httpx2.ConnectTimeout, True),  # could not connect; the token is still good
        (-10, httpx2.ConnectTimeout, False),  # could not connect; the token has run out
        (50, httpx2.ReadTimeout, False),  # the renewal may have reached OpenAI
    ],
)
def test_unreachable_refresh_can_use_access_only_until_its_actual_expiry(
    plan: PlanServer,
    tmp_path: Path,
    remaining: int,
    failure_type: type[httpx2.TransportError],
    can_send: bool,
) -> None:
    login()
    path = accounts_file(tmp_path)
    state = json.loads(path.read_text())
    tokens = state["registrations"]["issued-id"]["tokens"]
    tokens["expires_at"] = time.time() + 50
    path.write_text(json.dumps(state))
    requests_after_login = len(plan.requests)
    chat = new_chat()
    assert len(plan.requests) == requests_after_login  # Opening the prompt uses the saved session.

    # The session is due for renewal, and OpenAI's sign-in service cannot be reached.
    tokens["expires_at"] = time.time() + remaining
    path.write_text(json.dumps(state))
    attempts = 2 if failure_type is httpx2.ConnectTimeout else 1
    plan.overrides["/api/accounts/oauth/token"] = [
        failure_type("private detail") for _ in range(attempts)
    ]

    if not can_send:
        with pytest.raises(
            oauth.NetworkError, match=r"renew the saved ChatGPT session \(auth.openai.com\)"
        ):
            chat.send("Hello")
        assert not model_requests(plan)
    else:
        plan.reply(message("Done."))
        assert chat.send("Hello").text == "Done."
        assert plan.requests[-1].headers["Authorization"] == "Bearer plan-access"

    # A renewal that could not connect is tried twice; and the saved sign-in is untouched.
    renewals = [r for r in plan.requests[requests_after_login:] if r.url.host == "auth.openai.com"]
    assert len(renewals) == attempts
    assert json.loads(path.read_text()) == state


def test_access_without_offline_consent_lasts_until_expiry(
    plan: PlanServer, tmp_path: Path
) -> None:
    # The person did not allow the tool to stay signed in: there is no refresh token.
    plan.scope = f"openid resource.invoke {oauth.PLAN_SCOPE}"
    login()
    assert auth.active_session().access_token == "plan-access"

    let_the_access_token_run_out(accounts_file(tmp_path))

    with pytest.raises(ProviderError, match="access expired"):
        auth.active_session()
    assert plan.refreshes == 0


def test_revoked_refresh_stops_access_even_when_an_api_key_exists(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "other-billing")
    login()
    path = accounts_file(tmp_path)
    let_the_access_token_run_out(path)
    # OpenAI no longer accepts the refresh token: access was taken away.
    plan.refresh_error = "invalid_grant"

    with pytest.raises(ProviderError, match="revoked"):
        new_chat()

    # The tokens are gone, and nothing was sent to the model, with the API key either.
    assert "plan-refresh" not in path.read_text()
    assert not model_requests(plan)


def test_signout_cli_clears_every_account_when_revocation_fails(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    old_chat = new_chat()
    # Sign in for a second account; it becomes the active one.
    plan.new_client_id = "second-workspace"
    login("0\n0\n")

    # A conversation begun on the first account does not go on under the second.
    with pytest.raises(ProviderError, match="account changed"):
        old_chat.send("This belongs to the first workspace")

    # Sign out while OpenAI cannot confirm that the session is ended.
    plan.revoke_status = 503
    result = runner.invoke(app, ["chatgpt", "logout"])

    assert result.exit_code == 1 and "Signed out locally" in result.output
    registrations = json.loads(accounts_file(tmp_path).read_text())["registrations"]
    # The tokens of both accounts are removed; both registrations are kept.
    for client_id in ("issued-id", "second-workspace"):
        assert registrations[client_id]["tokens"] is None
        assert registrations[client_id]["id_token"] is None


def test_signout_ends_the_session_of_every_account_not_only_the_active_one(
    plan: PlanServer, tmp_path: Path
) -> None:
    # Sign in for one account, then for a second; the second is the active one.
    login()
    plan.new_client_id = "second-workspace"
    login("0\n0\n")

    result = runner.invoke(app, ["chatgpt", "logout"])

    assert result.exit_code == 0 and "Signed out of ChatGPT on this computer." in result.output
    # No token of either account is left on this machine.
    saved = accounts_file(tmp_path).read_text()
    assert "plan-access" not in saved and "plan-refresh" not in saved
    # And OpenAI was asked to end both sessions.
    revoked = [
        request.content.decode()
        for request in plan.requests
        if request.url.path.endswith("/revoke")
    ]
    assert len(revoked) == 2
    assert any("client_id=issued-id" in form for form in revoked)
    assert any("client_id=second-workspace" in form for form in revoked)
    assert auth.signed_in() is None


def test_signout_mends_a_file_whose_active_account_is_missing(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    # The file names an active registration that it does not hold.
    path = accounts_file(tmp_path)
    accounts = json.loads(path.read_text())
    accounts["active"] = "gone"
    path.write_text(json.dumps(accounts))

    result = runner.invoke(app, ["chatgpt", "logout"])

    # The account it does hold is signed out, and the file names none as active.
    assert result.exit_code == 0, (result.output, result.exception)
    accounts = json.loads(path.read_text())
    assert accounts["active"] is None
    assert accounts["registrations"]["issued-id"]["tokens"] is None


def test_signout_with_forget_removes_the_saved_accounts_too(
    plan: PlanServer, tmp_path: Path
) -> None:
    # Two accounts are saved; the second is the active one.
    login()
    plan.new_client_id = "second-workspace"
    login("0\n0\n")
    path = accounts_file(tmp_path)
    installation = json.loads(path.read_text())["host_id"]

    result = runner.invoke(app, ["chatgpt", "logout", "--forget"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert (
        "Signed out of ChatGPT on this computer. "
        "Removed 2 saved accounts: the next login starts anew." in result.output
    )
    # OpenAI was asked to end both sessions, as by a plain logout.
    assert len([r for r in plan.requests if r.url.path.endswith("/revoke")]) == 2
    # No account is left in the file; the installation keeps its name.
    accounts = json.loads(path.read_text())
    assert accounts["registrations"] == {} and accounts["active"] is None
    assert accounts["host_id"] == installation

    # The next login has no list to choose from, and registers the tool anew.
    plan.new_client_id = "issued-anew"
    output = login()
    assert "Use another ChatGPT account or workspace" not in output
    assert plan.authorization["client_id"] == "dynamic_agent_client"
    assert auth.signed_in() == "issued-anew"


def test_signout_with_forget_removes_an_account_that_was_signed_out_before(
    plan: PlanServer, tmp_path: Path
) -> None:
    # After a plain logout the account is still saved, without its session.
    login()
    assert runner.invoke(app, ["chatgpt", "logout"]).exit_code == 0
    path = accounts_file(tmp_path)
    assert list(json.loads(path.read_text())["registrations"]) == ["issued-id"]
    requests_before = len(plan.requests)

    result = runner.invoke(app, ["chatgpt", "logout", "--forget"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert "Removed 1 saved account: the next login starts anew." in result.output
    assert json.loads(path.read_text())["registrations"] == {}
    # Nobody was signed in: OpenAI was not asked anything.
    assert len(plan.requests) == requests_before

    # Once more, with nothing saved: the usual line, and no error.
    result = runner.invoke(app, ["chatgpt", "logout", "--forget"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert result.output.strip() == "Signed out of ChatGPT on this computer."


def test_signout_with_forget_removes_the_accounts_also_when_revocation_fails(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()

    # Sign out while OpenAI cannot confirm that the session is ended.
    plan.revoke_status = 503
    result = runner.invoke(app, ["chatgpt", "logout", "--forget"])

    # The error says what could not be confirmed, and that the accounts are gone.
    assert result.exit_code == 1
    assert "Signed out locally. Remote revocation could not be confirmed." in result.output
    assert result.output.strip().endswith("The saved accounts are removed.")
    assert json.loads(accounts_file(tmp_path).read_text())["registrations"] == {}


def test_a_plain_signout_does_not_say_that_accounts_are_removed(plan: PlanServer) -> None:
    login()
    plan.revoke_status = 503

    result = runner.invoke(app, ["chatgpt", "logout"])

    assert result.exit_code == 1 and "Signed out locally" in result.output
    assert "The saved accounts are removed." not in result.output


def test_the_debug_log_of_a_signout_says_whether_the_accounts_were_kept(
    plan: PlanServer, system_home: Path
) -> None:
    login()
    result = runner.invoke(app, ["--debug", "chatgpt", "logout"])
    assert result.exit_code == 0, (result.output, result.exception)
    result = runner.invoke(app, ["--debug", "chatgpt", "logout", "--forget"])
    assert result.exit_code == 0, (result.output, result.exception)
    result = runner.invoke(app, ["--debug", "chatgpt", "logout", "--forget"])
    assert result.exit_code == 0, (result.output, result.exception)

    logs = all_logs(system_home / "logs")
    wanted = [
        # The plain logout: the session is ended, the account stays saved.
        "chatgpt    OpenAI confirmed the end of the session",
        "chatgpt    the tokens of 1 registration(s) are removed from this machine; "
        "the registrations are kept",
        # With --forget: nobody is signed in any more, and the account goes.
        "chatgpt    the tokens of 0 registration(s) are removed from this machine; the 1 "
        "saved registration(s) are removed too, as asked with --forget: the next sign-in "
        "registers the tool anew",
        # With --forget again: nothing is left.
        "chatgpt    nobody is signed in and no account is saved: there is nothing to do",
    ]
    position = 0
    for line in logs.splitlines():
        if position < len(wanted) and wanted[position] in line:
            position += 1
    assert position == len(wanted), f"not found, in this order: {wanted[position:]}"
    # Each logout is a short account: its command, what it did, how it ended.
    assert len(logs.splitlines()) <= 12
    # Neither the account's name nor the ID OpenAI issued is in the log.
    for secret in ("plan-access", "plan-refresh", "issued-id", "reader@"):
        assert secret not in logs


def test_a_broken_sign_in_file_names_the_file_to_remove(plan: PlanServer, tmp_path: Path) -> None:
    path = accounts_file(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"registrations": not json', encoding="utf-8")

    # Neither signing in nor signing out can use the file; both say what to do.
    for command in ("login", "logout"):
        result = runner.invoke(app, ["chatgpt", command])
        assert result.exit_code == 1, result.output
        assert f"Cannot read the saved ChatGPT sign-in {path}. Remove that file" in result.output
    assert not plan.requests

    # Once it is removed, signing in works again.
    path.unlink()
    login()
    assert auth.signed_in() == "issued-id"


def test_a_second_sign_in_without_the_plan_leaves_the_first_one_in_use(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    # Sign in for a second account, which is not granted the use of the plan.
    plan.new_client_id = "second-workspace"
    plan.scope = "openid profile email"

    result = runner.invoke(app, ["chatgpt", "login"], input="0\n")

    assert result.exit_code == 1 and "plan usage was not granted" in result.output
    # The first account is still the one signed in, and it still works.
    assert auth.signed_in() == "issued-id"
    assert auth.active_session().client_id == "issued-id"


def test_a_busy_sign_in_file_is_waited_for_and_then_given_up(
    plan: PlanServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    login()
    monkeypatch.setattr(lock, "LOCK_WAIT_SECONDS", 0.2)  # do not make the test wait long
    lock_file = accounts_file(tmp_path).parent / "lock"

    # Another program holds the lock of the saved sign-in.
    other_program = subprocess.Popen(
        [sys.executable, "-c", HOLD_THE_LOCK, str(lock_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other_program.stdout is not None
        assert other_program.stdout.readline().strip() == "locked"

        with pytest.raises(ProviderError, match="using the saved ChatGPT sign-in"):
            auth.active_session()
    finally:
        other_program.communicate()  # closes its input, which ends it

    # Once the other program has finished, the session can be read again.
    assert auth.active_session().client_id == "issued-id"


def test_login_keeps_credentials_outside_project_and_preserves_other_model_settings(
    plan: PlanServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A home folder for this test, with the usual place for per-user settings in it.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", ".")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    models = system_models_path()
    models.write_text(
        '# Keep this setting.\n[models.local]\nprovider = "openai"\nmodel = "local"\n'
    )
    system_config_path().write_text('[agents]\nmodel = "local"\n')

    login()

    # The settings keep their model, and the models file its comments.
    assert (
        load_system_config().agents.model == "local"
        and "# Keep this setting." in models.read_text()
    )
    # The sign-in is saved under the home folder, not in the folder the command ran in.
    assert (tmp_path / "home/.config/semantic-agent/chatgpt/accounts.json").is_file()
    assert not (tmp_path / "semantic-agent").exists()


def test_existing_alias_for_another_provider_is_preserved(plan: PlanServer) -> None:
    # The settings already use the name "chatgpt" for a model of another provider.
    config = system_models_path()
    existing = '[models.chatgpt]\nprovider = "openai"\nmodel = "existing"\n'
    config.write_text(existing)

    result = runner.invoke(app, ["chatgpt", "login"], input="1\n")

    # The model is not saved over it; the sign-in itself stands.
    assert result.exit_code == 1 and "already used" in result.output
    assert config.read_text() == existing and auth.active_session().client_id == "issued-id"


# ---------------------------------------------------------------------------
# 5. Talking to the model
# ---------------------------------------------------------------------------


def test_separate_chat_process_keeps_the_login_when_the_model_is_unreachable(
    plan: PlanServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "Saved plan-model" in login()
    project = tmp_path / "local-project"
    write_manifest(project, "")
    # A bound socket without a listener refuses connections. The subprocess can
    # find its saved account and test a real transport failure entirely on loopback.
    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        proxy = f"http://127.0.0.1:{closed_port.getsockname()[1]}"
        for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, proxy)
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.setenv(name, "")

        result = subprocess.run(
            [sys.executable, "-m", "semantic_agent", "chat", "--model", "chatgpt", "--plain"],
            cwd=project,
            input="Hello\n/quit\n",
            text=True,
            capture_output=True,
            timeout=15,
        )

    # The chat says what failed, shows no token, and the sign-in is still there.
    assert result.returncode == 0, result.stderr
    assert "Using ChatGPT plan · reader@example.org · plan-model" in result.stdout
    assert "Could not receive the ChatGPT reply (api.openai.com)." in result.stdout
    assert "connection was refused" in result.stdout
    assert "plan-access" not in result.stdout + result.stderr
    assert len(plan.visits) == 1 and auth.active_session().client_id == "issued-id"


def test_chat_recovers_if_the_first_connection_fails_before_the_prompt_is_sent(
    plan: PlanServer,
) -> None:
    login()
    # The first attempt to connect fails; the model's reply is ready for the second.
    plan.overrides["/v1/responses"] = [httpx2.ConnectTimeout("unprinted transport detail")]
    plan.reply(message("Hello again."))
    chat = new_chat()

    assert chat.send("Hello").text == "Hello again."

    # The same request was sent twice, and nobody had to sign in again.
    attempts = model_requests(plan)
    assert len(attempts) == 2 and attempts[0].content == attempts[1].content
    assert len(plan.visits) == 1


def test_chat_does_not_resend_a_prompt_when_a_reply_is_interrupted(plan: PlanServer) -> None:
    class InterruptedReply(httpx2.SyncByteStream):
        """A reply that begins and then breaks off."""

        def __iter__(self) -> Iterator[bytes]:
            yield b'data: {"type":"response.created"}\n\n'
            raise httpx2.ReadTimeout("private request or proxy detail")

    login()
    chat = new_chat()
    plan.overrides["/v1/responses"] = [
        httpx2.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=InterruptedReply()
        )
    ]

    with pytest.raises(
        oauth.NetworkError, match="Timed out waiting for the server's reply"
    ) as error:
        chat.send("Hello")

    # The model may already be working on it, so it was sent once only;
    # and the conversation is as it was before.
    assert "private" not in str(error.value) and "plan-access" not in str(error.value)
    assert len(model_requests(plan)) == 1
    assert not chat.history

    # The person sends it again, and it goes through.
    plan.reply(message("Hello again."))
    assert chat.send("Hello").text == "Hello again."
    assert len(plan.visits) == 1


@pytest.mark.parametrize(
    ("cause", "reason"),
    [
        (socket.gaierror(socket.EAI_NONAME, "private host"), "DNS lookup failed"),
        (
            ssl.SSLCertVerificationError("private certificate"),
            "TLS certificate verification failed",
        ),
    ],
)
def test_persistent_dns_and_trust_errors_name_the_chat_request_and_hide_raw_details(
    plan: PlanServer, cause: OSError, reason: str
) -> None:
    login()
    chat = new_chat()
    failure = httpx2.ConnectError("private proxy address")
    failure.__cause__ = cause
    plan.overrides["/v1/responses"] = [failure]

    with pytest.raises(oauth.NetworkError, match=reason) as error:
        chat.send("Hello")

    # The message says what was being done and why it failed, not the raw details;
    # and such a failure is not tried a second time.
    assert "receive the ChatGPT reply (api.openai.com)" in str(error.value)
    assert "private" not in str(error.value)
    assert len(model_requests(plan)) == 1


def test_a_socks_proxy_is_explained_and_a_logout_still_says_what_it_could_not_do(
    plan: PlanServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    login()
    # The terminal names a SOCKS proxy, which the HTTP library cannot use here.
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")
    requests_before = len(plan.requests)

    with pytest.raises(oauth.NetworkError, match="SOCKS proxy") as error:
        auth.available_models("issued-id")
    assert "list the models for this ChatGPT account (api.openai.com)" in str(error.value)

    # Signing out says that OpenAI could not be told, and the tokens are gone all the same.
    result = runner.invoke(app, ["chatgpt", "logout"])
    assert result.exit_code == 1 and "Remote revocation could not be confirmed" in result.output
    assert "plan-refresh" not in accounts_file(tmp_path).read_text()
    assert len(plan.requests) == requests_before  # nothing was sent anywhere


def test_large_completed_event_can_deliver_the_first_chat_reply(plan: PlanServer) -> None:
    login()
    chat = new_chat()
    # A megabyte of sealed reasoning comes with the reply, in one event.
    reasoning = {"type": "reasoning", "encrypted_content": "x" * (1024 * 1024)}
    plan.streams.append(
        [
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": [reasoning, message("Done.")]},
            }
        ]
    )

    assert chat.send("Hello").text == "Done."
    assert reasoning in chat.history  # kept, to be sent along with the next turn


def test_the_models_words_are_passed_on_as_they_arrive(plan: PlanServer) -> None:
    login()
    chat = new_chat()
    # The reply arrives in three pieces, then as a whole item, then completed.
    plan.streams.append(
        [
            {"type": "response.output_text.delta", "delta": "The library "},
            {"type": "response.output_text.delta", "delta": "has "},
            {"type": "response.output_text.delta", "delta": "one class."},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": message("The library has one class."),
            },
            {"type": "response.completed", "response": {"status": "completed", "output": []}},
        ]
    )
    pieces: list[str] = []

    reply = chat.send("What is here?", on_text=pieces.append)

    assert pieces == ["The library ", "has ", "one class."]
    assert reply.text == "The library has one class."


def test_words_of_a_reply_that_breaks_off_do_not_join_the_conversation(plan: PlanServer) -> None:
    login()
    chat = new_chat()
    # Some words arrive, and then the stream ends without being completed.
    plan.streams.append([{"type": "response.output_text.delta", "delta": "The library "}])
    pieces: list[str] = []

    with pytest.raises(ProviderError, match="ended before"):
        chat.send("What is here?", on_text=pieces.append)

    assert pieces == ["The library "]  # the person saw this much
    assert chat.history == []  # but the conversation is as it was


def test_html_instead_of_a_chat_stream_is_identified_without_printing_the_body(
    plan: PlanServer,
) -> None:
    login()
    chat = new_chat()
    # Something between us and OpenAI answers with a web page.
    plan.overrides["/v1/responses"] = [
        httpx2.Response(200, headers={"Content-Type": "text/html"}, text="private proxy page")
    ]

    with pytest.raises(
        ProviderError, match=r"HTML or XML page \(HTTP 200, Content-Type text/html\)"
    ) as error:
        chat.send("Hello")

    assert "private proxy page" not in str(error.value)
    assert len(model_requests(plan)) == 1


@pytest.mark.parametrize(
    "media_type", [None, "text/plain; charset=utf-8", "application/octet-stream"]
)
def test_chat_reads_mislabeled_events_from_the_original_request(
    plan: PlanServer, media_type: str | None, tmp_path: Path
) -> None:
    class ChunkedReply(httpx2.SyncByteStream):
        """A proper stream of events, cut into odd pieces, behind a wrong label."""

        def __iter__(self) -> Iterator[bytes]:
            yield b"\xef"
            yield b"\xbb\xbf\r\nda"
            yield b'ta: {"type":"response.created"}\r\n\r\n'
            yield b"event: response.completed\r\n"
            yield (
                b"data: "
                + json.dumps(
                    {
                        "response": {
                            "status": "completed",
                            "output": [message("I have the model reply.")],
                        }
                    }
                ).encode()
                + b"\r\n\r\n"
            )
            pytest.fail("Chat should finish when OpenAI confirms completion.")

    login()
    headers = {"Content-Type": media_type} if media_type else {}
    plan.overrides["/v1/responses"] = [httpx2.Response(200, headers=headers, stream=ChunkedReply())]
    project = tmp_path / "ontology"
    write_manifest(project, "")

    result = runner.invoke(
        app,
        ["chat", "--plain", "--model", "chatgpt", "--project", str(project)],
        input="Hello\n/quit\n",
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert "I have the model reply." in result.output and "Error:" not in result.output
    assert len(model_requests(plan)) == 1


@pytest.mark.parametrize("envelope", ["response", "event", "json-lines"])
def test_chat_recognizes_completed_responses_in_json(plan: PlanServer, envelope: str) -> None:
    login()
    # The reply arrives as plain JSON, not as a stream of events: as one
    # whole reply, as one event, or as one event per line.
    reply = {"object": "response", "status": "completed", "output": [message("Finished.")]}
    event = json.dumps({"type": "response.completed", "response": reply})
    if envelope == "response":
        body = json.dumps(reply, indent=2)
    elif envelope == "event":
        body = event
    else:
        body = '{"type":"response.created"}\n' + event + "\n"
    plan.overrides["/v1/responses"] = [httpx2.Response(200, content=body.encode())]
    chat = new_chat()

    assert chat.send("Hello").text == "Finished."
    assert len(model_requests(plan)) == 1


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"", "empty body"),
        (b"private server detail", "without recognizable"),
        (b'{"object":"response","status":"in_progress","output":[]}', "did not confirm"),
        (b'{"type":"response.output_item.done","item":{"type":"function_call"}}', "ended before"),
        (b'{"error":{"code":"subscription_sharing_usage_limit_exceeded"}}', "plan limit reached"),
    ],
)
def test_alternate_reply_formats_still_require_confirmed_completion(
    plan: PlanServer, body: bytes, expected: str
) -> None:
    login()
    plan.overrides["/v1/responses"] = [httpx2.Response(200, content=body)]
    chat = new_chat()

    with pytest.raises(ProviderError, match=expected) as error:
        chat.send("Hello")

    # Nothing of it is believed: the conversation is as it was.
    assert "private server detail" not in str(error.value)
    assert chat.history == []
    assert len(model_requests(plan)) == 1


@pytest.mark.parametrize(
    ("terminal", "expected"),
    [
        ([], "ended before"),
        ([{"type": "response.incomplete"}], "incomplete"),
        ([{"type": "error", "response": None}], "declined"),
        (
            [
                {
                    "type": "response.failed",
                    "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}},
                }
            ],
            r"chatgpt\.com/settings/usage",
        ),
    ],
)
def test_partial_tool_call_leaves_the_turn_retryable(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch, terminal: list[dict[str, Any]], expected: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused-key")
    login()
    conversation = new_chat()
    # The model begins a tool call, and the reply then ends without being completed.
    plan.streams.append(
        [
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": tool_call("write_block", {}),
            },
            *terminal,
        ]
    )

    with pytest.raises(ProviderError, match=expected):
        conversation.send("Try once")

    # The tool call was not carried out, and sending again sends exactly the same.
    failed_request = json.loads(plan.requests[-1].content)
    plan.reply(message("Done."))
    assert conversation.send("Try once").text == "Done."
    assert json.loads(plan.requests[-1].content) == failed_request


def test_a_message_without_words_is_an_ordinary_reply(plan: PlanServer) -> None:
    login()
    conversation = new_chat()
    plan.reply(message(""))
    plan.reply(message("Hello."))

    # As with the other providers: an empty reply is a reply, not an error.
    # (The chat then says that the model answered nothing.)
    empty = conversation.send("Hi")
    assert (empty.text, empty.calls, empty.stop) == ("", (), "end")
    # The conversation goes on, with the first message in it.
    assert conversation.send("Hi again").text == "Hello."
    sent = json.loads(plan.requests[-1].content)["input"]
    assert [item["content"] for item in sent if item.get("role") == "user"] == ["Hi", "Hi again"]


def test_a_tool_call_with_unreadable_arguments_is_not_sent_back_as_it_came(
    plan: PlanServer,
) -> None:
    login()
    conversation = new_chat()
    # The arguments of the call break off: they are not valid JSON.
    plan.reply({**tool_call("search_entities", {}), "arguments": '{"text": "nov'})
    plan.reply(message("Done."))

    reply = conversation.send("Find the novels.")
    conversation.send(answers=[ToolAnswer("call-1", False, "Not run.")])

    # The loop is handed a call it will not run, and tells the model why.
    assert [(call.name, call.arguments) for call in reply.calls] == [(UNREADABLE_CALL, {})]
    # The call went back under its own name, without the text that cannot be read.
    sent = json.loads(plan.requests[-1].content)["input"]
    (call,) = [item for item in sent if item.get("type") == "function_call"]
    assert (call["name"], call["arguments"]) == ("search_entities", "{}")


@pytest.mark.parametrize(
    "output",
    [
        pytest.param("not a list", id="no-list-of-items"),
        pytest.param(["not an object"], id="an-item-that-is-no-object"),
        pytest.param([{"content": []}], id="an-item-without-a-kind"),
        pytest.param([{"type": "message"}], id="a-message-without-parts"),
        pytest.param(
            [{"type": "message", "content": [{"type": "output_text"}]}], id="a-part-without-text"
        ),
        pytest.param(
            [{"type": "function_call", "name": "search_entities", "arguments": "{}"}],
            id="a-call-without-an-id",
        ),
        pytest.param(
            [{"type": "function_call", "call_id": "call-1", "name": "search_entities"}],
            id="a-call-without-arguments",
        ),
    ],
)
def test_a_reply_of_the_wrong_shape_is_reported_as_unreadable(
    plan: PlanServer, output: object
) -> None:
    login()
    conversation = new_chat()
    plan.streams.append(
        [{"type": "response.completed", "response": {"status": "completed", "output": output}}]
    )

    with pytest.raises(ProviderError, match="OpenAI returned an unreadable ChatGPT reply"):
        conversation.send("Hello.")

    assert conversation.history == []  # the conversation is as it was


def test_a_mistake_in_reading_a_reply_is_not_taken_for_openais(
    plan: PlanServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    login()
    conversation = new_chat()
    plan.reply(message("Hello."))

    # A bug of our own in the reading of a reply, put there for the test.
    def broken(_data: dict[str, Any], _model: str) -> None:
        raise KeyError("a bug of our own")

    monkeypatch.setattr("semantic_agent.agents.chatgpt_provider._read_reply", broken)

    # It keeps its own kind and its traceback: it is not reported as
    # "OpenAI returned an unreadable ChatGPT reply".
    with pytest.raises(KeyError, match="a bug of our own"):
        conversation.send("Hello.")


def test_a_reply_with_one_call_id_twice_is_not_taken(plan: PlanServer) -> None:
    login()
    conversation = new_chat()
    # Both calls carry the id "call-1".
    twice = [tool_call("write_block", {}), tool_call("write_block", {})]
    plan.streams.append(
        [{"type": "response.completed", "response": {"status": "completed", "output": twice}}]
    )

    with pytest.raises(ProviderError, match="duplicate ChatGPT tool call IDs"):
        conversation.send("Write it down.")

    assert conversation.history == []  # the conversation is as it was


# ---------------------------------------------------------------------------
# 6. Changing the plan's model inside a chat
# ---------------------------------------------------------------------------


def chat_in_a_project(project: Path, typed: str, *options: str) -> str:
    """Run a chat on the plan in ``project``; return what it printed.

    ``typed`` is what the person types, line by line.
    """

    write_manifest(project, "")
    result = runner.invoke(
        app,
        ["chat", "--plain", "--project", str(project), *options],
        input=typed,
    )
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def test_the_chat_lists_the_other_models_of_the_plan(plan: PlanServer, tmp_path: Path) -> None:
    login()  # the settings now name "plan-model"

    output = chat_in_a_project(tmp_path / "project", "/model\n/quit\n")

    assert "  * chatgpt    plan-model, at OpenAI (ChatGPT plan)  [system]" in output
    assert "Your ChatGPT plan also offers: other-model" in output
    assert "Use one with: /model chatgpt other-model" in output
    assert "hidden" not in output  # a model that OpenAI does not list for choosing
    assert not model_requests(plan)  # listing sends nothing to a model


def test_the_chat_goes_on_with_another_model_of_the_plan(plan: PlanServer, tmp_path: Path) -> None:
    login()
    plan.reply(message("First answer."))
    plan.reply(message("Second answer."))

    output = chat_in_a_project(
        tmp_path / "project", "Hello\n/model chatgpt other-model\nAnd now?\n/quit\n"
    )

    assert "Now using 'chatgpt': other-model, at OpenAI (ChatGPT plan)." in output
    assert "Using ChatGPT plan · reader@example.org · other-model" in output
    # The first message went to the model of the settings, the second to the other one,
    # which was handed what had been said before.
    first, second = [json.loads(request.content) for request in model_requests(plan)]
    assert (first["model"], second["model"]) == ("plan-model", "other-model")
    assert {"role": "assistant", "content": "First answer."} in second["input"]
    # The settings still name the first model: the change was for this chat.
    assert load_system_config().models["chatgpt"].model == "plan-model"


def test_save_keeps_the_changed_plan_model_for_later_chats(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()

    output = chat_in_a_project(tmp_path / "project", "/model chatgpt other-model\n/save\n/quit\n")

    assert "Saved to" in output and "model 'chatgpt'" in output
    # The file declared the plan's first model under this name; the chat says so.
    assert "the file declared before: chatgpt, plan-model, at OpenAI (ChatGPT plan)." in output
    saved = load_system_config()
    assert saved.models["chatgpt"].model == "other-model"
    assert saved.agents.model == "chatgpt"

    # The next chat starts with it.
    later = chat_in_a_project(tmp_path / "project", "/quit\n")
    assert "model 'chatgpt' (other-model, at OpenAI (ChatGPT plan))" in later


def test_a_model_the_plan_does_not_offer_is_refused(plan: PlanServer, tmp_path: Path) -> None:
    login()
    plan.reply(message("Still here."))

    output = chat_in_a_project(tmp_path / "project", "/model chatgpt hidden\nHello\n/quit\n")

    assert (
        "Error: your ChatGPT plan does not offer 'hidden'. It offers: plan-model, other-model"
        in output
    )
    # The chat goes on with the model it had.
    (request,) = model_requests(plan)
    assert json.loads(request.content)["model"] == "plan-model"


def test_a_model_id_for_another_model_is_not_asked_of_the_plan(
    plan: PlanServer, tmp_path: Path
) -> None:
    login()
    project = tmp_path / "project"
    write_manifest(project, "")
    # The project also declares a model on a local server.
    write_models_file(
        project,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        'base_url = "http://localhost:8000/v1"\n',
    )
    result = runner.invoke(
        app,
        ["chat", "--plain", "--project", str(project), "--model", "chatgpt"],
        input="/model local other-model\n/model unknown other-model\n/quit\n",
    )

    # The model on the local server is taken with the ID as written: only a
    # plan model's ID is checked against what the plan offers.
    assert "Now using 'local': other-model, at http://localhost:8000/v1." in result.output
    assert "Error: no model named 'unknown'" in result.output
    assert not model_requests(plan)


def test_the_plan_can_be_used_in_a_chat_without_a_model_in_the_settings(
    plan: PlanServer, tmp_path: Path
) -> None:
    # Signed in, but no model was saved at sign-in ("0" keeps the settings as they are).
    login("0\n")
    assert load_system_config().models == {}
    plan.reply(message("Hello from the plan."))

    # The chat starts with the built-in model, and is switched to the plan.
    output = chat_in_a_project(
        tmp_path / "project", "/model\n/model chatgpt other-model\nHello\n/quit\n"
    )

    assert "Your ChatGPT plan offers: plan-model, other-model" in output
    assert "Use one with: /model chatgpt plan-model" in output
    assert "Now using 'chatgpt': other-model, at OpenAI (ChatGPT plan)." in output
    assert "Hello from the plan." in output
    (request,) = model_requests(plan)
    assert json.loads(request.content)["model"] == "other-model"


def test_someone_who_is_not_signed_in_sees_nothing_of_a_plan(
    plan: PlanServer, tmp_path: Path
) -> None:
    output = chat_in_a_project(tmp_path / "project", "/model\n/model chatgpt other-model\n/quit\n")

    assert "ChatGPT plan" not in output.split("Error:")[0]  # the listing says nothing of it
    assert "Error: nobody is signed in with ChatGPT; run 'semantic-agent chatgpt login'" in output
    assert not plan.requests  # nothing was sent to OpenAI at all


# ---------------------------------------------------------------------------
# The debug mode: every step of the sign-in, and no secret
# ---------------------------------------------------------------------------
#
# In debug mode a command writes what it does into a log file (``debug.py``).
# For the sign-in that log must say what happened without holding anything
# that gives access to the plan, or says whose plan it is.


def all_logs(*folders: Path) -> str:
    """Return the text of every debug log in these folders, one after another."""

    return "".join(
        log_file.read_text(encoding="utf-8")
        for folder in folders
        for log_file in sorted(folder.glob("*.log"))
    )


def test_the_detailed_debug_log_follows_a_sign_in_and_holds_no_secret(
    plan: PlanServer, tmp_path: Path, system_home: Path
) -> None:
    project = tmp_path / "library-project"
    write_manifest(project, '[ontologies.library]\nsource = "library.ttl"\n')
    (project / "library.ttl").write_text(
        "<https://example.org/Book> a <http://www.w3.org/2002/07/owl#Class> .\n"
    )
    chat = ["--debug-all", "chat", "--plain", "--project", str(project), "--model", "chatgpt"]

    # Sign in, with every detail written down.
    signed_in = runner.invoke(app, ["--debug-all", "chatgpt", "login"], input="1\n")
    assert signed_in.exit_code == 0, (signed_in.output, signed_in.exception)
    [link] = [line for line in signed_in.output.splitlines() if line.startswith("http://127.")]
    saved = json.loads(accounts_file(tmp_path).read_text())["registrations"]["issued-id"]

    # A chat in which the model calls a tool and then answers.
    plan.reply(tool_call("list_ontologies", {}))
    plan.reply(message("The library has one class."))
    first = runner.invoke(app, chat, input="Which ontologies are here?\n/quit\n")
    assert "The library has one class." in first.output

    # The access token runs out: whatever uses the plan next asks for new
    # tokens first. (The stand-in is asked directly, in debug mode, because
    # it answers a conversation only under the first access token.)
    let_the_access_token_run_out(accounts_file(tmp_path))
    debug.start(["a", "step"], "a-step", on_screen=False, detailed=True)
    auth.active_session()
    debug.end()
    assert plan.refreshes == 1

    # Sign out.
    signed_out = runner.invoke(app, ["--debug-all", "chatgpt", "logout"])
    assert signed_out.exit_code == 0, signed_out.output

    logs = all_logs(system_home / "logs", project / ".semantic-space" / "cache" / "logs")

    # The log says what happened, step by step.
    for step in (
        "chatgpt    signing in for a new registration; 0 are saved already",
        "chatgpt    the sign-in link is shown (a first sign-in on this machine); waiting",
        "chatgpt    the browser opened the sign-in link: it is sent on to OpenAI",
        "chatgpt    the browser came back from OpenAI after ",
        "chatgpt    it brought a one-time sign-in code, and a registration issued just now",
        "chatgpt    POST auth.openai.com/api/accounts/oauth/token: status 200",
        "chatgpt    OpenAI answered the request to exchange the sign-in code",
        "chatgpt    its reply has these fields (their values are not written): access_token, "
        "expires_in, id_token, refresh_token, scope, token_type",
        "chatgpt    the identity token is verified: ",
        "chatgpt    signed in, with the use of the plan: its access token is good for another ",
        "chatgpt    wrote the saved sign-ins to ",
        "chatgpt    GET api.openai.com/v1/models: status 200",
        "model      request to plan-model on a ChatGPT plan, at https://api.openai.com/v1/responses",
        "chatgpt    the access token has run out, or is about to: asking OpenAI for new tokens",
        "chatgpt    OpenAI answered the request to renew the saved ChatGPT session",
        "chatgpt    the session has new tokens: its access token is good for another ",
        "chatgpt    OpenAI confirmed the end of the session",
        "chatgpt    the tokens of 1 registration(s) are removed from this machine; the "
        "registrations are kept",
    ):
        assert step in logs, step

    # The request line counts the tools the model was given. (For a ChatGPT
    # plan they travel as one group; it is the tools that are counted.)
    counted = re.search(r"on a ChatGPT plan, at \S+ \d+ item\(s\), (\d+) tool\(s\)", logs)
    assert counted is not None
    assert int(counted.group(1)) == len(AGENTS["assistant"].tools)

    # And it holds nothing that gives access to the plan, or says whose it is.
    secrets = {
        "the access token": "plan-access",
        "the refresh token": "plan-refresh",
        "the access token after the renewal": "renewed",
        "the refresh token after the renewal": "rotated",
        "the one-time sign-in code": "one-time-code",
        "the ID OpenAI issued to this tool": "issued-id",
        "the name of the account": "reader@example.org",
        "OpenAI's identifier of the account": "user-1",
        "the identity token": saved["id_token"],
        "the state of the sign-in": plan.authorization["state"],
        "the nonce of the sign-in": plan.authorization["nonce"],
        "the fingerprint of the sign-in's secret": plan.authorization["code_challenge"],
        "the path of the sign-in link": urlsplit(link).path,
    }
    for what, secret in secrets.items():
        assert secret, what  # each of them really exists in this test
        assert secret not in logs, f"{what} is in a debug log"


def test_the_less_detailed_debug_log_of_a_sign_in_is_a_short_account(
    plan: PlanServer, system_home: Path
) -> None:
    result = runner.invoke(app, ["--debug", "chatgpt", "login"], input="1\n")
    assert result.exit_code == 0, (result.output, result.exception)

    logs = all_logs(system_home / "logs")
    wanted = [
        "command    semantic-agent ",
        "chatgpt    signing in for a new registration; 0 are saved already",
        "chatgpt    the sign-in link is shown (a first sign-in on this machine); waiting",
        "chatgpt    the browser came back from OpenAI after ",
        "chatgpt    it brought a one-time sign-in code, and a registration issued just now",
        "chatgpt    OpenAI answered the request to exchange the sign-in code",
        "chatgpt    the identity token is verified: ",
        "chatgpt    signed in, with the use of the plan: ",
        "command    ended with exit status 0 after ",
    ]
    lines = logs.splitlines()
    # These lines, in this order; apart from them the log holds only the
    # system settings file that the chosen model is saved in.
    position = 0
    for line in lines:
        if position < len(wanted) and wanted[position] in line:
            position += 1
    assert position == len(wanted), f"not found, in this order: {wanted[position:]}"
    assert len(lines) <= len(wanted) + 2
    # Each request, and the fields of a reply, are details: not in this log.
    assert "POST auth.openai.com" not in logs
    assert "these fields" not in logs
    for secret in ("plan-access", "plan-refresh", "one-time-code", "issued-id", "reader@"):
        assert secret not in logs


def test_the_model_gets_the_answer_to_a_call_of_an_earlier_conversation(plan: PlanServer) -> None:
    login()
    # The earlier conversation stopped right after the model asked for a
    # tool: the tool had run, and its answer was never sent.
    earlier = [
        Exchange(
            text="Which ontologies are here?",
            calls=(ToolCall("call-7", "list_ontologies", {}),),
        )
    ]
    conversation = ChatGPTProvider("plan-model").start("Test", [], earlier)
    plan.reply(message("One ontology."))

    conversation.send("Go on.", [ToolAnswer("call-7", True, "library: 1 classes")])

    # The call, and right after it its answer under the same id.
    (request,) = model_requests(plan)
    assert json.loads(request.content)["input"] == [
        {"role": "user", "content": "Which ontologies are here?"},
        {
            "type": "function_call",
            "call_id": "call-7",
            "namespace": "semantic_agent",
            "name": "list_ontologies",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "call-7", "output": "library: 1 classes"},
        {"role": "user", "content": "Go on."},
    ]


def test_the_debug_log_says_why_a_sign_in_did_not_go_through(
    plan: PlanServer, system_home: Path
) -> None:
    plan.decline = True  # the person says no on OpenAI's page

    result = runner.invoke(app, ["--debug", "chatgpt", "login"])

    assert result.exit_code == 1
    assert "ChatGPT sign-in was declined or cancelled." in result.output
    logs = all_logs(system_home / "logs")
    assert "chatgpt    it came back with an error: the sign-in was declined or cancelled" in logs
    assert "command    ended with exit status 1" in logs
