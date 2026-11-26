"""Tests of the tests' own surroundings.

A test must not reach what belongs to the developer: the keys for the model
services, the home folder, the real settings. ``conftest.py`` has a fixture
for each of these, given to every test without asking. The tests here look
at what those fixtures leave behind, so that a fixture which is removed or
weakened by mistake is noticed.

To see one of them fail, run it with a made-up key in the shell and the
fixture switched off:

    ANTHROPIC_API_KEY=made-up uv run pytest tests/test_isolation.py
"""

import os
import pwd
from pathlib import Path

import anthropic
import openai
import pytest

# The variables in which the developer's shell may hold a key for a model
# service, or the address requests are sent to.
MODEL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


# ----- no key for a model service ------------------------------------------------------


def test_no_model_variable_of_the_shell_reaches_a_test() -> None:
    found = [name for name in MODEL_VARIABLES if name in os.environ]

    assert found == []


def test_the_home_folder_of_a_test_is_empty_and_not_the_developers() -> None:
    # The real home folder, as the system's list of users has it. It does not
    # depend on the HOME variable, which is what the fixture changes.
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)

    assert Path.home() != real_home
    assert Path.home().is_dir()
    assert list(Path.home().iterdir()) == []


def test_the_anthropic_library_finds_no_key() -> None:
    # The library looks in the environment, and in a folder under the home
    # folder where Anthropic's own sign-in is kept. A test has neither.
    client = anthropic.Anthropic()

    assert client.api_key is None
    assert client.auth_token is None
    assert client.base_url.host == "api.anthropic.com"  # not an address from the shell
    client.close()


def test_the_openai_library_finds_no_key() -> None:
    with pytest.raises(openai.OpenAIError, match="api_key"):
        openai.OpenAI()
