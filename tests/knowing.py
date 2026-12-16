"""A stand-in for the model that judges in groups (``alignment match --method grouped``).

It reads the question and answers what a test says it knows. So a test need
not write down the answers in the order in which the groups are formed.
"""

import re
from dataclasses import dataclass, field

import pytest

from semantic_agent.agents.judge import ANSWER
from semantic_agent.agents.provider import ProviderError, Reply
from semantic_agent.agents.scripted import ScriptedProvider, calls

# What the stand-in knows: for a thing, its partner, the relation, and
# whether it is sure. A thing that is not here has no partner.
Known = dict[str, tuple[str, str, bool]]


@dataclass
class Knowing(ScriptedProvider):
    """A stand-in for a model: it reads the question and answers what it knows."""

    known: Known = field(default_factory=dict)
    # After so many requests it cannot be reached any more; None: always there.
    breaks_after: int | None = None

    def questions(self, round_: int) -> list[str]:
        """Return the questions it was sent in the first round, or in the second."""

        begins = "THINGS\n" if round_ == 1 else "THING 1\n"
        return [sent.text for sent in self.sent if sent.text.startswith(begins)]

    def send(self, text: str = "", answers: object = (), on_text: object = None) -> Reply:
        if self.breaks_after is not None and len(self.sent) >= self.breaks_after:
            msg = "the model cannot be reached"
            raise ProviderError(msg)
        self.replies = [self._first(text) if text.startswith("THINGS\n") else self._second(text)]
        return super().send(text)

    def _first(self, text: str) -> Reply:
        things, candidates = text.split("\nCANDIDATES\n")
        names = re.findall(r"^\d+\. class (\w+)", candidates, re.M)
        entries = []
        for number, name in re.findall(r"^(\d+)\. class (\w+)", things, re.M):
            partner = self.known.get(name, ("", "", True))[0]
            left = [names.index(partner) + 1] if partner in names else []
            entries.append({"thing": int(number), "candidates": left})
        return calls((ANSWER, {"things": entries}))

    def _second(self, text: str) -> Reply:
        entries: list[dict[str, object]] = []
        for block in text.split("\n\nTHING "):
            name = re.search(r"^class (\w+)", block, re.M)
            assert name is not None
            candidates = re.findall(r"^\d+\. class (\w+)", block, re.M)
            partner, relation, sure = self.known[name[1]]
            entries.append(
                {
                    "thing": len(entries) + 1,
                    "candidate": candidates.index(partner) + 1,
                    "relation": relation,
                    "sure": sure,
                    "reason": f"{name[1]} is {partner}.",
                }
            )
        return calls((ANSWER, {"things": entries}))


def the_model_is(monkeypatch: pytest.MonkeyPatch, model: ScriptedProvider) -> ScriptedProvider:
    """Let the run reach this stand-in in place of a real model."""

    monkeypatch.setattr(
        "semantic_agent.agents.providers.provider_for", lambda _config, *, report: model
    )
    return model
