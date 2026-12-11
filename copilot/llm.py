"""Answer generators.

``ClaudeGenerator`` calls the Claude API. ``ExtractiveGenerator`` is a deterministic
offline stand-in, so the full agent graph can run in tests and CI without
network access or an API key.
"""
from __future__ import annotations

import os
from typing import Protocol

from .retriever import Chunk, tokenize

SYSTEM_PROMPT = """You are a clinical knowledge assistant for fertility (IVF) clinicians.
Answer ONLY from the numbered sources provided. Rules:
- Every sentence that states a fact must end with its citation(s), e.g. [S2] or [S1][S4].
- Use only the source ids you were given. Never invent sources, numbers or studies.
- If the sources do not answer the question, say so plainly instead of guessing.
- Be concise: at most 6 sentences. No preamble.
- This is decision support for clinicians, not a diagnosis for an individual patient."""


class Generator(Protocol):
    def generate(self, question: str, evidence: list[Chunk], feedback: str | None = None) -> str: ...


def format_evidence(evidence: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] ({c.source}) {c.text}" for c in evidence)


class ClaudeGenerator:
    def __init__(self, model: str | None = None, effort: str = "medium"):
        import anthropic  # imported lazily so the offline path has no hard dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("COPILOT_MODEL", "claude-opus-5-5")
        self.effort = effort

    def generate(self, question: str, evidence: list[Chunk], feedback: str | None = None) -> str:
        user = f"Sources:\n{format_evidence(evidence)}\n\nQuestion: {question}"
        if feedback:
            user += f"\n\nYour previous answer failed verification:\n{feedback}\nRewrite it so every claim is supported by the cited source."
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            # On a safety-classifier decline, the API reruns the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": user}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in response.content if b.type == "text").strip()


class ExtractiveGenerator:
    """Offline baseline: picks the evidence sentences most similar to the question
    and cites them. Deterministic, so the graph and verifier can be tested end to end."""

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, evidence: list[Chunk], feedback: str | None = None) -> str:
        q = set(tokenize(question))
        candidates = []
        for chunk in evidence:
            for sent in chunk.text.replace("; ", ". ").split(". "):
                sent = sent.strip().rstrip(".")
                if len(sent) > 20:
                    overlap = len(q & set(tokenize(sent)))
                    candidates.append((overlap, sent, chunk.id))
        candidates.sort(key=lambda x: x[0], reverse=True)
        picked = [f"{s}. [{cid}]" for o, s, cid in candidates[: self.max_sentences] if o > 0]
        return " ".join(picked) or "The available sources do not answer this question."


def default_generator(offline: bool = False) -> Generator:
    """Claude by default; the offline baseline with ``offline=True`` or COPILOT_OFFLINE=1."""
    if offline or os.environ.get("COPILOT_OFFLINE") == "1":
        return ExtractiveGenerator()
    return ClaudeGenerator()
