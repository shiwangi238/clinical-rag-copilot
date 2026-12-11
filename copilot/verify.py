"""Grounding verification: every claim in the answer must be backed by a cited source.

This is the safeguard that sits between the generator and the user. It is
deliberately conservative: a sentence that cites nothing, cites a source that
was not retrieved, or shares too little content with the source it cites is
flagged as unsupported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retriever import Chunk, tokenize

_CITE = re.compile(r"\[(S\d+)\]")
# Split at sentence ends, but keep trailing citations with their sentence:
# both "claim [S1]. Next" and "claim. [S1] Next" split right before "Next".
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])")


@dataclass
class SentenceCheck:
    sentence: str
    citations: list[str]
    support: float
    ok: bool
    reason: str = ""


@dataclass
class VerificationReport:
    checks: list[SentenceCheck] = field(default_factory=list)

    @property
    def unsupported(self) -> list[SentenceCheck]:
        return [c for c in self.checks if not c.ok]

    @property
    def grounded_ratio(self) -> float:
        return 1.0 if not self.checks else sum(c.ok for c in self.checks) / len(self.checks)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and not self.unsupported


def split_sentences(answer: str) -> list[str]:
    parts: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if line:
            parts.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return parts


def support_score(sentence: str, chunk: Chunk) -> float:
    """Fraction of the sentence's content words that appear in the cited chunk."""
    words = set(tokenize(_CITE.sub("", sentence)))
    if not words:
        return 0.0
    return len(words & set(tokenize(chunk.text))) / len(words)


def verify_answer(answer: str, evidence: list[Chunk], min_support: float = 0.5) -> VerificationReport:
    by_id = {c.id: c for c in evidence}
    report = VerificationReport()
    for sent in split_sentences(answer):
        cites = _CITE.findall(sent)
        # Short connective sentences ("Here is a summary:") carry no claim.
        if not cites and len(tokenize(sent)) < 4:
            continue
        if not cites:
            report.checks.append(SentenceCheck(sent, [], 0.0, False, "no citation"))
            continue
        unknown = [c for c in cites if c not in by_id]
        if unknown:
            report.checks.append(SentenceCheck(sent, cites, 0.0, False, f"cites unretrieved source {unknown}"))
            continue
        best = max(support_score(sent, by_id[c]) for c in cites)
        ok = best >= min_support
        report.checks.append(SentenceCheck(sent, cites, best, ok, "" if ok else "weak support"))
    return report
