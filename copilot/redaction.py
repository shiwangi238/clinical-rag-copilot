"""PII / PHI redaction applied to user input *before* it reaches retrieval or an LLM.

Rule-based on purpose: it is deterministic, auditable and testable, which matters
more in a clinical setting than squeezing out the last few points of recall.
A production system would layer an NER model (e.g. a clinical de-identification
model) on top of these rules; the interface would stay the same.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: more specific patterns run first so they are not partially
# consumed by broader ones (e.g. an MRN that looks like a phone number).
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("MRN", re.compile(r"\b(?:MRN|UHID|Patient\s*ID|ID)\s*[:#]?\s*[A-Z0-9-]{4,}\b", re.I)),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    # 10-12 digits with optional separators and country code, e.g. +91 98765 43210, (020) 2345-6789
    ("PHONE", re.compile(r"(?<![\w/])(?:\+\d{1,3}[\s-]?)?\(?\d(?:[\s()-]{0,2}\d){9,11}\b")),
    ("DATE", re.compile(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|\d{4}-\d{2}-\d{2}"
        r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b",
        re.I,
    )),
    # Names introduced by an honorific or a "name:" style label.
    ("NAME", re.compile(
        r"\b(?:Mr|Mrs|Ms|Miss|Dr|Shri|Smt)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"
        r"|(?<=\b[Pp]atient:\s)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"
        r"|(?<=\b[Nn]ame:\s)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"
        r"|(?<=\b[Mm]y name is\s)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"
    )),
]


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def redact(text: str) -> RedactionResult:
    """Replace identifiers with typed placeholders such as ``[EMAIL]``.

    Clinical values (ages, AMH levels, embryo grades, day numbers) are kept,
    because the copilot needs them to answer the question.
    """
    counts: dict[str, int] = {}
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return RedactionResult(text=text, counts=counts)
