"""LangGraph orchestration of the copilot.

    redact -> retrieve -> [no evidence?] -> abstain
                       -> generate -> verify -> [failed & retries left] -> generate
                                             -> finalize

Every safeguard is a node in the graph, not a prompt instruction, so it runs on
every request and shows up in the trace.
"""
from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import Generator, default_generator
from .redaction import redact
from .retriever import BM25Retriever, Chunk, load_corpus
from .verify import VerificationReport, verify_answer

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
ABSTAIN = ("I could not find this in the curated knowledge base, so I will not answer it. "
           "Please consult the clinical guidelines directly.")


class CopilotState(TypedDict, total=False):
    question: str
    safe_question: str
    redactions: dict[str, int]
    evidence: list[Chunk]
    draft: str
    report: VerificationReport
    attempts: int
    answer: str
    status: str            # "verified" | "partially_verified" | "abstained"
    trace: list[str]


def build_copilot(
    generator: Generator | None = None,
    corpus_dir: str | Path = DEFAULT_CORPUS,
    top_k: int = 4,
    max_retries: int = 1,
    min_support: float = 0.5,
):
    retriever = BM25Retriever(load_corpus(corpus_dir))
    gen = generator or default_generator()

    def redact_node(state: CopilotState) -> CopilotState:
        r = redact(state["question"])
        return {"safe_question": r.text, "redactions": r.counts, "attempts": 0,
                "trace": [f"redact: {r.total} identifier(s) removed {r.counts or ''}".strip()]}

    def retrieve_node(state: CopilotState) -> CopilotState:
        hits = retriever.search(state["safe_question"], k=top_k)
        evidence = [c for c, _ in hits]
        return {"evidence": evidence,
                "trace": state["trace"] + [f"retrieve: {[f'{c.id}:{s:.1f}' for c, s in hits]}"]}

    def generate_node(state: CopilotState) -> CopilotState:
        feedback = None
        if state.get("report") is not None:
            feedback = "\n".join(f"- \"{c.sentence}\" ({c.reason})" for c in state["report"].unsupported)
        draft = gen.generate(state["safe_question"], state["evidence"], feedback)
        n = state["attempts"] + 1
        return {"draft": draft, "attempts": n, "trace": state["trace"] + [f"generate: attempt {n}"]}

    def verify_node(state: CopilotState) -> CopilotState:
        report = verify_answer(state["draft"], state["evidence"], min_support)
        return {"report": report, "trace": state["trace"] + [
            f"verify: {len(report.checks) - len(report.unsupported)}/{len(report.checks)} sentences grounded"]}

    def finalize_node(state: CopilotState) -> CopilotState:
        report = state["report"]
        if report.passed:
            return {"answer": state["draft"], "status": "verified"}
        # Drop unsupported claims rather than show them to a clinician.
        kept = [c.sentence for c in report.checks if c.ok]
        if not kept:
            return {"answer": ABSTAIN, "status": "abstained"}
        return {"answer": " ".join(kept), "status": "partially_verified"}

    def abstain_node(state: CopilotState) -> CopilotState:
        return {"answer": ABSTAIN, "status": "abstained", "trace": state["trace"] + ["abstain: no evidence"]}

    def after_retrieve(state: CopilotState) -> str:
        return "generate" if state["evidence"] else "abstain"

    def after_verify(state: CopilotState) -> str:
        if state["report"].passed or state["attempts"] > max_retries:
            return "finalize"
        return "generate"

    g = StateGraph(CopilotState)
    g.add_node("redact", redact_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("verify", verify_node)
    g.add_node("finalize", finalize_node)
    g.add_node("abstain", abstain_node)
    g.add_edge(START, "redact")
    g.add_edge("redact", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "abstain": "abstain"})
    g.add_edge("generate", "verify")
    g.add_conditional_edges("verify", after_verify, {"generate": "generate", "finalize": "finalize"})
    g.add_edge("finalize", END)
    g.add_edge("abstain", END)
    return g.compile()


def ask(question: str, **kwargs) -> CopilotState:
    return build_copilot(**kwargs).invoke({"question": question})
