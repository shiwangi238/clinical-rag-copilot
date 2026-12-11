# Clinical RAG Copilot: grounded answers with verification safeguards

An agentic retrieval-augmented generation (RAG) copilot for IVF clinicians, orchestrated with **LangGraph** and powered by the **Claude API**. Most RAG demos trust the model to cite its sources. This one doesn't: before a clinician sees an answer, the code redacts patient identifiers, checks the evidence and verifies every claim.

> **Scope.** This is an open reference implementation of the architecture I designed for a production IVF copilot. The knowledge base is a small, hand-written set of summaries of public guidelines (HFEA, NICE, WHO, RCOG, ESHRE). It contains no proprietary code or patient data. It is not a medical device and must not be used for patient care.

## Architecture

```
question ──► redact ──► retrieve ──► evidence? ──no──► abstain
                                        │yes
                                        ▼
                                    generate ◄────────┐  (feedback: which sentences failed)
                                        │              │
                                        ▼              │
                                     verify ──fail─────┘  (bounded retries)
                                        │pass / retries exhausted
                                        ▼
                                    finalize ──► verified | partially_verified | abstained
```

| Node | What it does | Why it is a node and not a prompt rule |
|---|---|---|
| `redact` | Strips names, MRN/UHID, phone numbers, emails, dates and Aadhaar numbers. Keeps clinical values such as age, AMH and embryo grade. | Patient identifiers never reach the retriever, the LLM or the logs. |
| `retrieve` | BM25 over paragraph chunks with a minimum score threshold. | Questions outside the knowledge base end in an abstention, not a hallucinated answer. |
| `generate` | Claude (`claude-opus-5-5`) answers only from numbered sources, citing each sentence as `[S#]`. Server-side refusal fallback is enabled. | The model is swappable behind a `Generator` protocol. |
| `verify` | Each sentence must cite a source that was actually retrieved and share at least 50% of its content words with that source. | Catches uncited claims, made-up citations and citations that don't support the claim. |
| `finalize` | Removes unsupported sentences. If nothing survives, the copilot abstains. | The clinician sees only claims that passed verification. |

Every run produces a trace you can audit:

```
redact: 1 identifier(s) removed {'NAME': 1}
retrieve: ['S6:4.1', 'S1:4.1', 'S7:2.7', 'S3:2.1']
generate: attempt 1
verify: 3/3 sentences grounded
```

## Quick start

```bash
pip install -r requirements.txt

# Offline: deterministic extractive generator, no API key needed
python -m copilot "Patient: Anita Rao, 39, asks how many embryos should be transferred?" --offline --trace

# With Claude
export ANTHROPIC_API_KEY=...        # or: ant auth login
python -m copilot "What are the WHO 2021 reference limits for sperm motility?" --trace
```

From Python:

```python
from copilot.graph import ask
result = ask("How can OHSS risk be reduced in a patient with PCOS?")
print(result["answer"], result["status"])
```

## Tests

```bash
pytest -q        # 15 tests, fully offline
```

The tests cover redaction (identifiers removed, clinical values kept), retrieval ranking and out-of-domain rejection, each verifier failure mode, and the agent graph end to end. That includes the *verify → regenerate with feedback* loop and stripping unsupported claims once retries run out. The graph tests use a scripted generator, so every branch is exercised without network access.

## Design decisions

- **Deterministic safeguards around a probabilistic model.** Redaction and verification are plain code, so they are auditable, testable and run on every request.
- **Abstain over guess.** A low retrieval score or a fully unsupported answer produces an explicit "I could not find this" message.
- **Lexical verification as a floor.** Content-word overlap is a cheap, conservative check. In production I layer an NLI or LLM-as-judge entailment check on top. The `verify` node is where that plugs in.
- **Swappable components.** The retriever (BM25 → hybrid dense + sparse) and the generator (Claude ↔ offline baseline) sit behind small interfaces, so the graph doesn't change when you swap them.

## Project layout

```
copilot/
  redaction.py   PII/PHI redaction
  retriever.py   chunking + BM25
  llm.py         Claude generator and offline extractive baseline
  verify.py      sentence-level grounding verification
  graph.py       LangGraph state machine
  __main__.py    CLI
data/corpus/     curated guideline summaries, each with its reference
tests/
```

## Possible extensions

- Hybrid retrieval (embeddings + BM25) with a reranker
- Entailment-based verification with an NLI model or Claude as a judge
- Evaluation set of clinician questions with graded answers, tracking groundedness and abstention rate
- Corpus ingestion from PubMed abstracts with journal-allowlist checks
