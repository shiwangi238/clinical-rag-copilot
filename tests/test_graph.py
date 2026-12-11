from copilot.graph import ABSTAIN, DEFAULT_CORPUS, build_copilot
from copilot.llm import ExtractiveGenerator
from copilot.retriever import load_corpus


class ScriptedGenerator:
    """Returns pre-written drafts in order, to exercise the verify -> retry loop."""

    def __init__(self, drafts):
        self.drafts = list(drafts)
        self.feedback = []

    def generate(self, question, evidence, feedback=None):
        self.feedback.append(feedback)
        return self.drafts.pop(0)


def test_offline_end_to_end_is_verified_and_redacted():
    app = build_copilot(generator=ExtractiveGenerator())
    out = app.invoke({"question": "Patient: Anita Rao, 39, asks how many embryos should be transferred?"})
    assert out["status"] == "verified"
    assert "Anita" not in out["safe_question"]
    assert out["redactions"]["NAME"] == 1
    assert "[S" in out["answer"]


def test_out_of_scope_question_abstains():
    out = build_copilot(generator=ExtractiveGenerator()).invoke({"question": "Who won the 2011 cricket world cup?"})
    assert out["status"] == "abstained" and out["answer"] == ABSTAIN


def test_failed_verification_triggers_retry_with_feedback():
    gen = ScriptedGenerator([
        "Acupuncture guarantees pregnancy [S99].",
        "Multiple pregnancy is the single biggest health risk of fertility treatment [S{}].",
    ])
    app = build_copilot(generator=gen)
    # The second draft cites the chunk that actually states the claim.
    sid = next(c.id for c in load_corpus(DEFAULT_CORPUS) if c.text.startswith("Multiple pregnancy"))
    gen.drafts[1] = gen.drafts[1].replace("S{}", sid)

    out = app.invoke({"question": "What is the biggest risk of transferring multiple embryos?"})
    assert out["attempts"] == 2
    assert gen.feedback[0] is None and "unretrieved" in gen.feedback[1]
    assert out["status"] == "verified"


def test_unsupported_claims_are_removed_when_retries_exhausted():
    gen = ScriptedGenerator(["Acupuncture guarantees pregnancy in all women."] * 2)
    out = build_copilot(generator=gen, max_retries=1).invoke({"question": "Does OHSS risk depend on AMH level?"})
    assert out["status"] == "abstained"
    assert "Acupuncture" not in out["answer"]
