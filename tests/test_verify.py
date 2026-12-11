from copilot.retriever import Chunk
from copilot.verify import verify_answer

EVIDENCE = [
    Chunk("S1", "Doc", "ref", "Female age is the strongest predictor of live birth after IVF."),
    Chunk("S2", "Doc", "ref", "Multiple pregnancy is the biggest health risk of fertility treatment."),
]


def test_grounded_answer_passes():
    r = verify_answer("Female age is the strongest predictor of live birth after IVF [S1].", EVIDENCE)
    assert r.passed and r.grounded_ratio == 1.0


def test_uncited_claim_fails():
    r = verify_answer("Female age strongly predicts live birth after IVF treatment.", EVIDENCE)
    assert not r.passed and r.unsupported[0].reason == "no citation"


def test_hallucinated_source_fails():
    r = verify_answer("Female age is the strongest predictor of live birth [S9].", EVIDENCE)
    assert not r.passed and "unretrieved" in r.unsupported[0].reason


def test_citation_that_does_not_support_claim_fails():
    r = verify_answer("Acupuncture doubles implantation rates in all patients [S2].", EVIDENCE)
    assert not r.passed and r.unsupported[0].reason == "weak support"


def test_citation_after_full_stop_stays_with_its_sentence():
    answer = ("Female age is the strongest predictor of live birth after IVF. [S1] "
              "Multiple pregnancy is the biggest health risk of fertility treatment. [S2]")
    r = verify_answer(answer, EVIDENCE)
    assert len(r.checks) == 2 and r.passed
