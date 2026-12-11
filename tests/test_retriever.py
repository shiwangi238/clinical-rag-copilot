from copilot.graph import DEFAULT_CORPUS
from copilot.retriever import BM25Retriever, load_corpus


def retriever():
    return BM25Retriever(load_corpus(DEFAULT_CORPUS))


def test_corpus_loads_with_references():
    chunks = load_corpus(DEFAULT_CORPUS)
    assert len(chunks) >= 15
    assert all(c.reference for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_relevant_document_ranks_first():
    cases = {
        "What is the WHO lower reference limit for progressive sperm motility?": "Semen analysis",
        "How many embryos should be transferred for a 38 year old?": "Number of embryos",
        "How can OHSS risk be reduced in a PCOS patient?": "hyperstimulation",
        "What does Gardner grade 4AA mean for a blastocyst?": "Embryo morphology",
    }
    r = retriever()
    for query, expected in cases.items():
        top, _ = r.search(query, k=1)[0]
        assert expected.lower() in top.source.lower(), (query, top.source)


def test_out_of_domain_query_returns_nothing():
    assert retriever().search("best pizza toppings in Naples") == []
