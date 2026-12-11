from copilot.redaction import redact


def test_removes_direct_identifiers():
    text = ("Patient: Priya Sharma, MRN: AB12345, email priya.s@example.com, "
            "phone +91 98765 43210, seen on 12/03/2026 by Dr. Mehta.")
    r = redact(text)
    for leaked in ["Priya", "Sharma", "AB12345", "priya.s@example.com", "98765", "12/03/2026", "Mehta"]:
        assert leaked not in r.text, leaked
    assert r.counts["EMAIL"] == 1 and r.counts["MRN"] == 1 and r.counts["DATE"] == 1


def test_keeps_clinical_values():
    text = "38 year old, AMH 0.9 ng/mL, AFC 6, day 5 blastocyst graded 4AA, 2 embryos available."
    r = redact(text)
    assert r.text == text
    assert r.total == 0


def test_aadhaar_number():
    assert "[AADHAAR]" in redact("Aadhaar 1234 5678 9012 on file").text
