from anpr.config import DEFAULT_PATTERNS, PlatePattern
from anpr.ocr.validation import PlateValidator, normalize
from anpr.ocr.voting import fix_confusables_to_preferred, vote

V = PlateValidator(DEFAULT_PATTERNS)
UK = PlateValidator([PlatePattern("uk", r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")])


def test_normalize_strips_separators():
    assert normalize(" ab-12 cde. ") == "AB12CDE"
    assert normalize("") == ""


def test_validator_patterns_and_rank():
    r = V.validate("AB12 CDE")
    assert r.valid and r.pattern == "uk" and r.rank == 0
    assert V.validate("AB1234").pattern == "eu_generic"
    assert not V.validate("ABCDEFG").valid  # no digit
    assert not V.validate("A1").valid


def test_majority_vote_clean():
    r = vote([("AB12CDE", 0.9), ("AB12CDE", 0.8), ("AB12CUE", 0.5)], V)
    assert r.text == "AB12CDE" and r.valid and not r.needs_review
    assert r.n_reads == 3


def test_vote_never_invents_characters():
    reads = [("AB12CDE", 0.6), ("AX12CDF", 0.6), ("QB12CDE", 0.6)]
    r = vote(reads, V)
    for i, ch in enumerate(r.text):
        assert ch in {t[i] for t, _ in reads}


def test_low_agreement_flags_review():
    r = vote([("AB12CDE", 0.7), ("XY34ZZT", 0.7)], V)
    assert r.needs_review and "low_agreement" in r.reasons


def test_low_confidence_flags_review():
    r = vote([("AB12CDE", 0.2)], V, min_confidence=0.55)
    assert r.needs_review and "low_confidence" in r.reasons


def test_invalid_format_flags_review():
    r = vote([("ABCDEFG", 0.95), ("ABCDEFG", 0.95)], V)
    assert not r.valid and r.needs_review and "invalid_format" in r.reasons


def test_confusable_fix_only_when_unique_and_audited():
    # 'I'->'1' and '0'->'O' make it match the UK format; raw text is kept
    r = vote([("GXI50GJ", 0.8), ("GXI50GJ", 0.7)], V)
    assert r.text == "GX15OGJ" and r.raw_text == "GXI50GJ"
    assert r.corrected and "confusable_fix" in r.reasons and not r.needs_review


def test_confusable_fix_not_applied_when_already_preferred():
    assert fix_confusables_to_preferred("AB12CDE", UK) is None


def test_confusable_fix_ambiguous_returns_none():
    # Every confusable position could flip; with a pattern allowing both, no unique answer
    v = PlateValidator([PlatePattern("x", r"^[A-Z0-9]{2}$")])
    assert fix_confusables_to_preferred("O0", v) is None


def test_length_mode_and_longer_reads_aligned():
    reads = [("AB12CDE", 0.7), ("IAB12CDE", 0.8), ("AB12CDE", 0.6)]  # border read as 'I'
    r = vote(reads, V)
    assert r.text == "AB12CDE"


def test_weights_prefer_sharper_reads():
    r = vote([("AB12CDE", 0.6, 1.0), ("AB12CDF", 0.6, 0.2), ("AB12CDF", 0.6, 0.2)], UK)
    assert r.text == "AB12CDE"


def test_empty_reads():
    assert vote([], V) is None
    assert vote([("--", 0.9), ("", 0.5)], V) is None
