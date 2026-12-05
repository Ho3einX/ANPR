"""Combine several OCR reads of the same plate into one result.

Rules (spec §3: never invent characters, flag uncertainty):
* Reads are normalised (A-Z0-9 only); empty reads are discarded.
* Optional confusable fix (O/0, I/1, S/5, ...) per read: a read is rewritten
  only when swapping look-alike glyphs makes it match a *more preferred*
  format pattern than it matched before, and exactly one such rewrite exists.
  This only re-interprets glyphs that were actually read; it never adds,
  removes or guesses characters. The raw reads are kept for auditing.
* The plate length is the confidence-weighted mode of the read lengths.
* Each character position is decided by a confidence-weighted vote among
  reads of that length. Only characters that were actually read can win.
* Positions whose winning share is below ``min_agreement``, low overall
  confidence, an invalid format or disagreeing lengths set ``needs_review``.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field

from .validation import PlateValidator, normalize

CONFUSABLE = {
    "O": "0", "0": "O", "D": "0", "Q": "0",
    "I": "1", "1": "I", "L": "1",
    "S": "5", "5": "S",
    "B": "8", "8": "B",
    "Z": "2", "2": "Z",
    "G": "6", "6": "G",
    "A": "4", "4": "A",
    "T": "7", "7": "T",
    "J": "3", "3": "J",  # '3' is often read as 'J' on blurred plates ("13" -> "IJ")
}


@dataclass
class VoteResult:
    text: str
    raw_text: str
    confidence: float
    agreement: list[float]
    n_reads: int
    valid: bool
    pattern: str | None
    needs_review: bool
    corrected: bool = False
    reasons: list[str] = field(default_factory=list)


def vote(reads: list[tuple], validator: PlateValidator | None = None,
         min_agreement: float = 0.6, min_confidence: float = 0.55,
         require_format: bool = True, fix_confusables: bool = True) -> VoteResult | None:
    """``reads``: (text, confidence) or (text, confidence, weight) tuples. The
    optional weight (e.g. relative image quality of the crop that was read)
    scales the read's vote; confidence alone feeds the reported confidence."""
    clean = []
    for r in reads:
        t, c = normalize(r[0]), float(r[1])
        wgt = float(r[2]) if len(r) > 2 else 1.0
        if t:
            clean.append((t, max(c, 1e-3), max(wgt, 1e-3)))
    if not clean:
        return None
    raw_voted, _, _, _ = _positional_vote(clean)

    corrected = False
    if validator is not None and fix_confusables:
        fixed = []
        for t, c, wgt in clean:
            f = fix_confusables_to_preferred(t, validator)
            if f is not None and f != t:
                corrected = True
                t = f
            fixed.append((t, c, wgt))
        clean = fixed

    text, agreement, conf, length_share = _positional_vote(clean)
    reasons: list[str] = []
    valid, pattern = True, None
    if validator is not None:
        vr = validator.validate(text)
        valid, pattern = vr.valid, vr.pattern
    if corrected and text != raw_voted:
        reasons.append("confusable_fix")
    else:
        corrected = False
    if any(a < min_agreement for a in agreement):
        reasons.append("low_agreement")
    if conf < min_confidence:
        reasons.append("low_confidence")
    if validator is not None and require_format and not valid:
        reasons.append("invalid_format")
    if length_share < 0.5:
        reasons.append("length_disagreement")
    needs_review = any(r != "confusable_fix" for r in reasons)
    return VoteResult(text=text, raw_text=raw_voted, confidence=round(conf, 4),
                      agreement=[round(a, 3) for a in agreement], n_reads=len(clean),
                      valid=valid, pattern=pattern, needs_review=needs_review,
                      corrected=corrected, reasons=reasons)


def _positional_vote(clean: list[tuple[str, float, float]]):
    by_len: dict[int, float] = defaultdict(float)
    for t, c, wgt in clean:
        by_len[len(t)] += c * wgt
    length = max(by_len.items(), key=lambda kv: (kv[1], kv[0]))[0]
    same = [(t, c, wgt) for t, c, wgt in clean if len(t) == length]
    # Reads 1-2 characters longer (plate border or a badge read as 'I', '1', ...)
    # support the vote through their best-aligned window of the voted length.
    # Characters are only ever dropped from the ends, never added.
    for t, c, wgt in clean:
        if 0 < len(t) - length <= 2 and same:
            windows = [t[i:i + length] for i in range(len(t) - length + 1)]
            best = max(windows, key=lambda win: sum(cw * sum(a == b for a, b in zip(win, s))
                                                    for s, _, cw in same))
            same.append((best, c, wgt * 0.8))
    chars, agreement, support_conf = [], [], []
    for i in range(length):
        w: dict[str, float] = defaultdict(float)
        for t, c, wgt in same:
            w[t[i]] += c * wgt
        ch, best = max(w.items(), key=lambda kv: kv[1])
        chars.append(ch)
        agreement.append(best / sum(w.values()))
        sup = [c for t, c, _ in same if t[i] == ch]
        support_conf.append(sum(sup) / len(sup))
    length_share = min(1.0, sum(c * wgt for _, c, wgt in same) / sum(by_len.values()))
    conf = float(sum(a * s for a, s in zip(agreement, support_conf)) / length) * (0.5 + 0.5 * length_share)
    return "".join(chars), agreement, conf, length_share


def fix_confusables_to_preferred(text: str, validator: PlateValidator, max_swaps: int = 3) -> str | None:
    """Return the look-alike rewrite of ``text`` that matches the most preferred
    pattern (lowest rank), using the fewest swaps, provided it is unique and
    better than what ``text`` already matches. Otherwise None."""
    cur = validator.validate(text)
    limit = cur.rank if cur.valid else len(validator.patterns)
    if limit == 0:
        return None  # already matches the preferred format
    idx = [i for i, ch in enumerate(text) if ch in CONFUSABLE]
    best: dict[tuple[int, int], set[str]] = {}
    for k in range(1, min(max_swaps, len(idx)) + 1):
        for combo in itertools.combinations(idx, k):
            t = list(text)
            for i in combo:
                t[i] = CONFUSABLE[t[i]]
            cand = "".join(t)
            vr = validator.validate(cand)
            if vr.valid and vr.rank < limit:
                best.setdefault((vr.rank, k), set()).add(cand)
    if not best:
        return None
    found = best[min(best)]
    return found.pop() if len(found) == 1 else None
