"""Plain-language limitations and verdict wording shared by every output format."""

from __future__ import annotations

LIMITATIONS = [
    ("Only aircraft broadcasting ADS-B (or MLAT) in adsb.lol's data can be matched; a curve from any other aircraft is "
    "left unexplained."),
    ("adsb.lol coverage has gaps (receiver coverage, sampling every few seconds, no ground-roll tracks), so a real flyover "
    "can be missing from the data."),
    ("The model assumes straight sound propagation in still air at one speed of sound (set --temp); wind, refraction and "
    "ground reflections or multipath are not modelled."),
    ("Urban and wind noise hide faint ridges, and overlapping aircraft can corrupt ridges, so fewer curves may be extracted "
    "than aircraft passed."),
    ("A rough recording time and a search region are required to keep the search tractable; the clock offset trades off "
    "against position along a flight track, so with the time known only to +/-W one aircraft gives a stripe, not a point."),
    "Radii are conservative estimates from a tempered likelihood and are not yet calibrated on real recordings.",
    "A good fit alone is not evidence: a result is only called 'confident' after it passes the chance (decoy) test.",
]

VERDICT_TEXT = {
    "confident": "Confident match: passed the chance-level test.",
    "likely": "Likely match, but it was not tested against chance (run with --decoys 9 or more).",
    "ambiguous": "Ambiguous: several locations (or one aircraft only) fit equally well.",
    "no_confident_match": "No confident match. No location is claimed.",
}


def verdict_summary(verdict: str, reasons: list[str]) -> str:
    head = VERDICT_TEXT.get(verdict, verdict)
    return head + ("\n" + "\n".join(f"  - {r}" for r in reasons) if reasons else "")
