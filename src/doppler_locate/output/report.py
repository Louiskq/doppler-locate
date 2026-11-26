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
    ("Radii are statistical only and NOT calibrated: on the one real recording with a known site, the best candidate was "
    "~20 km away while its 95% radius was 3-8 km. Treat a radius as a lower bound, not a guarantee."),
    ("Steady machinery or ventilation tones with a slow wobble can be mistaken for distant-aircraft Doppler curves; the "
    "tool does not yet reject them, so look at the plots before trusting a result."),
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
