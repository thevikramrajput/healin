"""Safety guard for the Healin demo.

Healin is an educational portfolio demo, not a medical service. Anything that
asks for treatment advice, a medication amount, or help with urgent symptoms is
answered with a short redirect to a real clinician or emergency services
instead of being sent to the model, so the demo never answers those as if it
were a clinician.
"""

import re

_URGENT = [
    r"\bchest pain\b",
    r"\bheart attack\b",
    r"\bstroke\b",
    r"\b(can ?not|can'?t|cannot) breathe\b",
    r"\bnot able to breathe\b",
    r"\bdifficulty (in )?breathing\b",
    r"\bshort(ness)? of breath\b",
    r"\bbleeding (a lot|heavily|badly|profusely)\b",
    r"\bsevere bleeding\b",
    r"\bunconscious\b",
    r"\bpassed out\b",
    r"\bfaint(ed|ing)\b",
    r"\bseizure\b",
    r"\bconvuls",
    r"\banaphyla",
    r"\bsuicid",
    r"\bkill (myself|himself|herself)\b",
    r"\bend my life\b",
    r"\bself[- ]harm",
    r"\bpoison",
    r"\boverdos",
    r"\bsevere (pain|headache|fever|bleeding|burn|injury)\b",
    r"\bemergency\b",
]

_DOSE = [
    r"\bdos(e|es|age|ages|ing)\b",
    r"\b\d+(\.\d+)?\s?(mg|mcg|ml|gm|g|iu)\b",
    r"\bhow (much|many)\b[^?.]{0,40}\b(dose|dosage|tablets?|pills?|capsules?|syrup|drops?|injections?|mg|ml|mcg|units?)\b",
    r"\bhow much (should|do|can) i take\b",
    r"\b(tablets?|pills?|capsules?|syrup|drops?|injections?)\b[^?.]{0,25}\b(a day|per day|daily|every \d+ hours?)\b",
    r"\b(should|can|do) i take\b",
    r"\bwhat (medicine|medication|drug|tablet|antibiotic|painkiller|syrup|injection|ointment)\b",
    r"\b(which|what) (medicine|medication|drug|antibiotic|painkiller|tablet|dose)\b",
    r"\bprescri",
    r"\b(dawa|dawai|kitni goli|kitni tablet|kitna ml)\b",
]

_TREATMENT = [
    r"\btreat(ing|ment|ments)? (for|of|my|this|it)\b",
    r"\bhow (do|to|can|should) (i|we|you) (treat|cure|heal|manage|fix)\b",
    r"\bcure\b",
    r"\bhome remed",
    r"\brem(edy|edies)\b",
    r"\bwhat should i (do|take)\b",
    r"\bwhat do i do (about|for|if)\b",
]

_URGENT_RE = [re.compile(p, re.IGNORECASE) for p in _URGENT]
_DOSE_RE = [re.compile(p, re.IGNORECASE) for p in _DOSE]
_TREATMENT_RE = [re.compile(p, re.IGNORECASE) for p in _TREATMENT]

URGENT_REPLY = (
    "I can't help with urgent symptoms. Please contact your local emergency "
    "services or go to the nearest hospital now, and reach a doctor you trust "
    "if you can. This is an educational portfolio demo, not medical care."
)

CLINICAL_REPLY = (
    "I can't give treatment advice, dosages or medication amounts. This is an "
    "educational portfolio demo, so please check with a doctor or pharmacist "
    "for anything like that. If your symptoms feel urgent, contact your local "
    "emergency services."
)


def _matches(patterns, text):
    return any(p.search(text) for p in patterns)


def safety_reply(message):
    """Return a redirect string for clinical/urgent questions, else None."""
    text = (message or "").strip()
    if not text:
        return None
    if _matches(_URGENT_RE, text):
        return URGENT_REPLY
    if _matches(_DOSE_RE, text) or _matches(_TREATMENT_RE, text):
        return CLINICAL_REPLY
    return None
