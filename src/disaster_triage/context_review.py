"""Recognize explicit story framing in the optional local review preview."""

import re

_DEPICTION = re.compile(
    r"\b(?:showcased|depicted|portrayed|shown|dramatized|staged)\s+(?:in|for)\s+"
    r"(?:(?:the|this|that|a|an)\s+)?(?:movie|film|series|episode|scene)\b",
    re.IGNORECASE,
)
_AUDIENCE = re.compile(
    r"\b(?:movie|film|series|episode)\s+(?:name|title|rating|review)\b"
    r"|\b(?:next|previous|last)\s+episode\b|\b(?:highly|poorly)\s+rated\b",
    re.IGNORECASE,
)
_STORY = re.compile(
    r"\b(?:just|only)\s+(?:a|the)\s+(?:movie|film|tv)\s+(?:scene|plot|story)\b"
    r"|\bfictional\s+(?:movie|film|scene|plot|story|episode)\b",
    re.IGNORECASE,
)
_REAL_EVENT = re.compile(
    r"\b(?:real|actual|genuine|live)\b"
    r"|\b(?:actually|really)\s+(?:happened|occurred|injured|hurt|killed)\b"
    r"|\bin real life\b|\bnot\s+(?:just\s+)?(?:a\s+)?(?:movie scene|fictional scene|fiction)\b"
    r"|\b(?:separate|unrelated)\s+(?:incident|emergency|disaster|wildfire|flood|fire|evacuation)\b"
    r"|\b(?:not|never)\s+(?:showcased|depicted|portrayed|shown|dramatized|staged)\b"
    r"|\b(?:evacuation|rescue|flooding)\s+(?:is\s+)?(?:underway|ongoing|happening now)\b"
    r"|\b(?:need|needs)\s+(?:help|evacuation|rescue)\s+(?:now|right now|immediately)\b"
    r"|\b(?:at|near|outside)\s+(?:the\s+)?(?:film|filming|movie)\s+set\b",
    re.IGNORECASE,
)


def review_context(text, prediction, confirmation, threshold):
    """Suggest a context label only with both explicit wording and model support."""
    if not (_STORY.search(text) or (_DEPICTION.search(text) and _AUDIENCE.search(text))):
        return prediction
    if _REAL_EVENT.search(text) or confirmation < threshold:
        return {**prediction, "needs_review": True, "context_reason": "context_unclear"}
    if prediction["category"] == "not_humanitarian":
        return prediction
    return {**prediction, "category": "not_humanitarian", "confidence": None,
            "needs_review": True, "context_reason": "fiction_context"}
