import pytest

from disaster_triage.context_review import review_context


@pytest.fixture
def evacuation():
    return {"category": "displaced_people_and_evacuations", "confidence": .81,
            "needs_review": False, "truncated": False}


@pytest.mark.parametrize("text", [
    "The evacuation was depicted in a movie. I hope the families find shelter in the next episode.",
    "The flood featured in the story is just a movie scene.",
    "A fictional episode shows people leaving flood-hit homes.",
])
def test_explicit_fiction_with_model_confirmation_has_no_calibrated_score(text, evacuation):
    result = review_context(text, evacuation, .6, .6)
    assert result == {"category": "not_humanitarian", "confidence": None, "needs_review": True,
                      "truncated": False, "context_reason": "fiction_context"}
    assert evacuation["confidence"] == .81


@pytest.mark.parametrize("text,confirm", [
    ("The evacuation was depicted in the movie. I hope the rescue happens in the next episode.", .59),
    ("The movie title appears in a fictional episode. A real flood shut the school today.", .95),
    ("The fire was depicted in a movie. I hope the story ends well in the next episode. A real wildfire is forcing evacuations near the studio now.", .95),
    ("The evacuation was not shown in the movie, which was highly rated. A separate evacuation is underway.", .95),
    ("They said it was just a movie scene. The people outside need rescue immediately.", .95),
])
def test_conflicting_context_or_low_confirmation_requires_human_review(text, confirm, evacuation):
    result = review_context(text, evacuation, confirm, .6)
    assert result == {**evacuation, "needs_review": True, "context_reason": "context_unclear"}


@pytest.mark.parametrize("text", [
    "A real flood forced families to evacuate while a film crew was working nearby.",
    "The movie was highly rated. After the screening, crews evacuated homes on three streets.",
    "A film crew happened to be nearby when the evacuation began.",
    "A storm damaged the school.",
])
def test_media_mentions_and_real_incidents_keep_the_model_suggestion(text, evacuation):
    assert review_context(text, evacuation, .99, .6) is evacuation
