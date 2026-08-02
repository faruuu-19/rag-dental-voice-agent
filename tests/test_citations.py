from app.schemas import RetrievalHit
from app.services.conversation import _normalize_citations


def _hit(source):
    return RetrievalHit(source=source, title=source, chunk_id=f"{source}:0", text="...", score=0.9)


HITS = [_hit("policy_cancellation_policy.md"), _hit("office_parking.md")]


def test_canonicalises_tag_casing():
    text = "We need 24 hours notice. [Source:policy_cancellation_policy.md]"
    assert "[source:policy_cancellation_policy.md]" in _normalize_citations(text, HITS)


def test_accepts_tag_without_extension():
    text = "Parking is out front. [source:office_parking]"
    assert "[source:office_parking.md]" in _normalize_citations(text, HITS)


def test_drops_tags_that_were_never_retrieved():
    text = "Whitening lasts a year. [source:made_up_document.md]"
    assert "made_up_document" not in _normalize_citations(text, HITS)


def test_keeps_tool_tags():
    text = "The total is 456. [source:calculator_tool]"
    assert "[source:calculator_tool]" in _normalize_citations(text, HITS)


def test_empty_text_is_safe():
    assert _normalize_citations("", HITS) == ""
