import pytest

from app.services.planner import HeuristicPlanner


@pytest.fixture
def planner():
    return HeuristicPlanner()


def _name(planner, message):
    plan = planner.plan(message=message, user_id="u1")
    names = [c.arguments.get("full_name") for c in plan.tool_calls if c.name == "crm_tool"]
    return next((n for n in names if n), None)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("My name is Sana Malik and I prefer morning appointments", "Sana Malik"),
        ("I am Maria Gonzalez", "Maria Gonzalez"),
        ("My name is Sana", "Sana"),
    ],
)
def test_extracts_real_names(planner, message, expected):
    assert _name(planner, message) == expected


@pytest.mark.parametrize(
    "message",
    ["I'm back", "i'm back", "I'm anxious about the drill", "i'm late for my appointment"],
)
def test_ignores_common_false_name_matches(planner, message):
    assert _name(planner, message) is None


def test_false_name_match_does_not_disable_retrieval(planner):
    """"I'm anxious" used to register a customer named Anxious, which flipped
    requires_rag off and silently skipped retrieval for the turn."""
    assert planner.plan(message="Can I be sedated if I'm anxious?", user_id="u1").requires_rag


def test_routes_price_questions_to_catalog(planner):
    plan = planner.plan(message="How much is a root canal?", user_id="u1")
    assert "catalog_tool" in {c.name for c in plan.tool_calls}


def test_policy_question_uses_rag_without_tools(planner):
    plan = planner.plan(message="What is your cancellation policy?", user_id="u1")
    assert plan.requires_rag
    assert plan.tool_calls == []
