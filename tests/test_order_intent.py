"""Tests for the LLM-based intent interface.

Most tests intentionally do not call OpenRouter. They verify structured output
handling and the deterministic order-view mapping. Test actual language
understanding separately with opt-in live model evaluations.
"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from customer_support.agent.intent import (
    IntentAnalysis,
    IntentClassifier,
    select_order_views,
)


# 1. Order views derived from structured intents, not raw text
@pytest.mark.parametrize(
    "intents, expected",
    [
        (["order_status"], ["status"]),
        (["order_items"], ["items"]),
        (["order_shipping"], ["shipping"]),
        (["order_status", "order_items"], ["items", "status"]),
        (["cancel_request"], ["status"]),
        (["cancel_request", "order_items"], ["items", "status"]),
        (["return_request"], ["items", "status"]),
        (["return_request", "product_availability"], ["items", "status"]),
        (["product_availability"], []),
        (["cancel_policy_inquiry"], []),
        (["return_policy_inquiry"], []),
        (["cancel_withdrawal"], []),
        (["return_withdrawal"], []),
        ([], []),
    ],
)
def test_select_order_views(intents, expected):
    analysis = IntentAnalysis(intents=intents)
    assert select_order_views(analysis) == expected


# 2. Identity-only replies are not automatic authorization

def test_identity_only_has_no_new_order_views():
    analysis = IntentAnalysis(intents=[], identity_only=True)
    assert analysis.identity_only is True
    assert select_order_views(analysis) == []


def test_sensitive_payment_question_has_no_order_view_by_default():
    # This test verifies mapping for an empty-intent analysis.
    # It does not prove that an actual LLM will classify the sentence correctly.
    analysis = IntentAnalysis(intents=[])
    assert select_order_views(analysis) == []


# 3. Data minimization and contradictory requests

def test_policy_inquiry_does_not_request_private_order_data():
    analysis = IntentAnalysis(
        intents=["cancel_policy_inquiry", "return_policy_inquiry"]
    )
    assert select_order_views(analysis) == []


def test_return_withdrawal_does_not_request_order_data():
    analysis = IntentAnalysis(intents=["return_withdrawal"])
    assert select_order_views(analysis) == []


def test_cancel_request_can_also_request_items():
    analysis = IntentAnalysis(intents=["cancel_request", "order_items"])
    assert select_order_views(analysis) == ["items", "status"]


def test_ambiguous_intent_fails_closed():
    analysis = IntentAnalysis(
        intents=["return_request"], needs_clarification=True
    )
    assert select_order_views(analysis) == []


@pytest.mark.parametrize(
    "intents",
    [
        ["cancel_request", "cancel_withdrawal"],
        ["return_request", "return_withdrawal"],
    ],
)
def test_contradictory_intents_fail_closed(intents):
    assert select_order_views(IntentAnalysis(intents=intents)) == []


# 4. IntentClassifier communicates through structured LLM output

def test_classifier_calls_structured_llm_once():
    expected = IntentAnalysis(
        intents=["return_request", "product_availability"]
    )
    llm = Mock()
    structured_llm = Mock()
    llm.with_structured_output.return_value = structured_llm
    structured_llm.invoke.return_value = expected

    classifier = IntentClassifier(llm)
    result = classifier.classify(
        user_request="I want to return headphones and check T-shirt stock.",
        recent_conversation="Customer has verified their identity.",
    )

    assert result == expected
    llm.with_structured_output.assert_called_once_with(
        IntentAnalysis, method="function_calling"
    )
    structured_llm.invoke.assert_called_once()

    messages = structured_llm.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert "check T-shirt stock" in messages[1].content
    assert "Customer has verified" in messages[1].content


def test_classifier_rejects_non_structured_output():
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = {
        "intents": ["return_request"]
    }

    classifier = IntentClassifier(llm)
    with pytest.raises(ValueError, match="Invalid intent classifier output"):
        classifier.classify("I need to return my headphones.")


def test_cancel_intent_does_not_decide_policy_eligibility():
    # The intent layer can identify a request, but validating the
    # cancellation reason belongs to cancellation_policy.py.
    analysis = IntentAnalysis(intents=["cancel_request"])
    assert select_order_views(analysis) == ["status"]
