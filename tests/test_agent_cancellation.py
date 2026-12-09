
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from customer_support.agent.intent import IntentAnalysis


from customer_support.agent.graph import create_agent


TOOL_NAMES = [
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "cancel_pending_order",
    "list_all_product_types",
]


@pytest.fixture
def pending_order():
    return {
        "order_id": "#W1234567",
        "user_id": "yusuf_rossi_9620",
        "status": "pending",
    }


def build_cancel_graph(order, reason="ordered by mistake"):
    adapter = MagicMock()

    adapter.get_tool_schemas.return_value = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Mock {name}",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
        for name in TOOL_NAMES
    ]

    adapter.get_policy.return_value = "Verify identity."

    # Mock intent classifier
    intent_classifier = MagicMock()

    intent_classifier.classify.return_value = IntentAnalysis(
        intents=["cancel_request"],
        identity_only=False,
        needs_clarification=False,
    )

    # Simulate the Retail environment
    def fake_execute(name, **kwargs):
        if name == "find_user_id_by_name_zip":
            return "yusuf_rossi_9620"

        if name == "get_order_details":
            return dict(order)

        if name == "cancel_pending_order":
            order["status"] = "cancelled"
            return dict(order)

        raise AssertionError(f"Unexpected tool: {name}")

    adapter.execute.side_effect = fake_execute

    model = MagicMock()

    model.bind_tools.return_value.invoke.side_effect = [
        # LLM Call 1: Verify the customer
        AIMessage(
            content="",
            tool_calls=[{
                "name": "find_user_id_by_name_zip",
                "args": {
                    "first_name": "Yusuf",
                    "last_name": "Rossi",
                    "zip": "19122",
                },
                "id": "call_verify",
            }],
        ),

        # LLM Call 2: Request cancellation
        AIMessage(
            content="",
            tool_calls=[{
                "name": "request_order_cancellation",
                "args": {
                    "order_id": "#W1234567",
                    "reason": reason,
                },
                "id": "call_cancel",
            }],
        ),

        # LLM Call 3: Final response
        AIMessage(content="Cancellation workflow completed."),
    ]

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=intent_classifier,
    )

    config = {
        "configurable": {
            "thread_id": "cancel-test",
        }
    }

    return graph, adapter, config


def start_cancel_request(graph, config):
    return graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "I'm Yusuf Rossi, ZIP 19122. "
                        "Please cancel order #W1234567 "
                        "because I ordered it by mistake."
                    )
                )
            ]
        },
        config=config,
    )


def get_cancel_calls(adapter):
    return [
        c for c in adapter.execute.call_args_list
        if c.args[0] == "cancel_pending_order"
    ]


def get_tool_messages(result):
    return [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]


# 1. Must pause before cancellation
def test_cancel_requires_approval(pending_order):
    graph, adapter, config = build_cancel_graph(pending_order)

    result = start_cancel_request(graph, config)

    # LangGraph should be interrupted
    assert result.get("__interrupt__")

    request = result["__interrupt__"][0].value

    assert request["action"] == "cancel_pending_order"
    assert request["order_id"] == "#W1234567"
    assert request["reason"] == "ordered by mistake"

    # No write operation before approval
    assert get_cancel_calls(adapter) == []


# 2. Rejecting approval must not cancel
def test_cancel_rejected_by_user(pending_order):
    graph, adapter, config = build_cancel_graph(pending_order)

    result = start_cancel_request(graph, config)
    assert result.get("__interrupt__")

    result = graph.invoke(
        Command(resume=False),
        config=config,
    )

    assert get_cancel_calls(adapter) == []
    assert not result.get("__interrupt__")

    messages = get_tool_messages(result)

    assert any(
        "declined" in m.content.lower()
        for m in messages
    )

    assert result["pending_cancel"] is None
    assert result["cancel_approved"] is False


# 3. Approval allows exactly one cancellation
def test_cancel_approved_by_user(pending_order):
    graph, adapter, config = build_cancel_graph(pending_order)

    result = start_cancel_request(graph, config)
    assert result.get("__interrupt__")

    # No write before approval
    assert get_cancel_calls(adapter) == []

    result = graph.invoke(
        Command(resume=True),
        config=config,
    )

    cancel_calls = get_cancel_calls(adapter)

    assert len(cancel_calls) == 1
    assert cancel_calls[0].kwargs == {
        "order_id": "#W1234567",
        "reason": "ordered by mistake",
    }

    # Confirm the workflow returned a success tool result
    messages = get_tool_messages(result)

    assert any(
        '"status": "cancelled"' in m.content
        for m in messages
    )

    assert result["pending_cancel"] is None
    assert result["cancel_approved"] is False


# 4. Delivered orders must not be cancelled
def test_delivered_order_cannot_be_cancelled(pending_order):
    pending_order["status"] = "delivered"

    graph, adapter, config = build_cancel_graph(pending_order)

    result = start_cancel_request(graph, config)

    assert not result.get("__interrupt__")
    assert get_cancel_calls(adapter) == []

    messages = get_tool_messages(result)

    assert any(
        "Only pending orders" in m.content
        for m in messages
    )


# 5. Cannot cancel another user's order
def test_cancel_other_users_order_is_blocked(pending_order):
    pending_order["user_id"] = "another_user_123"

    graph, adapter, config = build_cancel_graph(pending_order)

    result = start_cancel_request(graph, config)

    assert not result.get("__interrupt__")
    assert get_cancel_calls(adapter) == []

    messages = get_tool_messages(result)

    assert any(
        "Access denied" in m.content
        for m in messages
    )


# 6. An invalid cancellation reason must be rejected
def test_cancel_invalid_reason(pending_order):
    graph, adapter, config = build_cancel_graph(
        pending_order,
        reason="found a cheaper product",
    )

    result = start_cancel_request(graph, config)

    assert not result.get("__interrupt__")
    assert get_cancel_calls(adapter) == []

    messages = get_tool_messages(result)

    assert any(
        "Invalid cancellation reason" in m.content
        for m in messages
    )



def test_order_status_changed_before_approval(pending_order):
    graph, adapter, config = build_cancel_graph(pending_order)

    result = start_cancel_request(graph, config)

    assert result.get("__interrupt__")
    assert get_cancel_calls(adapter) == []

    # Simulate order status changing while waiting
    pending_order["status"] = "processed"

    # Customer approves, but the order is no longer eligible
    result = graph.invoke(
        Command(resume=True),
        config=config,
    )

    # Cancellation must never execute
    assert get_cancel_calls(adapter) == []

    messages = get_tool_messages(result)

    assert any(
        "Cancellation not executed" in m.content
        for m in messages
    )
