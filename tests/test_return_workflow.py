"""Test the full return workflow offline to preserve approval and write behavior during refactoring."""

from copy import deepcopy
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command, interrupt

from customer_support.agent.graph import create_agent


@pytest.fixture
def return_workflow(fake_intent):
    order = {
        "order_id": "#WTEST",
        "user_id": "customer_001",
        "status": "delivered",
        "items": [{"item_id": "item_1"}],
        "payment_history": [{"payment_method_id": "card_1"}],
    }
    user = {
        "user_id": "customer_001",
        "payment_methods": {
            "card_1": {"source": "credit_card"},
            "gift_1": {"source": "gift_card"},
        },
    }

    def build(destination="original", *, external_tools=False, bad_post_read=False):
        adapter = MagicMock()
        names = [
            "find_user_id_by_name_zip", "get_user_details", "get_order_details",
            "get_product_details", "list_all_product_types", "cancel_pending_order",
        ]
        adapter.get_tool_schemas.return_value = [
            {"type": "function", "function": {
                "name": name, "description": name,
                "parameters": {"type": "object", "properties": {}},
            }}
            for name in names
        ]
        adapter.get_policy.return_value = "Verify identity before returns."
        writes = []

        def execute(name, **args):
            # Simulate tau2: interrupt tool execution and accept results from the external runner.
            if external_tools:
                return interrupt({"kind": "tau2_tool", "name": name, "args": args})
            if name == "find_user_id_by_name_zip":
                return user["user_id"]
            if name == "get_user_details":
                return deepcopy(user)
            if name == "get_order_details":
                result = deepcopy(order)
                if bad_post_read and writes:
                    result["return_items"] = []
                return result
            if name == "return_delivered_order_items":
                writes.append(args)
                order.update({
                    "status": "return requested",
                    "return_items": args["item_ids"],
                    "return_payment_method_id": args["payment_method_id"],
                })
                return deepcopy(order)
            raise AssertionError(f"Unexpected tool: {name}")

        adapter.execute.side_effect = execute
        model = MagicMock()
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "name": "find_user_id_by_name_zip", "args": {
                    "first_name": "Test", "last_name": "Customer", "zip": "12345",
                }, "id": "verify",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "request_order_return", "args": {
                    "order_id": "#WTEST", "item_ids": ["item_1"],
                    "refund_destination": destination,
                }, "id": "return",
            }]),
            AIMessage(content="Workflow finished."),
        ]
        classifier = fake_intent("return_request")
        graph = create_agent(adapter, model, classifier)
        config = {"configurable": {"thread_id": "return-test"}}
        result = graph.invoke({"messages": [HumanMessage(
            content="Please return item_1 from #WTEST."
        )]}, config)
        return graph, config, result, adapter, writes, classifier

    return build, order


def return_message(result):
    return next(m for m in result["messages"]
                if isinstance(m, ToolMessage) and m.tool_call_id == "return")


@pytest.mark.parametrize("destination,method", [("original", "card_1"), ("gift_card", "gift_1")])
def test_return_writes_only_after_approval(return_workflow, destination, method):
    build, _ = return_workflow
    graph, config, result, adapter, writes, classifier = build(destination)
    request = result["__interrupt__"][0].value
    assert request["action"] == "return_delivered_order_items"
    assert request["payment_method_id"] == method
    assert writes == []

    result = graph.invoke(Command(resume=True), config)
    assert writes == [{"order_id": "#WTEST", "item_ids": ["item_1"], "payment_method_id": method}]
    assert '"status": "return requested"' in return_message(result).content
    assert result["pending_return"] is None
    assert result["return_approved"] is False
    assert result["return_requested"] is False
    assert classifier.classify.call_count == 1
    # Read for the proposal, re-read before writing, then verify after writing; approval never bypasses validation.
    assert [c.args[0] for c in adapter.execute.call_args_list] == [
        "find_user_id_by_name_zip", "get_order_details", "get_user_details",
        "get_order_details", "get_user_details", "return_delivered_order_items",
        "get_order_details",
    ]


@pytest.mark.parametrize("approval", [False, "yes"])
def test_return_requires_boolean_approval(return_workflow, approval):
    build, _ = return_workflow
    graph, config, _, _, writes, _ = build()
    result = graph.invoke(Command(resume=approval), config)
    assert writes == []
    assert "declined" in return_message(result).content
    assert result["pending_return"] is None


@pytest.mark.parametrize("change", [{"status": "pending"}, {"user_id": "another_001"}])
def test_return_revalidates_after_approval(return_workflow, change):
    build, order = return_workflow
    graph, config, _, _, writes, _ = build()
    order.update(change)
    result = graph.invoke(Command(resume=True), config)
    assert writes == []
    assert "was not submitted" in return_message(result).content


def test_return_unconfirmed_write_is_not_retried(return_workflow):
    build, _ = return_workflow
    graph, config, _, _, writes, _ = build(bad_post_read=True)
    result = graph.invoke(Command(resume=True), config)
    assert len(writes) == 1
    assert "could not be confirmed" in return_message(result).content


def test_external_tool_interrupt_survives_proposal_and_execution(return_workflow):
    build, order = return_workflow
    graph, config, result, _, _, _ = build(external_tools=True)
    user = {"user_id": "customer_001", "payment_methods": {"card_1": {"source": "credit_card"}}}
    returned = {**order, "status": "return requested", "return_items": ["item_1"],
                "return_payment_method_id": "card_1"}
    # Cover identity lookup, proposal reads, HITL approval, pre-write reads, the write, and post-write verification.
    steps = [
        ("find_user_id_by_name_zip", "customer_001"),
        ("get_order_details", order), ("get_user_details", user),
        ("approval", True),
        ("get_order_details", order), ("get_user_details", user),
        ("return_delivered_order_items", returned), ("get_order_details", returned),
    ]
    for expected, response in steps:
        request = result["__interrupt__"][0].value
        if expected == "approval":
            assert request["action"] == "return_delivered_order_items"
        else:
            assert request["kind"] == "tau2_tool"
            assert request["name"] == expected
        result = graph.invoke(Command(resume=deepcopy(response)), config)
    assert not result.get("__interrupt__")
    assert '"status": "return requested"' in return_message(result).content
