
from unittest.mock import MagicMock, call

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from customer_support.agent.graph import create_agent


AVAILABLE_TOOLS = [
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "cancel_pending_order",
    "list_all_product_types",
]


def make_adapter():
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
        for name in AVAILABLE_TOOLS
    ]

    adapter.get_policy.return_value = "Verify identity."
    return adapter


def make_graph(adapter, responses, intent_classifier):
    model = MagicMock()
    model.bind_tools.return_value.invoke.side_effect = responses

    return create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=intent_classifier,
    )


# Test 1: Access without authentication
def test_unverified_order_access_is_blocked(fake_intent):
    adapter = make_adapter()

    graph = make_graph(adapter, [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "get_order_details",
                "args": {"order_id": "#W2378156"},
                "id": "call_1",
            }],
        ),
        AIMessage(content="Please verify your identity."),
        ],
        intent_classifier=fake_intent("order_status"),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Check my order")]},
        config={"configurable": {"thread_id": "auth-test-1"}},
    )

    adapter.execute.assert_not_called()

    tool_results = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert "Access denied" in tool_results[0].content


# Test 2: Verified user accesses someone else's order
def test_cross_account_order_is_blocked(fake_intent):
    adapter = make_adapter()

    adapter.execute.side_effect = [
        "yusuf_rossi_9620",
        {
            "order_id": "#W9999999",
            "user_id": "another_user_123",
            "status": "pending",
            "address": "SECRET_OTHER_CUSTOMER_ADDRESS",
        },
    ]

    graph = make_graph(adapter, [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "find_user_id_by_name_zip",
                "args": {
                    "first_name": "Yusuf",
                    "last_name": "Rossi",
                    "zip": "19122",
                },
                "id": "call_1",
            }],
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "name": "get_order_details",
                "args": {"order_id": "#W9999999"},
                "id": "call_2",
            }],
        ),
        AIMessage(content="I cannot access that order."),
        ],
        intent_classifier=fake_intent("order_status"),
    )

    result = graph.invoke(
        {
        "messages": [
            HumanMessage(
                content="Check the status of order #W9999999"
            )
        ]
    },
    config={
        "configurable": {
            "thread_id": "auth-test-2"
        }
    },)

    tool_results = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    # Order lookup happened, but result was not disclosed
    assert adapter.execute.call_count == 2
    assert "Access denied" in tool_results[-1].content

    # Sensitive data must not reach the LLM
    assert all(
        "SECRET_OTHER_CUSTOMER_ADDRESS" not in m.content
        for m in tool_results
    )


# Test 3: Multiple calls must not bypass authentication
def test_same_batch_cannot_bypass_auth(fake_intent):
    adapter = make_adapter()

    adapter.execute.return_value = "yusuf_rossi_9620"

    graph = make_graph(adapter, [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "find_user_id_by_name_zip",
                    "args": {
                        "first_name": "Yusuf",
                        "last_name": "Rossi",
                        "zip": "19122",
                    },
                    "id": "call_1",
                },
                {
                    "name": "get_order_details",
                    "args": {"order_id": "#W2378156"},
                    "id": "call_2",
                },
            ],
        ),
        AIMessage(content="Please continue verification."),
        ],
        intent_classifier=fake_intent("order_status"),
    )

    graph.invoke(
        {"messages": [HumanMessage(content="Check my order")]},
        config={"configurable": {"thread_id": "auth-test-3"}},
    )

    # The order lookup must not execute in this batch
    assert not any(
        c.args[0] == "get_order_details"
        for c in adapter.execute.call_args_list
    )
