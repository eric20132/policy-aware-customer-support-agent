import json
from unittest.mock import MagicMock, call, Mock

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from customer_support.agent.graph import create_agent
from customer_support.agent.intent import IntentAnalysis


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

    adapter.get_policy.return_value = "Follow retail policy."
    return adapter


def test_agent_executes_tool_call(fake_intent):
    adapter = make_adapter()

    # Simulate official Retail Tool results
    adapter.execute.side_effect = [
        "yusuf_rossi_9620",
        {
            "order_id": "#W2378156",
            "user_id": "yusuf_rossi_9620",
            "status": "delivered",
        },
    ]

    model = MagicMock()

    model.bind_tools.return_value.invoke.side_effect = [
        # LLM Call 1: Look up user
        AIMessage(
            content="",
            tool_calls=[{
                "name": "find_user_id_by_name_zip",
                "args": {
                    "first_name": "Yusuf",
                    "last_name": "Rossi",
                    "zip": "19122",
                },
                "id": "call_001",
                "type": "tool_call",
            }],
        ),

        # LLM Call 2: Check order
        AIMessage(
            content="",
            tool_calls=[{
                "name": "get_order_details",
                "args": {
                    "order_id": "#W2378156",
                },
                "id": "call_002",
                "type": "tool_call",
            }],
        ),

        # LLM Call 3: Final answer
        AIMessage(
            content="Your order has been delivered."
        ),
    ]

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=fake_intent("order_status"),
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="I'm Yusuf Rossi, ZIP 19122. "
                            "Check the status of order #W2378156."
                )
            ]
        },
        config={
            "configurable": {
                "thread_id": "agent-test"
            }
        },
    )

    # Verify tool execution order
    assert adapter.execute.call_args_list == [
        call(
            "find_user_id_by_name_zip",
            first_name="Yusuf",
            last_name="Rossi",
            zip="19122",
        ),
        call(
            "get_order_details",
            order_id="#W2378156",
        ),
    ]

    # Verify identity was stored in LangGraph State
    assert result["verified_user_id"] == "yusuf_rossi_9620"

    # Verify authorized order result reached the LLM
    tool_messages = [
        msg for msg in result["messages"]
        if isinstance(msg, ToolMessage)
    ]

    order_data = json.loads(tool_messages[-1].content)

    assert order_data["status"] == "delivered"
    assert "delivered" in result["messages"][-1].content

def test_order_lookup_blocked_without_auth(fake_intent):
    adapter = make_adapter()
    model = MagicMock()

    model.bind_tools.return_value.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "get_order_details",
                "args": {"order_id": "#W2378156"},
                "id": "call_001",
                "type": "tool_call",
            }],
        ),
        AIMessage(content="Please verify your identity."),
    ]

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=fake_intent("order_status"),
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Check order #W2378156")
            ]
        },
        config={
            "configurable": {
                "thread_id": "unauthorized-test"
            }
        },
    )

    # The order tool must NEVER execute
    adapter.execute.assert_not_called()

    tool_messages = [
        msg for msg in result["messages"]
        if isinstance(msg, ToolMessage)
    ]

    assert "Access denied" in tool_messages[0].content


def test_agent_remembers_conversation():
    adapter = make_adapter()
    model = MagicMock()

    model.bind_tools.return_value.invoke.side_effect = [
        AIMessage(content="What is your ZIP code?"),
        AIMessage(content="Thank you for the ZIP code."),
    ]

    classifier = Mock()

    classifier.classify.side_effect = [
        IntentAnalysis(intents=[]),
        IntentAnalysis(
            intents=[],
            identity_only=True,
        ),
    ]

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=classifier,
    )

    config = {
        "configurable": {
            "thread_id": "memory-test"
        }
    }

    # First user message
    graph.invoke(
        {
            "messages": [
                HumanMessage(content="My name is Yusuf Rossi.")
            ]
        },
        config=config,
    )

    # Second user message, same thread
    graph.invoke(
        {
            "messages": [
                HumanMessage(content="My ZIP code is 19122.")
            ]
        },
        config=config,
    )

    # Inspect messages received by LLM on second call
    calls = model.bind_tools.return_value.invoke.call_args_list
    second_call_messages = calls[1].args[0]

    human_texts = [
        msg.content
        for msg in second_call_messages
        if isinstance(msg, HumanMessage)
    ]

    assert "My name is Yusuf Rossi." in human_texts
    assert "My ZIP code is 19122." in human_texts


def test_order_view_filtering_in_graph(fake_intent):
    adapter = make_adapter()

    expected_address = {
        "address1": "123 Example Street",
        "city": "Philadelphia",
        "state": "PA",
        "zip": "19122",
    }

    # Simulate Retail tool results
    adapter.execute.side_effect = [
        "yusuf_rossi_9620",
        {
            "order_id": "#W2378156",
            "user_id": "yusuf_rossi_9620",
            "status": "delivered",
            "address": expected_address,
            "items": ["Headphones", "Keyboard"],
            "payment_method_id": "credit_card_9513926",
        },
    ]

    model = MagicMock()

    model.bind_tools.return_value.invoke.side_effect = [
        # LLM Call 1: Identity lookup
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

        # LLM Call 2: Order lookup
        AIMessage(
            content="",
            tool_calls=[{
                "name": "get_order_details",
                "args": {"order_id": "#W2378156"},
                "id": "call_2",
            }],
        ),

        # LLM Call 3: Final answer
        AIMessage(content="Your order has been delivered."),
    ]

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=fake_intent(
            "order_status",
            "order_shipping",
        ),
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "I'm Yusuf Rossi, ZIP 19122. "
                        "What is the status and shipping "
                        "address of order #W2378156?"
                    )
                )
            ]
        },
        config={
            "configurable": {
                "thread_id": "filtering-test"
            }
        },
    )

    # Find the order tool result
    order_tool_messages = [
        msg for msg in result["messages"]
        if isinstance(msg, ToolMessage)
        and msg.name == "get_order_details"
    ]

    assert len(order_tool_messages) == 1

    order_data = json.loads(order_tool_messages[0].content)

    # Only requested fields should be exposed
    assert order_data == {
        "order_id": "#W2378156",
        "status": "delivered",
        "address": expected_address,
    }

    # Sensitive or unnecessary fields must be excluded
    assert "payment_method_id" not in order_data
    assert "user_id" not in order_data
    assert "items" not in order_data
