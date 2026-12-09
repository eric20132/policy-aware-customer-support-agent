from unittest.mock import MagicMock

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


from customer_support.agent.graph import create_agent
from customer_support.agent.intent import IntentAnalysis



expected_tools = {
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "cancel_pending_order",
    "list_all_product_types",
}

def make_adapter():
    adapter = MagicMock()

    #Simulate schemas returned by RetailToolAdapter
    names = list(expected_tools)

    adapter.get_tool_schemas.return_value = [
        {
            "type": "function",
            "function":{
                "name": name,
                "description": f"Mock {name}",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
        for name in names
    ]

    adapter.get_policy.return_value = (
        "Authenticate the user before disclosing order data."
    )

    return adapter

def test_only_permitted_tools_are_exposed():
    adapter = make_adapter()
    model = MagicMock()

    create_agent(adapter=adapter, llm_model=model)

    schemas = model.bind_tools.call_args.args[0]

    names = {
        schema["function"]["name"]
        for schema in schemas
    }

    assert names == {
        "find_user_id_by_name_zip",
        "get_user_details",
        "get_order_details",
        "get_product_details",
        "request_order_cancellation",
        "request_order_return",
        "list_all_product_types",
    }

    # The LLM must not see the real write tool
    assert "cancel_pending_order" not in names

    # The LLM can only submit cancellation proposals
    assert "request_order_cancellation" in names

def test_policy_is_in_system_prompt():
    adapter = make_adapter()
    model = MagicMock()

    intent_classifier = MagicMock()
    intent_classifier.classify.return_value = IntentAnalysis(
        intents=[],
        identity_only=False,
        needs_clarification=False,
    )


    model.bind_tools.return_value.invoke.return_value = (
        AIMessage(content="Please verify your identity")
    )

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=intent_classifier,
    )

    graph.invoke(
        {"messages": [HumanMessage(content="Hello")]},
        config={"configurable": {"thread_id": "policy-test"}},
    )

    messages = (
        model.bind_tools.return_value.invoke.call_args.args[0]
    )

    assert isinstance(messages[0], SystemMessage)
    assert adapter.get_policy.return_value in messages[0].content

def test_unapproved_write_tool_is_blocked():
    adapter = make_adapter()
    model = MagicMock()
    intent_classifier = MagicMock()

    intent_classifier.classify.return_value = IntentAnalysis(
        intents=["return_request"],
        identity_only=False,
        needs_clarification=False,
    )


    model.bind_tools.return_value.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "issue_refund",
                "args": {"order_id": "#W1234567"},
                "id": "call_refund",
            }],
        ),
        AIMessage(content="Refund not available."),
    ]

    graph = create_agent(
        adapter=adapter,
        llm_model=model,
        intent_classifier=intent_classifier,
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Refund my order.")
            ]
        },
        config={
            "configurable": {
                "thread_id": "blocked-write-test",
            }
        },
    )

    adapter.execute.assert_not_called()

    tool_messages = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert any(
        "Tool not allowed" in m.content
        for m in tool_messages
    )
