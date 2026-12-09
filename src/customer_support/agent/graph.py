"""Assembly entry point for the support graph; nodes and business rules live in separate modules."""

import os

from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition

from customer_support.agent.intent import IntentClassifier
from customer_support.agent.nodes.conversation import make_agent_node
from customer_support.agent.nodes.tools import make_tools_node
from customer_support.agent.prompts import build_system_prompt
from customer_support.agent.state import CustomerSupportState
from customer_support.agent.tool_schemas import build_tool_schemas
from customer_support.agent.workflows.cancellation import (
    cancellation_approval_node,
    make_cancel_execute_node,
)
from customer_support.agent.workflows.returns import (
    make_return_execute_node,
    return_approval_node,
)
from customer_support.integrations.retail_tools import RetailToolAdapter


def route_after_tools(state: CustomerSupportState):
    """Route valid proposals to approval and ordinary tool results back to the conversation node."""
    if state.get("pending_cancel") is not None:
        return "approval"
    if state.get("pending_return") is not None:
        return "return_approval"
    return "agent"


def create_agent(adapter=None, llm_model=None, intent_classifier=None):
    """Preserve the public interface and allow adapter, model, and classifier injection for offline tests."""
    if adapter is None:
        adapter = RetailToolAdapter()

    schemas = build_tool_schemas(adapter)
    if llm_model is None:
        llm_model = ChatOpenRouter(
            model=os.getenv(
                "OPENROUTER_MODEL",
                "nvidia/nemotron-3-ultra-550b-a55b:free",
            ),
            max_retries=2,
        )

    # Use the base model without bound tools for intent classification.
    if intent_classifier is None:
        intent_classifier = IntentClassifier(llm_model)
    llm_with_tools = llm_model.bind_tools(schemas, parallel_tool_calls=False)
    system_prompt = build_system_prompt(adapter.get_policy())

    # Inject dependencies through node factories rather than storing them in checkpointed conversation state.
    builder = StateGraph(CustomerSupportState)
    builder.add_node("agent", make_agent_node(
        llm=llm_with_tools,
        intent_classifier=intent_classifier,
        system_prompt=system_prompt,
    ))
    builder.add_node("tools", make_tools_node(adapter))
    builder.add_node("approval", cancellation_approval_node)
    builder.add_node("cancel_execute", make_cancel_execute_node(adapter))
    builder.add_node("return_approval", return_approval_node)
    builder.add_node("return_execute", make_return_execute_node(adapter))

    # Normal conversation: agent -> tools -> agent; tools_condition ends the graph when no tools are called.
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_conditional_edges("tools", route_after_tools)

    # Only strict True approval reaches a write node; rejection returns to the conversation.
    builder.add_conditional_edges(
        "return_approval",
        lambda state: "return_execute" if state.get("return_approved") is True else "agent",
    )
    builder.add_edge("return_execute", "agent")
    builder.add_conditional_edges(
        "approval",
        lambda state: "cancel_execute" if state.get("cancel_approved") is True else "agent",
    )
    builder.add_edge("cancel_execute", "agent")

    # Preserve a separate in-memory checkpointer for each graph.
    return builder.compile(checkpointer=InMemorySaver())
