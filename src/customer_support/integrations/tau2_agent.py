
import json
import re

from dataclasses import dataclass
from uuid import uuid4

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import Command

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    ToolCall,
    ToolMessage as TauToolMessage,
    UserMessage as TauUserMessage,
)

from customer_support.agent.graph import create_agent
from customer_support.integrations.tau2_tools import (
    BenchmarkRetailAdapter,
)


@dataclass
class BridgeState:
    thread_id: str
    waiting_for: str | None = None
    tool_call_id: str | None = None


def parse_tool_result(content):
    if content is None:
        return None

    try:
        return json.loads(content)
    except (ValueError, TypeError):
        return content


def parse_approval(content):
    text = (content or "").strip().lower()

    if re.match(r"^(yes|y)(?:\b|$)", text):
        return True

    if re.match(r"^(no|n)(?:\b|$)", text):
        return False

    return None


class Tau2LangGraphAgent(HalfDuplexAgent[BridgeState]):

    def __init__(self, tools, domain_policy):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
        )

        adapter = BenchmarkRetailAdapter(
            domain_policy=domain_policy
        )

        # This is YOUR existing LangGraph.
        self.graph = create_agent(adapter=adapter)

    def get_init_state(self, message_history=None):
        history = message_history or []

        print(
            "[TAU2 INIT] History:",
            [
                (type(msg).__name__, getattr(msg, "content", None))
                for msg in history
            ],
            flush=True,
        )

        # A fresh tau2 conversation normally starts with
        # one assistant greeting supplied by the orchestrator.
        if history:
            is_initial_greeting = (
                len(history) == 1
                and isinstance(history[0], AssistantMessage)
                and not history[0].is_tool_call()
            )

            if not is_initial_greeting:
                raise NotImplementedError(
                    "Only a single initial assistant greeting "
                    "is supported. Existing conversation history "
                    "requires explicit state restoration."
                )

        return BridgeState(thread_id=str(uuid4()))


    def generate_next_message(self, message, state):
        config = {
            "configurable": {
                "thread_id": state.thread_id,
            },
            "recursion_limit": 30,
        }

        if state.waiting_for == "tool":
            if not isinstance(message, TauToolMessage):
                raise ValueError("Expected a tool result.")

            if message.id != state.tool_call_id:
                raise ValueError("Unexpected tool call ID.")

            if message.error:
                tool_result = {
                    "__tau2_error__": True,
                    "message": message.content,
                }
            else:
                tool_result = parse_tool_result(
                    message.content
                )

            result = self.graph.invoke(
                Command(resume=tool_result),
                config=config,
            )

        elif state.waiting_for == "approval":
            if not isinstance(message, TauUserMessage):
                raise ValueError("Expected user approval.")

            approved = parse_approval(message.content)

            if approved is None:
                return (
                    AssistantMessage.text(
                        "Please answer yes or no."
                    ),
                    state,
                )

            result = self.graph.invoke(
                Command(resume=approved),
                config=config,
            )

        else:
            if not isinstance(message, TauUserMessage):
                raise ValueError("Expected user message.")

            result = self.graph.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content=message.content or ""
                        )
                    ]
                },
                config=config,
            )

        return self._convert_result(result, state)

    def _convert_result(self, result, state):

        interrupts = result.get("__interrupt__", [])

        if interrupts:
            if len(interrupts) != 1:
                raise RuntimeError(
                    "Expected one interrupt at a time."
                )

            payload = interrupts[0].value

            # External Retail Tool
            if payload.get("kind") == "tau2_tool":
                call_id = str(uuid4())

                state.waiting_for = "tool"
                state.tool_call_id = call_id

                response = AssistantMessage.text(
                    "",
                    tool_calls=[
                        ToolCall(
                            id=call_id,
                            name=payload["name"],
                            arguments=payload["args"],
                        )
                    ],
                )

                return response, state

            # HITL confirmation
            if "action" in payload and "question" in payload:
                state.waiting_for = "approval"
                state.tool_call_id = None

                return (
                    AssistantMessage.text(
                        payload["question"]
                    ),
                    state,
                )

            raise RuntimeError(
                f"Unknown interrupt payload: {payload}"
            )

        state.waiting_for = None
        state.tool_call_id = None

        # Return the latest real agent response.
        last_ai = next(
            (
                msg
                for msg in reversed(result["messages"])
                if isinstance(msg, AIMessage)
                and msg.content
                and not msg.tool_calls
            ),
            None,
        )

        if last_ai is None:
            raise RuntimeError(
                "LangGraph completed without an assistant response."
            )

        return AssistantMessage.text(str(last_ai.content)), state
