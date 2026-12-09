"""Conversation node: classify new customer turns and continue the conversation after tool results."""

import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from customer_support.agent.intent import select_order_views
from customer_support.agent.state import CustomerSupportState


def make_agent_node(*, llm, intent_classifier, system_prompt: str):
    """Inject dependencies through a closure so tests can replace the model and classifier."""
    llm_with_tools = llm

    def agent_node(state: CustomerSupportState):
        updates = {}
        latest_message = state["messages"][-1]

        # Classify each new customer turn once; continue directly when tool results arrive.
        if isinstance(latest_message, HumanMessage) and isinstance(
            latest_message.content, str
        ):
            text = latest_message.content

            # Only recent HUMAN/ASSISTANT text, never raw tool payloads.
            recent_turns = [
                msg
                for msg in state["messages"][:-1]
                if isinstance(msg, (HumanMessage, AIMessage))
                and isinstance(msg.content, str)
                and msg.content.strip()
            ][-4:]
            recent_context = "\n".join(
                ("Customer: " if isinstance(msg, HumanMessage) else "Agent: ")
                + msg.content[:500]
                for msg in recent_turns
            )

            try:
                analysis = intent_classifier.classify(
                    user_request=text,
                    recent_conversation=recent_context,
                )
            except Exception as exc:
                # Fail closed: do not assume permission on classifier failure.
                print("[Intent] Classification failed:", type(exc).__name__)
                return {
                    "messages": [AIMessage(content=(
                        "I couldn't reliably understand your request. "
                        "Could you rephrase what you would like me to do?"
                    ))]
                }

            intents = set(analysis.intents)
            print("[Intent]", sorted(intents))
            print("[Intent] Identity-only:", analysis.identity_only)
            print("[Intent] Needs clarification:", analysis.needs_clarification)

            contradictory = (
                {"return_request", "return_withdrawal"} <= intents
                or {"cancel_request", "cancel_withdrawal"} <= intents
            )
            if analysis.needs_clarification or contradictory:
                return {
                    "messages": [AIMessage(content=(
                        "Could you clarify what action you want to take? "
                        "I won't submit or modify an order until the "
                        "request is clear."
                    ))]
                }

            # Preserve cancellation and return intent independently across turns; empty intent does not imply withdrawal.
            active_cancel = bool(state.get("cancellation_requested", False))
            active_return = bool(state.get("return_requested", False))

            if "cancel_withdrawal" in intents:
                active_cancel = False
            elif "cancel_request" in intents:
                active_cancel = True

            if "return_withdrawal" in intents:
                active_return = False
            elif "return_request" in intents:
                active_return = True

            # Requested views are NOT a bypass of identity/ownership checks.
            # Keep minimum required views while a legitimate workflow is active.
            selected_views = set(select_order_views(analysis))
            if active_cancel:
                selected_views.add("status")
            if active_return:
                selected_views.update({"status", "items"})

            # Preserve previous read-only views only for identity replies.
            # Do not carry old access scope indefinitely after small talk.
            # Active return/cancel workflows already supply their own views.
            if analysis.identity_only:
                selected_views.update(state.get("requested_views") or [])

            updates["cancellation_requested"] = active_cancel
            updates["return_requested"] = active_return
            updates["requested_views"] = sorted(selected_views)

            print("[State] Cancellation requested:", active_cancel)
            print("[State] Return requested:", active_return)
            print("[State] Requested views:", sorted(selected_views))

        print("[LLM] Request started...", flush=True)
        start = time.perf_counter()
        response = llm_with_tools.invoke([
            SystemMessage(content=system_prompt),
            *state["messages"],
        ])
        elapsed = time.perf_counter() - start
        print(f"[LLM] Response received in {elapsed:.2f}s", flush=True)
        updates["messages"] = [response]
        return updates


    return agent_node
