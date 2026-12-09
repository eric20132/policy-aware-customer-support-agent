"""Tool node: restrict tool calls, protect read results, and dispatch write proposals."""

import re

from langchain_core.messages import ToolMessage
from langgraph.errors import GraphInterrupt

from customer_support.agent.authorization import validate_order_access
from customer_support.agent.product_view import count_available_variants
from customer_support.agent.state import CustomerSupportState
from customer_support.agent.tool_results import (
    normalize_tool_result,
    project_order_view,
    serialize_tool_result,
)
from customer_support.agent.tool_schemas import ALLOWED_TOOLS
from customer_support.agent.workflows.cancellation import prepare_cancellation
from customer_support.agent.workflows.returns import prepare_return


def make_tools_node(adapter):
    """Enforce authorization and field filtering before exposing read-only results to the model."""

    def tools_node(state: CustomerSupportState):
        print(
            "[State] requested_views:",
            state.get("requested_views", "MISSING")
        )
        outputs = []
        pending_cancel = None
        pending_return = None
        tool_calls = state["messages"][-1].tool_calls

        # Prevent same-batch authentication bypass even if the model ignores parallel_tool_calls=False.
        if len(tool_calls) > 1:
            return {
                "messages": [
                    ToolMessage(
                        content="Only one tool call is allowed at a time.",
                        tool_call_id=call["id"],
                        name=call["name"],
                    )
                    for call in tool_calls
                ]
            }


        print(
            f"[Tool Batch] Count: {len(tool_calls)}, "
            f"Tools: {[call['name'] for call in tool_calls]}"
        )

        # Identity confirmed in previous graph steps
        verified_user_id = state.get("verified_user_id")

        print(f"[State] verified_user_id: {verified_user_id}")

        # New lookup results are saved for the NEXT graph step
        new_verified_user_id = verified_user_id

        for call in state["messages"][-1].tool_calls:
            name = call["name"]
            args = call["args"]

            print(f"\n[Tool Call] {name}: {args}")

            if name not in ALLOWED_TOOLS:
                content = f"Tool not allowed: {name}"

            else:
                try:
                    # A. Block private data access before identity lookup
                    if name in {
                        "get_order_details",
                        "get_user_details",
                    } and verified_user_id is None:
                        raise PermissionError(
                            "Please verify your identity first."
                        )

                    # B. Prevent access to another user's profile
                    if name == "get_user_details":

                        # Prevent cross-account access
                        if args.get("user_id") != verified_user_id:
                            print("[BLOCKED] Cross-account profile lookup")
                            raise PermissionError(
                                "Cannot access another user's profile."
                            )

                        # Prevent unnecessary profile lookup during cancellation
                        if state.get("cancellation_requested", False):
                            print("[BLOCKED] Unnecessary user profile lookup")
                            raise PermissionError(
                                "User profile lookup is not required "
                                "for this cancellation request."
                            )

                    # C. Validate requested views BEFORE order lookup
                    if name == "get_order_details":
                        selected_views = state.get("requested_views", [])

                        if not selected_views:
                            raise ValueError(
                                "No supported order view was requested."
                            )

                    # Delegate proposals to their workflows, which own cancellation and return business logic.
                    # Defer the ToolMessage until approval or execution responds to the original tool_call_id.
                    if name == "request_order_cancellation":
                        pending_cancel = prepare_cancellation(state, call, adapter)
                        continue

                    if name == "request_order_return":
                        pending_return = prepare_return(state, call, adapter)
                        continue

                    # D. Execute the official Retail tool
                    result = adapter.execute(name, **args)


                    # E. Store a successful user lookup
                    if name == "find_user_id_by_name_zip":
                        if (
                            not isinstance(result, str)
                            or not re.fullmatch(
                                r"[a-zA-Z0-9]+(?:_[a-zA-Z0-9]+)*_[0-9]+",
                                result,
                            )
                        ):
                            raise ValueError(
                                "Identity lookup returned an invalid user ID."
                            )

                        # Don't silently switch identities in one thread
                        if (
                            new_verified_user_id is not None
                            and result != new_verified_user_id
                        ):
                            raise PermissionError(
                                "A different account was found. "
                                "Start a new session."
                            )

                        new_verified_user_id = result

                    # F. Check order ownership before exposing the result
                    if name == "get_order_details":

                        order_data = normalize_tool_result(result)

                        if not isinstance(order_data, dict):
                            raise ValueError(
                                "Unexpected order result format."
                            )

                        validate_order_access(
                            order=order_data,
                            verified_user_id=verified_user_id,
                        )

                        # Keep full orders internal for validation; expose only fields needed for the current turn.
                        result = project_order_view(
                            order_data,
                            views=selected_views,
                        )

                    # G. Calculate product availability deterministically
                    elif name == "get_product_details":

                        product_data = normalize_tool_result(result)

                        if not isinstance(product_data, dict):
                            raise ValueError(
                                "Unexpected product result format."
                            )

                        available_count = count_available_variants(
                            product_data
                        )

                        total_count = len(product_data["variants"])

                        result = {
                            **product_data,
                            "total_variants": total_count,
                            "available_variants": available_count,
                            "unavailable_variants": total_count - available_count,
                        }
                        print(
                            "[PRODUCT ENRICHMENT]",
                            {
                                "product_id": result.get("product_id"),
                                "total_variants": result["total_variants"],
                                "available_variants": result["available_variants"],
                                "unavailable_variants": result["unavailable_variants"],
                            },
                        )


                    # Only authorized results reach the LLM
                    content = serialize_tool_result(result)

                except GraphInterrupt:
                    # Allow LangGraph to pause for external tool execution.
                    raise

                except ValueError as exc:
                    content = f"Tool request failed: {exc}"

                except PermissionError as exc:
                    content = f"Access denied: {exc}"

                except Exception as exc:
                    # Avoid returning internal error details to the LLM
                    content = (
                        f"Tool failed: {type(exc).__name__}. "
                        "Ask the customer to verify their information."
                    )


            outputs.append(
                ToolMessage(
                    content=content,
                    tool_call_id=call["id"],
                    name=name,
                )
            )

        updates = {"messages": outputs}

        if pending_cancel is not None:
            updates["pending_cancel"] = pending_cancel

        # Persist a successful identity lookup
        if new_verified_user_id != verified_user_id:
            updates["verified_user_id"] = new_verified_user_id

        if pending_return is not None:
            updates["pending_return"] = pending_return

        return updates


    return tools_node
