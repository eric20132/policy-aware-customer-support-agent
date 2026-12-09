"""Cancellation workflow: prepare a proposal, obtain approval, revalidate, write, and verify the result."""

from langchain_core.messages import ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from customer_support.agent.authorization import validate_order_access
from customer_support.agent.state import CustomerSupportState, PendingCancellation
from customer_support.agent.tool_results import normalize_tool_result, serialize_tool_result
from customer_support.agent.cancellation_policy import validate_cancel_eligibility


def prepare_cancellation(state: CustomerSupportState, call: dict, adapter) -> PendingCancellation:
    """Read and validate the data needed for a proposal without performing writes."""
    verified_user_id = state.get("verified_user_id")
    args = call["args"]
    if not state.get("cancellation_requested", False):
        raise PermissionError(
            "No active customer cancellation request."
        )

    # A. Require identity verification
    if verified_user_id is None:
        raise PermissionError(
            "Please verify your identity first."
        )

    order_id = args.get("order_id")
    reason = args.get("reason")

    if not isinstance(order_id, str) or not order_id:
        raise ValueError("Missing order ID.")

    if not isinstance(reason, str):
        raise ValueError("Missing cancellation reason.")

    # B. Read current order details
    order_result = adapter.execute(
        "get_order_details",
        order_id=order_id,
    )

    order_data = normalize_tool_result(order_result)

    if not isinstance(order_data, dict):
        raise ValueError("Unexpected order reuslt formate.")

    # C. Enforce business policy and ownership
    validate_cancel_eligibility(
        order=order_data,
        verified_user_id=verified_user_id,
        reason=reason,
    )

    # D. Save an action proposal; do Not execute the write tool
    pending_cancel: PendingCancellation = {
        "order_id": order_id,
        "reason": reason,
        "tool_call_id": call["id"],
        "verified_user_id": verified_user_id,
    }

    # The approval or execution node will respond to the same tool_call_id.
    return pending_cancel


# Preserve the interrupt payload contract and require strict boolean approval.
def cancellation_approval_node(state: CustomerSupportState):
    action = state.get("pending_cancel")

    if not action:
        raise ValueError("No cancellation awaiting approval.")

    approved = interrupt({
        "action": "cancel_pending_order",
        "order_id": action["order_id"],
        "reason": action["reason"],
        "question": (
            "Do you confirm cancellation of this order? "
            "Please answer yes or no."
        ),
    })

    print(
        "[RETURN APPROVAL DEBUG]",
        repr(approved),
        type(approved).__name__,
        flush=True,
    )

    if approved is not True:
        return {
            "cancel_approved": False,
            "pending_cancel": None,
            "cancellation_requested": False,
            "messages": [
                ToolMessage(
                    content=(
                        "Cancellation declined by the customer."
                        "No cancellation was performed."
                    ),
                    tool_call_id=action["tool_call_id"],
                    name="request_order_cancellation",
                )
            ],
        }

    return {"cancel_approved": True}


def make_cancel_execute_node(adapter):
    """Inject the tool adapter to build the execution node used after approval."""
    # Propagate GraphInterrupt so tau2 can execute the tool and resume the node.
    def cancel_execute_node(state: CustomerSupportState):
        action = state.get("pending_cancel")

        if not action or state.get("cancel_approved") is not True:
            raise PermissionError(
                "Cancellation has not been approved."
            )

        # Track whether a write may have been attempted
        write_attempted = False

        try:
            verified_user_id = state.get("verified_user_id")

            # A. Make sure identity has not changed
            if verified_user_id != action["verified_user_id"]:
                raise PermissionError("Identity changed.")

            # The order may change while awaiting approval; re-fetch it before writing.
            current_order = adapter.execute(
                "get_order_details",
                order_id=action["order_id"],
            )

            order_data = normalize_tool_result(current_order)

            if not isinstance(order_data, dict):
                raise ValueError("Invalid order result.")

            # C. Revalidate authorization and cancellation policy
            validate_cancel_eligibility(
                order=order_data,
                verified_user_id=verified_user_id,
                reason=action["reason"],
            )

            # D. Execute the write operation
            print(
                "[WRITE EXECUTION]",
                action["order_id"],
                action["reason"],
            )

            write_attempted = True

            cancelled_order = adapter.execute(
                "cancel_pending_order",
                order_id=action["order_id"],
                reason=action["reason"],
            )

            result_data = normalize_tool_result(cancelled_order)

            # E. Check the cancellation tool response
            if (
                not isinstance(result_data, dict)
                or result_data.get("order_id") != action["order_id"]
                or result_data.get("user_id") != verified_user_id
                or result_data.get("status") != "cancelled"
            ):
                raise RuntimeError(
                    "Cancellation tool result could not be verified."
                )

            # Re-read the order after validating the write response to confirm the persisted status.
            post_order = adapter.execute(
                "get_order_details",
                order_id=action["order_id"],
            )

            post_data = normalize_tool_result(post_order)

            if not isinstance(post_data, dict):
                raise RuntimeError(
                    "Post-cancellation order result is invalid."
                )

            # Verify ownership of the re-read order
            validate_order_access(
                order=post_data,
                verified_user_id=verified_user_id,
            )

            if (
                post_data.get("order_id") != action["order_id"]
                or post_data.get("status") != "cancelled"
            ):
                raise RuntimeError(
                    "Post-cancellation status is not confirmed."
                )

            print(
                "[POST-WRITE VERIFICATION]",
                post_data["order_id"],
                post_data["status"],
            )

            # Only expose the minimal successful result to the LLM
            content = serialize_tool_result({
                "order_id": action["order_id"],
                "status": "cancelled",
            })

        except GraphInterrupt:
            # Propagate the benchmark tool interrupt.
            raise

        except (PermissionError, ValueError) as exc:
            if write_attempted:
                print(
                    "[CANCELLATION VERIFICATION ERROR]",
                    type(exc).__name__,
                    str(exc),
                )
                content = (
                    "Cancellation outcome could not be confirmed. "
                    "Check the order status before retrying."
                )
            else:
                content = f"Cancellation not executed: {exc}"

        except Exception as exc:
            print(
                "[CANCELLATION ERROR]",
                type(exc).__name__,
                str(exc),
            )

            # Do not automatically retry a write
            content = (
                "Cancellation outcome could not be confirmed. "
                "Check the current order status before retrying."
            )

        return {
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=action["tool_call_id"],
                    name="request_order_cancellation",
                )
            ],
            "pending_cancel": None,
            "cancel_approved": False,
            "cancellation_requested": False,
        }


    return cancel_execute_node
