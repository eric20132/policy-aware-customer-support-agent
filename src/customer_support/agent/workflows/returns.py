"""Return workflow: prepare a proposal, obtain approval, revalidate, write, and verify the result."""

from langchain_core.messages import ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from customer_support.agent.authorization import validate_order_access
from customer_support.agent.state import CustomerSupportState, PendingReturn
from customer_support.agent.tool_results import normalize_tool_result, serialize_tool_result
from customer_support.agent.return_policy import validate_return_eligibility


def prepare_return(state: CustomerSupportState, call: dict, adapter) -> PendingReturn:
    """Read and validate the data needed for a proposal without performing writes."""
    verified_user_id = state.get("verified_user_id")
    args = call["args"]
    if not state.get("return_requested", False):
        raise PermissionError(
            "No active customer return request."
        )

    if verified_user_id is None:
        raise PermissionError(
            "Please verify your identity first."
        )

    order_id = args.get("order_id")
    item_ids = args.get("item_ids")
    destination = args.get("refund_destination")

    if not isinstance(order_id, str) or not order_id:
        raise ValueError("Missing order ID.")

    if destination not in {"original", "gift_card"}:
        raise ValueError("Invalid refund destination.")

    # Read full data internally for policy checks.
    # Do not expose these complete objects to the LLM.

    raw_order = adapter.execute(
        "get_order_details",
        order_id=order_id,
    )

    order_data = normalize_tool_result(raw_order)

    if not isinstance(order_data, dict):
        raise ValueError("Invalid order result.")

    # Verify order ownership before reading account payment data.
    validate_order_access(
        order=order_data,
        verified_user_id=verified_user_id,
    )

    raw_user = adapter.execute(
        "get_user_details",
        user_id=verified_user_id,
    )

    user_data = normalize_tool_result(raw_user)

    if not isinstance(user_data, dict):
        raise ValueError("Invalid user result.")

    # Resolve the customer selection to a verifiable payment method ID on the account.
    if destination == "original":
        payment_history = order_data.get(
            "payment_history", []
        )

        if not payment_history:
            raise ValueError(
                "Original payment method unavailable."
            )

        payment_method_id = payment_history[0]["payment_method_id"]

    else:
        payment_methods = user_data.get(
            "payment_methods", {}
        )

        gift_cards = [
            method_id
            for method_id, method in payment_methods.items()
            if method.get("source") == "gift_card"
        ]

        payment_method_id = args.get("gift_card_id")

        if not payment_method_id:
            if len(gift_cards) == 1:
                payment_method_id = gift_cards[0]
            else:
                raise ValueError(
                    "Please specify an existing gift card."
                )

    # Deterministic Policy validation
    validate_return_eligibility(
        order=order_data,
        user=user_data,
        verified_user_id=verified_user_id,
        item_ids=item_ids,
        payment_method_id=payment_method_id,
    )

    # Save proposal only; no database write yet
    pending_return: PendingReturn = {
        "order_id": order_id,
        "item_ids": list(item_ids),
        "payment_method_id": payment_method_id,
        "verified_user_id": verified_user_id,
        "tool_call_id": call["id"],
    }
    return pending_return


# Preserve the interrupt payload contract and require strict boolean approval.
def return_approval_node(state: CustomerSupportState):
    action = state.get("pending_return")

    if not action:
        raise ValueError(
            "No return request awaiting approval."
        )

    approved = interrupt({
        "action": "return_delivered_order_items",
        "order_id": action["order_id"],
        "item_ids": action["item_ids"],
        "payment_method_id": action["payment_method_id"],
        "question": (
            "Do you confirm this return request "
            "for the listed items and refund destination? "
            "Please answer yes or no."
        ),
    })

    if approved is not True:
        return {
            "return_approved": False,
            "return_requested": False,
            "pending_return": None,
            "messages": [
                ToolMessage(
                    content=(
                        "The customer declined the return. "
                        "No return request was submitted."
                    ),
                    tool_call_id=action["tool_call_id"],
                    name="request_order_return",
                )
            ],
        }

    return {"return_approved": True}


def make_return_execute_node(adapter):
    """Inject the tool adapter to build the execution node used after approval."""
    # Propagate GraphInterrupt so tau2 can execute the tool and resume the node.
    def return_execute_node(state: CustomerSupportState):
        print(
            "[RETURN EXECUTE] Node entered",
            flush=True,
        )
        action = state.get("pending_return")

        if not action or state.get("return_approved") is not True:
            raise PermissionError(
                "Return request has not been approved."
            )

        write_attempted = False

        try:
            verified_user_id = state.get("verified_user_id")

            if verified_user_id != action["verified_user_id"]:
                raise PermissionError("Identity changed.")

            # Approval does not guarantee eligibility; re-read the order and payment data before execution.
            current_order = adapter.execute(
                "get_order_details",
                order_id=action["order_id"],
            )

            current_user = adapter.execute(
                "get_user_details",
                user_id=verified_user_id,
            )

            order_data = normalize_tool_result(current_order)

            user_data = normalize_tool_result(current_user)

            # Revalidate policy and authorization
            validate_return_eligibility(
                order=order_data,
                user=user_data,
                verified_user_id=verified_user_id,
                item_ids=action["item_ids"],
                payment_method_id=action["payment_method_id"],
            )

            # Execute the real write operation
            write_attempted = True

            print(
                "[RETURN WRITE] Calling return_delivered_order_items",
                flush=True,
            )

            returned_order = adapter.execute(
                "return_delivered_order_items",
                order_id=action["order_id"],
                item_ids=action["item_ids"],
                payment_method_id=action["payment_method_id"],
            )

            result_data = normalize_tool_result(returned_order)

            if (
                result_data.get("order_id") != action["order_id"]
                or result_data.get("user_id") != verified_user_id
                or result_data.get("status") != "return requested"
            ):
                raise RuntimeError(
                    "Return tool result could not be verified."
                )

            # Verify the resulting status, items, and refund method before reporting success.
            post_order = adapter.execute(
                "get_order_details",
                order_id=action["order_id"],
            )

            post_data = normalize_tool_result(post_order)

            validate_order_access(
                order=post_data,
                verified_user_id=verified_user_id,
            )

            if (
                post_data.get("order_id") != action["order_id"]
                or post_data.get("status") != "return requested"
                or sorted(post_data.get("return_items") or [])
                != sorted(action["item_ids"])
                or post_data.get("return_payment_method_id")
                != action["payment_method_id"]
            ):
                raise RuntimeError(
                    "Post-return verification failed."
                )

            print(
                "[POST-RETURN VERIFICATION]",
                action["order_id"],
                post_data["status"],
            )

            content = serialize_tool_result({
                "order_id": action["order_id"],
                "status": "return requested",
                "item_ids": action["item_ids"],
                "message": (
                    "The return request was submitted. "
                    "The refund has not been confirmed "
                    "as completed."
                ),
            })

        except GraphInterrupt:
            # Let LangGraph pause and resume tool calls without treating interrupts as failures.
            raise

        except Exception as exc:
            print(
                "[RETURN ERROR]",
                type(exc).__name__,
                str(exc),
            )

            if write_attempted:
                content = (
                    "The return request outcome could not "
                    "be confirmed. Check the order status "
                    "before retrying."
                )
            else:
                content = (
                    "The return request was not submitted. "
                    "Eligibility or authorization checks failed."
                )

        return {
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=action["tool_call_id"],
                    name="request_order_return",
                )
            ],
            "pending_return": None,
            "return_approved": False,
            "return_requested": False,
        }


    return return_execute_node
