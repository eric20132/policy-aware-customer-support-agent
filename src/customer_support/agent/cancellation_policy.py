
from customer_support.agent.authorization import (
    validate_order_access,
)


ALLOWED_CANCELLATION_REASONS = {
    "no longer needed",
    "ordered by mistake",
}


def validate_cancel_eligibility(
    order: dict,
    verified_user_id: str | None,
    reason: str,
) -> None:
    """
    Validate whether an order is eligible for cancellation.

    Does not execute a cancellation.
    """

    # 1. Check authenticated user owns the order
    validate_order_access(
        order=order,
        verified_user_id=verified_user_id,
    )

    # 2. Validate order ID
    order_id = order.get("order_id")

    if not isinstance(order_id, str) or not order_id:
        raise ValueError("Missing order ID.")

    # 3. Only pending orders can be cancelled
    if order.get("status") != "pending":
        raise ValueError(
            "Only pending orders can be cancelled."
        )

    # 4. Validate cancellation reason
    if reason not in ALLOWED_CANCELLATION_REASONS:
        raise ValueError(
            "Invalid cancellation reason."
        )
