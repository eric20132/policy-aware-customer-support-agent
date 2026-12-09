from collections import Counter
from typing import Any


def validate_return_eligibility(
    order: dict[str, Any],
    user: dict[str, Any],
    verified_user_id: str,
    item_ids: list[str],
    payment_method_id: str,
) -> None:

    """Validate a delivered-order return before writing."""

    # 1. Identity and order ownership
    if not verified_user_id:
        raise PermissionError("Identity verification required.")

    if (
        order.get("user_id") != verified_user_id
        or user.get("user_id") != verified_user_id
    ):
        raise PermissionError("Order or account access denied.")

    # 2. Order must be delivered
    if order.get("status") != "delivered":
        raise ValueError(
            "Only delivered orders can be returned."
        )

    # 3. Validate requested items
    if(
        not isinstance(item_ids, list)
        or not item_ids
        or not all(
            isinstance(item_id, str) and item_ids
            for item_id in item_ids
        )
    ):
        raise ValueError("Valide return item IDs are required.")

    ordered_items = order.get("items", [])

    available_counts = Counter(
        item["item_id"]
        for item in ordered_items
    )

    requested_counts = Counter(item_ids)

    for item_id, quantity in requested_counts.items():
        if quantity > available_counts[item_id]:
            raise ValueError(
                "Requested return items are not in "
                "the order or exceed purchased quantity."
            )

    # 4. Validate refund destination
    payment_methods = user.get("payment_methods", {})

    if payment_method_id not in payment_methods:
        raise ValueError(
            "Payment method is not on hte customer's account."
        )

    payment_history = order.get("payment_history", [])

    if not payment_history:
        raise ValueError(
            "Original payment method cannot be verified."
        )

    original_payment_id = payment_history[0][
        "payment_method_id"
    ]

    method = payment_methods[payment_method_id]

    is_original = payment_method_id == original_payment_id
    is_gift_card = method.get("source") == "gift_card"

    if not (is_original or is_gift_card):
        raise ValueError(
            "Refund must use the original payment method "
            "or an existing gift card."
        )
