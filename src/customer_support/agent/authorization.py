def validate_order_access(
    order: dict,
    verified_user_id: str | None,
) -> None:
    # Identity has not been verified
    if verified_user_id is None:
        raise PermissionError(
            "User identity has not been verified."
        )

    if order.get("user_id") != verified_user_id:
        raise PermissionError(
            "Order does not belong to the verified user."
        )
