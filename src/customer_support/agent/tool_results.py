import json
from typing import Any


def normalize_tool_result(result: Any) -> Any:
    """Normalize Pydantic and native results; callers enforce authorization and field filtering."""
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    return result


def serialize_tool_result(result) -> str:
    result = normalize_tool_result(result)

    if isinstance(result, (dict, list)):
        return json.dumps(
            result,
            ensure_ascii = False,
            default=str,
        )

    return str(result)

def get_explicit_last_four(payment_method: dict) -> str | None:
    value = payment_method.get("last_four")

    if value is None:
        return None

    value = str(value)

    return value if len(value) == 4 and value.isdigit() else None



ORDER_VIEW_FIELDS = {
    "status": {"status"},
    "items": {"items"},
    "shipping": {"address"},
}


def project_order_view(
    result,
    views: str | list[str] = "status",
) -> dict:
    result = normalize_tool_result(result)

    if not isinstance(result, dict):
        raise TypeError("Invalid order result format.")

    order_id = result.get("order_id")

    if not isinstance(order_id, str) or not order_id:
        raise ValueError("Missing order_id.")

    # Support a single view or multiple views
    if isinstance(views, str):
        views = [views]

    if not views:
        raise ValueError("At least one view is required.")

    filtered = {"order_id": order_id}

    for view in views:
        if view not in ORDER_VIEW_FIELDS:
            raise ValueError(f"Unsupported order view: {view}")

        for field in ORDER_VIEW_FIELDS[view]:
            if field not in result or result[field] is None:
                raise ValueError(f"Missing order field: {field}")

            filtered[field] = result[field]

    return filtered


# Keep the old function for compatibility
def project_order_status(result) -> dict:
    return project_order_view(result, views="status")
