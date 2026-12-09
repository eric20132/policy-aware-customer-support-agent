"""Conversation state and pending actions; store data, never models or adapters."""

from typing import NotRequired, TypedDict

from langgraph.graph import MessagesState


class PendingCancellation(TypedDict):
    """Cancellation proposal snapshot; revalidate against the latest order after approval."""

    order_id: str
    reason: str
    tool_call_id: str
    verified_user_id: str


class PendingReturn(TypedDict):
    """Return proposal snapshot, including the resolved refund destination."""

    order_id: str
    item_ids: list[str]
    payment_method_id: str
    tool_call_id: str
    verified_user_id: str


class CustomerSupportState(MessagesState):
    # messages uses the MessagesState reducer; nodes return updates for the other fields.
    verified_user_id: NotRequired[str | None]
    requested_views: NotRequired[list[str]]

    pending_cancel: NotRequired[PendingCancellation | None]
    cancel_approved: NotRequired[bool]
    cancellation_requested: NotRequired[bool]

    pending_return: NotRequired[PendingReturn | None]
    return_approved: NotRequired[bool]
    return_requested: NotRequired[bool]
