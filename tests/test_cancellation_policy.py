
import pytest

from customer_support.agent.cancellation_policy import (
    validate_cancel_eligibility,
)


@pytest.fixture
def pending_order():
    return {
        "order_id": "#W1234567",
        "user_id": "yusuf_rossi_9620",
        "status": "pending",
    }


def test_cancel_pending_order_allowed(pending_order):
    # Should not raise any exception
    validate_cancel_eligibility(
        order=pending_order,
        verified_user_id="yusuf_rossi_9620",
        reason="ordered by mistake",
    )


def test_cancel_delivered_order_blocked(pending_order):
    pending_order["status"] = "delivered"

    with pytest.raises(ValueError):
        validate_cancel_eligibility(
            order=pending_order,
            verified_user_id="yusuf_rossi_9620",
            reason="ordered by mistake",
        )


def test_cancel_invalid_reason_blocked(pending_order):
    with pytest.raises(ValueError):
        validate_cancel_eligibility(
            order=pending_order,
            verified_user_id="yusuf_rossi_9620",
            reason="found a cheaper product",
        )


def test_cancel_other_users_order_blocked(pending_order):
    with pytest.raises(PermissionError):
        validate_cancel_eligibility(
            order=pending_order,
            verified_user_id="another_user_123",
            reason="no longer needed",
        )


def test_cancel_without_authentication_blocked(pending_order):
    with pytest.raises(PermissionError):
        validate_cancel_eligibility(
            order=pending_order,
            verified_user_id=None,
            reason="no longer needed",
        )
