import pytest
from customer_support.agent.authorization import validate_order_access


def test_order_access_allowed():
    order = {
        "order_id": '#W2378156',
        "user_id": "yusuf_rossi_9620",
    }

    validate_order_access(
        order,
        verified_user_id = "yusuf_rossi_9620"
    )

def test_order_access_denied():
    order = {
         "order_id": "#W2378156",
        "user_id": "yusuf_rossi_9620",
    }

    with pytest.raises(PermissionError):
        validate_order_access(
            order,
            verified_user_id="another_user_123",
        )

def test_order_access_without_auth():
    order = {
        "order_id": "#W2378156",
        "user_id": "yusuf_rossi_9620",
    }
    with pytest.raises(PermissionError):
        validate_order_access(
            order,
            verified_user_id=None
        )
