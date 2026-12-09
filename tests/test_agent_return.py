
import pytest

from customer_support.agent.return_policy import (
    validate_return_eligibility,
)


@pytest.fixture
def return_data():
    order = {
        "order_id": "#WTEST",
        "user_id": "customer_001",
        "status": "delivered",
        "items": [
            {"item_id": "item_1"},
            {"item_id": "item_1"},
            {"item_id": "item_2"},
        ],
        "payment_history": [
            {
                "transaction_type": "payment",
                "payment_method_id": "card_1",
            }
        ],
    }

    user = {
        "user_id": "customer_001",
        "payment_methods": {
            "card_1": {"source": "credit_card"},
            "card_2": {"source": "credit_card"},
            "gift_1": {"source": "gift_card"},
        },
    }

    return order, user


def check_return(order, user, items, method):
    validate_return_eligibility(
        order=order,
        user=user,
        verified_user_id="customer_001",
        item_ids=items,
        payment_method_id=method,
    )


def test_valid_return(return_data):
    order, user = return_data

    check_return(order, user, ["item_1"], "card_1")


def test_existing_gift_card_allowed(return_data):
    order, user = return_data

    check_return(order, user, ["item_2"], "gift_1")


def test_non_delivered_order_blocked(return_data):
    order, user = return_data
    order["status"] = "pending"

    with pytest.raises(ValueError):
        check_return(order, user, ["item_1"], "card_1")


def test_wrong_payment_method_blocked(return_data):
    order, user = return_data

    with pytest.raises(ValueError):
        check_return(order, user, ["item_1"], "card_2")


def test_excess_item_quantity_blocked(return_data):
    order, user = return_data

    with pytest.raises(ValueError):
        check_return(
            order,
            user,
            ["item_1", "item_1", "item_1"],
            "card_1",
        )


def test_cross_account_return_blocked(return_data):
    order, user = return_data
    order["user_id"] = "another_customer"

    with pytest.raises(PermissionError):
        check_return(order, user, ["item_1"], "card_1")
