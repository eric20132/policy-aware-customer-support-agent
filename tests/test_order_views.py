
import pytest

from customer_support.agent.tool_results import project_order_view


@pytest.fixture
def sample_order():
    return {
        "order_id": "#W2378156",
        "user_id": "yusuf_rossi_9620",
        "status": "delivered",
        "items": [
            {"name": "Headphones", "price": 342.81},
            {"name": "Keyboard", "price": 272.33},
        ],
        "address": {
            "address1": "763 Broadway",
            "address2": "Suite 135",
            "city": "Philadelphia",
            "state": "PA",
            "country": "USA",
            "zip": "19122",
        },
        "payment_method_id": "credit_card_9513926",
    }


def test_status_view(sample_order):
    result = project_order_view(
        sample_order,
        views="status",
    )

    assert result == {
        "order_id": "#W2378156",
        "status": "delivered",
    }


def test_items_view(sample_order):
    result = project_order_view(
        sample_order,
        views="items",
    )

    assert result == {
        "order_id": "#W2378156",
        "items": [
            {"name": "Headphones", "price": 342.81},
            {"name": "Keyboard", "price": 272.33},
        ],
    }


def test_shipping_view(sample_order):
    result = project_order_view(
        sample_order,
        views="shipping",
    )

    assert result == {
        "order_id": "#W2378156",
        "address": sample_order["address"],
    }

    assert "payment_method_id" not in result
    assert "items" not in result


def test_multiple_views(sample_order):
    result = project_order_view(
        sample_order,
        views=["status", "items"],
    )

    assert set(result) == {
        "order_id",
        "status",
        "items",
    }

    assert "payment_method_id" not in result
    assert "address" not in result


def test_unsupported_view(sample_order):
    with pytest.raises(ValueError):
        project_order_view(
            sample_order,
            views="payment",
        )
