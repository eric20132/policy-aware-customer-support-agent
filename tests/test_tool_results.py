import json
import pytest


from pydantic import BaseModel

from customer_support.agent.tool_results import (
    serialize_tool_result,
    get_explicit_last_four,
)

from customer_support.agent.tool_results import (
    project_order_status,
)

class FakeOrderResult(BaseModel):
    order_id: str
    status: str
    payment_method_id: str

def test_order_status_excludes_sensitive_fields():
    order = {
        "order_id": "#W2378156",
        "user_id": "yusuf_rossi_9620",
        "status": "delivered",
        "payment_method_id": "credit_card_9513926",
        "address": "PRIVATE_ADDRESS",
        "items": ["keyboard", "thermostat"],
    }

    result = project_order_status(order)

    assert result == {
        "order_id": "#W2378156",
        "status": "delivered",
    }

    assert "payment_method_id" not in result
    assert "address" not in result
    assert "items" not in result


def test_order_status_missing_required_field():
    order = {
        "order_id": "#W2378156",
        "payment_method_id": "credit_card_9513926",
    }

    with pytest.raises(ValueError):
        project_order_status(order)


def test_serialize_pydantic_model():
    order = FakeOrderResult(
        order_id = "#W2378156",
        status = "delivered",
        payment_method_id="credit_card_9513926",
    )

    result = serialize_tool_result(order)
    data = json.loads(result)

    assert isinstance(result, str)
    assert data["status"] == "delivered"
    assert data["order_id"] == "#W2378156"
    assert data["payment_method_id"] == "credit_card_9513926"


def test_serialize_dictionary():
    result = serialize_tool_result({
        "order_id": "#W2378156",
        "status": "delivered",
    })

    data = json.loads(result)

    assert data["status"] == "delivered"


def test_payment_id_is_not_card_last_four():
    payment_method = {
        "id": "credit_card_9513926",
        "source": "credit_card",
    }

    assert get_explicit_last_four(payment_method) is None

def test_explicit_card_last_four():
    payment_method = {
        "id": "credit_card_9513926",
        "last_four": "2478",
    }

    assert get_explicit_last_four(payment_method) == "2478"
