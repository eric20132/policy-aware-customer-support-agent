from tau2.domains.retail.data_model import BaseOrder


def test_order_schema_matches_projection():
    fields = set(BaseOrder.model_fields)

    assert {
        "order_id",
        "user_id",
        "status",
        "items",
        "address",
    }.issubset(fields)

    assert "shipping_address" not in fields
