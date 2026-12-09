import pytest

from customer_support.agent.product_view import (
    count_available_variants,
)


def test_count_available_variants():
    product = {
        "variants": {
            "item_1": {"available": True},
            "item_2": {"available": False},
            "item_3": {"available": True},
        }
    }

    assert count_available_variants(product) == 2


def test_no_available_variants():
    product = {
        "variants": {
            "item_1": {"available": False},
            "item_2": {"available": False},
        }
    }

    assert count_available_variants(product) == 0


def test_empty_variants():
    assert count_available_variants({"variants": {}}) == 0


def test_missing_availability_field():
    product = {
        "variants": {
            "item_1": {}
        }
    }

    with pytest.raises(ValueError):
        count_available_variants(product)
