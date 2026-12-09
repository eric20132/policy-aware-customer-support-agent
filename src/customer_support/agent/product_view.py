def count_available_variants(product: dict) -> int:
    variants = product.get("variants")

    if not isinstance(variants, dict):
        raise ValueError("Product variants must be a dictionary.")

    for variant in variants.values():
        if not isinstance(variant, dict):
            raise ValueError("Invalid product variant.")

        if not isinstance(variant.get("available"), bool):
            raise ValueError("Invalid or missing availability field.")

    return sum(
        variant["available"] is True
        for variant in variants.values()
    )
