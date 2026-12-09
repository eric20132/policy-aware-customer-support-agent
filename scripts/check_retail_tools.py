
from customer_support.integrations.retail_tools import (
    RetailToolAdapter,
)


def main():
    adapter = RetailToolAdapter()

    # 1. List tools
    tools = adapter.list_tools()
    print(f"Available tools: {len(tools)}")
    print(tools)

    # 2. Inspect schema
    schemas = adapter.get_tool_schemas()

    order_schema = next(
        schema for schema in schemas
        if schema["function"]["name"] == "get_order_details"
    )

    print("\nOrder tool schema:")
    print(order_schema)

    # 3. Execute read-only tool
    result = adapter.execute(
        "get_order_details",
        order_id="#W2378156",
    )

    print("\nOrder details:")
    print(result)


if __name__ == "__main__":
    main()
