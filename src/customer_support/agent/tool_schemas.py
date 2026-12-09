"""Define model-visible tools; only approved workflows can call actual write tools."""

from copy import deepcopy

READ_TOOLS = frozenset({
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "list_all_product_types",
})
CANCELLATION_PROPOSAL_TOOL = "request_order_cancellation"
RETURN_PROPOSAL_TOOL = "request_order_return"
ALLOWED_TOOLS = READ_TOOLS | {CANCELLATION_PROPOSAL_TOOL, RETURN_PROPOSAL_TOOL}


def build_tool_schemas(adapter) -> list[dict]:
    """Validate official tools and build proposal schemas without modifying adapter-provided schemas."""
    official_schemas = adapter.get_tool_schemas()

    schema_by_name = {
        schema["function"]["name"]: schema
        for schema in official_schemas
    }

    required_official_tools = READ_TOOLS | {"cancel_pending_order"}

    missing = required_official_tools - schema_by_name.keys()

    if missing:
        raise ValueError(f"Missing Retail tools: {missing}")

    # Copy the official cancellation schema and adapt it to a proposal-only tool.
    proposal_schema = deepcopy(
        schema_by_name["cancel_pending_order"]
    )

    proposal_schema["function"]["name"] = CANCELLATION_PROPOSAL_TOOL

    proposal_schema["function"]["description"] = (
        "Submit a request to cancel a pending order for "
        "policy validation and application-managed customer "
        "approval. This tool does NOT cancel the order. "
        "Use it after the customer's identity is verified "
        "and the order ID and allowed reason are known. "
        "Do not request a separate chat confirmation: "
        "the application will present the approval prompt."
    )

    # Expose only read-only tools and proposal tools to the model.
    schemas = [
        schema_by_name[name]
        for name in sorted(READ_TOOLS)
    ]

    schemas.append(proposal_schema)

    return_proposal_schema = {
        "type": "function",
        "function": {
            "name": "request_order_return",
            "description": (
                "Propose returning items from a delivered order. "
                "This tool DOES NOT modify the order. "
                "When all required information is available, "
                "call this tool immediately without asking "
                "for another yes/no confirmation in chat. "
                "The application performs policy validation "
                "and handles customer approval through HITL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string"
                    },
                    "item_ids": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "refund_destination": {
                        "type": "string",
                        "enum": ["original", "gift_card"]
                    },
                    "gift_card_id": {
                        "type": "string",
                        "description": (
                            "Existing account gift card ID. "
                            "Required for gift_card destination "
                            "when multiple gift cards are available."
                        )
                    }
                },
                "required": [
                    "order_id",
                    "item_ids",
                    "refund_destination"
                ]
            }
        }
    }

    schemas.append(return_proposal_schema)
    return schemas
