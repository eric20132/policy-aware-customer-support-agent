from langgraph.types import interrupt
from customer_support.integrations.retail_tools import (
    RetailToolAdapter,
)

class BenchmarkRetailAdapter:
    """
    Keep the existing Retail tool schemas,
    but delegate execution to tau2.
    """

    def __init__(self, domain_policy: str):
        self.local_adapter = RetailToolAdapter()
        self.domin_policy = domain_policy

    def get_tool_schemas(self):
        return self.local_adapter.get_tool_schemas()

    def get_policy(self):
        return self.domin_policy

    def execute(self, name: str, **kwargs):
        # Pause LangGraph before any real tool execution.

        result = interrupt({
            "kind": "tau2_tool",
            "name": name,
            "args": kwargs,
        })

        if (
            isinstance(result, dict)
            and result.get("__tau2_error__")
        ):
            raise RuntimeError(
                result.get("message", "Tool execution failed.")
            )

        return result
