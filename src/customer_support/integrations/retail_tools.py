
from tau2.domains.retail.environment import get_environment


class RetailToolAdapter:
    """Integration layer for tau2-bench Retail tools."""

    def __init__(self):
        # Load Retail environment, database, and policy
        self.env = get_environment()

        # Map tool names to official Tool definitions
        self.tools = {
            tool.name: tool
            for tool in self.env.get_tools()
        }

    def list_tools(self) -> list[str]:
        """Return available tool names."""
        return sorted(self.tools.keys())

    def get_tool_schemas(self) -> list[dict]:
        """Return tool schemas for LLM tool calling."""
        return [
            tool.openai_schema
            for tool in self.tools.values()
        ]

    def get_policy(self) -> str:
        """Return the Retail domain policy."""
        return self.env.get_policy()

    def execute(self, name: str, **kwargs):
        """Execute an official Retail tool."""
        if name not in self.tools:
            raise ValueError(f"Unknown tool: {name}")

        return self.env.use_tool(name, **kwargs)
