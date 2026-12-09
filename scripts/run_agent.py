
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.types import Command

from customer_support.agent.graph import create_agent


def main():
    # Load the .env file from the project root
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    graph = create_agent()

    config = {
        "configurable": {
            "thread_id": "local-retail-demo"
        },
        "recursion_limit": 30,
    }

    print("Customer Support Agent started.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("!!!!!You!!!!!: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        # 1. Send the user message to LangGraph
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config,
        )

        # 2. Handle pending HITL approvals
        while result.get("__interrupt__"):
            approval_request = result["__interrupt__"][0].value

            print("\n[Approval Required]")
            print("Action:", approval_request["action"])
            print("Order ID:", approval_request["order_id"])

            # Cancellation-specific information
            if "reason" in approval_request:
                print("Reason:", approval_request["reason"])

            # Return-specific information
            if "item_ids" in approval_request:
                print(
                    "Return Items:",
                    approval_request["item_ids"],
                )

            if "refund_destination" in approval_request:
                print(
                    "Refund Destination:",
                    approval_request["refund_destination"],
                )

            print(
                "Question:",
                approval_request.get(
                    "question",
                    "Do you approve this action?",
                ),
            )

            # 3. Validate user approval input
            while True:
                answer = input(
                    "Confirm? (yes/no): "
                ).strip().lower()

                if answer in {"yes", "y", "no", "n"}:
                    break

                print("Please enter yes or no.")

            # 4. Convert input to a real Python boolean
            approved = answer in {"yes", "y"}

            print(
                "[HITL DEBUG] Resume value:",
                repr(approved),
                type(approved).__name__,
                flush=True,
            )

            # 5. Resume the interrupted LangGraph execution
            # IMPORTANT: Update result with the NEW graph output.
            result = graph.invoke(
                Command(resume=approved),
                config=config,
            )

            print(
                "[HITL DEBUG] Pending interrupts:",
                len(result.get("__interrupt__", [])),
                flush=True,
            )

        # Debug the most recent return tool result
        for message in reversed(result.get("messages", [])):
            if (
                isinstance(message, ToolMessage)
                and message.name == "request_order_return"
            ):
                print(
                    "\n[RETURN TOOL RESULT]",
                    message.content,
                    flush=True,
                )
                break

        # Inspect the final workflow state
        snapshot = graph.get_state(config)
        state_values = snapshot.values

        print(
            "[RETURN FINAL STATE]",
            {
                "pending_return": state_values.get("pending_return"),
                "return_approved": state_values.get("return_approved"),
            },
            flush=True,
        )

        # 6. Display the latest assistant response
        last_ai_message = next(
            (
                message
                for message in reversed(
                    result.get("messages", [])
                )
                if (
                    isinstance(message, AIMessage)
                    and message.text
                    and not message.tool_calls
                )
            ),
            None,
        )

        if last_ai_message:
            print(
                "\n!!!!!Agent!!!!!:",
                last_ai_message.text,
            )


if __name__ == "__main__":
    main()
