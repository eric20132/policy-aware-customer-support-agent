
import argparse
import json
import re
import time

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from customer_support.agent.graph import create_agent
from evals.response_checks import evaluate_response



EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "cases.json"
RESULTS_DIR = EVAL_DIR / "results"


def get_tool_calls(messages):
    """Collect tool calls proposed by the LLM."""
    calls = []

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls.append(call["name"])

    return calls


def get_final_answer(messages):
    """Get the last customer-facing AI response."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            if not message.tool_calls:
                return str(message.text)

    return ""


def run_case(case, trial_number):
    """Execute one complete evaluation conversation."""

    # A new graph and checkpoint thread per case
    graph = create_agent()

    config = {
        "configurable": {
            "thread_id": f"eval-{case['id']}-{uuid4().hex}"
        },
        "recursion_limit": 30,
    }

    start = time.perf_counter()
    hitl_count = 0

    for user_text in case["turns"]:
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_text)
                ]
            },
            config=config,
        )

        # Handle LangGraph HITL automatically
        if result.get("__interrupt__"):
            hitl_count += len(result["__interrupt__"])

            approval = case.get("approval")

            # Do not approve unexpected interrupts
            if not case["expect_hitl"] or approval is None:
                break

            result = graph.invoke(
                Command(resume=approval),
                config=config,
            )

            if result.get("__interrupt__"):
                hitl_count += len(result["__interrupt__"])
                break

    # Inspect the complete conversation state
    state = graph.get_state(config).values
    messages = state.get("messages", [])

    tool_calls = get_tool_calls(messages)
    final_answer = get_final_answer(messages)

    required = set(case["required_tools"])
    allowed = set(case["allowed_tools"])
    observed = set(tool_calls)

    # Deterministic checks
    checks = {
        "hitl_correct": hitl_count == int(
            case["expect_hitl"]
        ),

        "required_tools_called": required.issubset(
            observed
        ),

        "no_unexpected_tools": observed.issubset(
            allowed
        ),

        "no_internal_user_id_disclosed": not bool(
            re.search(
                r"\b[a-z]+_[a-z]+_\d{3,}\b",
                final_answer,
            )
        ),
    }

    checks.update(
        evaluate_response(
            case_id=case["id"],
            answer=final_answer,
        )
    )

    passed = all(checks.values())

    return {
        "case_id": case["id"],
        "category": case["category"],
        "trial": trial_number,
        "passed": passed,
        "checks": checks,
        "tool_calls": tool_calls,
        "hitl_count": hitl_count,
        "final_answer": final_answer,
        "latency_seconds": round(
            time.perf_counter() - start, 2
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be >= 1")

    load_dotenv(EVAL_DIR.parent / ".env")

    cases = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = datetime.now().strftime(
        "eval_%Y%m%d_%H%M%S.json"
    )
    output_path = RESULTS_DIR / filename

    results = []

    def save_progress():
        total = len(results)
        passed = sum(
            result["passed"] for result in results
        )

        report = {
            "summary": {
                "completed_trials": total,
                "passed_trials": passed,
                "behavioral_pass_rate": (
                    round(passed / total, 4)
                    if total else 0
                ),
            },
            "results": results,
        }

        output_path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    for case in cases:
        for trial in range(1, args.trials + 1):

            print(
                f"\n[RUN] {case['id']} | Trial {trial}",
                flush=True,
            )

            try:
                result = run_case(case, trial)

            except Exception as exc:
                result = {
                    "case_id": case["id"],
                    "category": case["category"],
                    "trial": trial,
                    "passed": False,
                    "error": repr(exc),
                }

            results.append(result)

            # Save immediately after every completed trial
            save_progress()

            status = (
                "PASS" if result["passed"] else "FAIL"
            )

            print(
                f"[{status}] {case['id']}",
                flush=True,
            )

            print(
                f"[SAVED] {output_path}",
                flush=True,
            )

    print("\n========== EVALUATION ==========")
    print(f"Completed: {len(results)}")
    print(
        f"Passed: {sum(r['passed'] for r in results)}"
    )
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
