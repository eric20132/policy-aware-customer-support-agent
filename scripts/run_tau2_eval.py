
import argparse
import os
import json

from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

from tau2.runner import (
    build_environment,
    build_user,
    get_tasks,
    run_simulation,
)

from tau2.orchestrator.orchestrator import Orchestrator
from tau2.evaluator.evaluator import EvaluationType

from customer_support.integrations.tau2_agent import (
    Tau2LangGraphAgent,
)

import tau2.evaluator.evaluator_nl_assertions as nl_judge


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task-id",
        type=str,
        default="2",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be >= 1")

    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    eval_llm = os.getenv("TAU2_EVAL_LLM")

    if not eval_llm:
        raise ValueError(
            "TAU2_EVAL_LLM is not configured."
        )

    nl_judge.DEFAULT_LLM_NL_ASSERTIONS = eval_llm
    nl_judge.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {}

    user_llm = os.getenv("TAU2_USER_LLM")

    if not user_llm:
        raise ValueError(
            "TAU2_USER_LLM is not configured."
        )

    domain = "retail"
    tasks = get_tasks(domain)

    task = next(
        (
            task for task in tasks
            if str(task.id) == args.task_id
        ),
        None,
    )

    if task is None:
        parser.error(f"Task {args.task_id} not found.")

    output_dir = project_root / "evals" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    results = []

    summary_path = output_dir / (
        f"tau2_task_{task.id}_{timestamp}_summary.json"
    )

    for trial in range(1, args.trials + 1):

        print(
            f"\n[RUN] Task {task.id} | "
            f"Trial {trial}/{args.trials}",
            flush=True,
        )

        try:
            # Fresh environment for every trial.
            environment = build_environment(domain)

            agent = Tau2LangGraphAgent(
                tools=environment.get_tools(),
                domain_policy=environment.get_policy(),
            )

            user = build_user(
                "user_simulator",
                environment,
                task,
                llm=user_llm,
            )

            orchestrator = Orchestrator(
                domain=domain,
                agent=agent,
                user=user,
                environment=environment,
                task=task,
                max_steps=60,
            )

            result = run_simulation(
                orchestrator,
                evaluation_type=EvaluationType.ALL,
            )

            reward = result.reward_info.reward

            output_path = output_dir / (
                f"tau2_task_{task.id}_"
                f"{timestamp}_trial_{trial}.json"
            )

            output_path.write_text(
                result.model_dump_json(indent=2),
                encoding="utf-8",
            )

            results.append({
                "trial": trial,
                "reward": reward,
                "passed": reward == 1.0,
                "result_file": output_path.name,
            })

            print(f"Reward: {reward}")
            print(f"Saved to: {output_path}")

        except Exception as exc:
            results.append({
                "trial": trial,
                "reward": None,
                "passed": False,
                "error": repr(exc),
            })

            print(f"[ERROR] Trial {trial}: {exc}")

        total = len(results)

        passed = sum(
            r["passed"] for r in results
        )

        errors = sum(
            "error" in r for r in results
        )

        summary = {
            "task_id": args.task_id,
            "requested_trials": args.trials,
            "completed_trials": total,
            "passed_trials": passed,
            "error_trials": errors,
            "success_rate": round(passed / total, 4),
            "results": results,
        }

        # Save progress after every trial.
        summary_path.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    print("\n========== BENCHMARK SUMMARY ==========")
    print(f"Task ID: {task.id}")
    print(f"Trials: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Errors: {errors}")
    print(f"Success Rate: {passed / len(results):.2%}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
