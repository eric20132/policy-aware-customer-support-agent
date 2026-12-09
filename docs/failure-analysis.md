# Failure Analysis and Evaluation-Driven Improvements

This case study documents reliability issues encountered while developing the
LangGraph customer support agent against the tau2-bench retail environment. The
main improvement was completing both parts of a customer request: answering a
product availability question and arranging a return with explicit approval.

The recorded success rate for Retail Task 2 increased from **1/3 to 3/3 trials**
after adding product discovery and deterministic availability counts. These are
observations from one task, not a benchmark-wide reliability claim.

## Evidence and scope

The historical results and timings below come from development notes. Raw
trajectories, exact model IDs for all evaluation roles, and an executable baseline
snapshot are not bundled with this report. The figures therefore describe the
recorded experiments; the current checkout alone cannot reproduce the full
before-and-after comparison.

The current implementation and tests are linked below so readers can inspect the
changes. Product counts in this report also match the pinned retail fixtures.

| Failure | Diagnosis | Response |
| --- | --- | --- |
| Return completed, product question left unanswered | Missing product discovery tool and incomplete execution of a multi-intent request | Expose catalog lookup, guide product discovery, and calculate counts in Python |
| Simulator stopped after approving a return | Conversation terminated before the write could execute | Preserve approval requirements and evaluate another simulator |
| Evaluation failed before task execution | Incorrect LiteLLM model-routing prefix | Correct configuration and distinguish execution errors from task failures |

## 1. Incomplete execution of a multi-intent request

### Observation

In Retail Task 2, the customer asks for the number of available T-shirt variants
and requests a return for three previously purchased items.

In the three baseline trials, the return reached the expected database state
every time, but the product availability assertion passed only once. The other
two trials received a database reward of `1.0` and a natural-language assertion
reward of `0.0`, producing an overall reward of `0.0`.

### Diagnosis

The recorded trajectories suggested two related problems:

- **Missing discovery capability:** the model could call `get_product_details`,
  but `list_all_product_types` was not exposed to let it discover product IDs
  from product names.
- **Incomplete request coverage:** even when the T-shirt product ID appeared in
  order history, the agent could continue the return workflow without fetching
  product details and answering the availability question.

The evidence pointed to product discovery and request coverage as useful places
to intervene. Successful return state checks did not establish that the entire
customer request had been completed.

### Changes

The catalog lookup became a model-visible read-only tool, and the grounding
instructions were updated to guide product discovery instead of asking customers
for internal identifiers. Availability counts were moved to Python, which
validates the variants dictionary and requires Boolean availability values.

```text
Product name
  -> list_all_product_types
  -> get_product_details
  -> Validate variant records and availability fields
  -> Calculate counts in Python
  -> Include counts in the tool result
  -> Generate a grounded response
```

This gives the model calculated counts to report while leaving language
understanding and tool selection to the model. It does not guarantee that the
model will always select the right tool or report the counts correctly.

Implementation:

- [Model-visible tool schemas](../src/customer_support/agent/tool_schemas.py)
- [Product discovery instructions](../src/customer_support/agent/prompts.py)
- [Availability calculation](../src/customer_support/agent/product_view.py)
- [Enriched tool results](../src/customer_support/agent/nodes/tools.py)

### Validation

[Unit tests](../tests/test_product_view.py) cover mixed availability, no available
variants, empty variants, and missing availability fields. Development notes also
record local checks of enriched results and follow-up conversation context.

The two fixture products used in those checks have these counts:

| Product | Available variants | Unavailable variants | Total variants |
| --- | ---: | ---: | ---: |
| T-Shirt | 10 | 2 | 12 |
| Headphones | 5 | 8 | 13 |

These are counts of fixture variants marked available, not physical stock units
or live inventory measurements.

## 2. Simulator termination after approval

### Observation

In an earlier experiment, the agent resolved the product inquiry and identified
eligible return items. After it requested final approval, the simulated customer
responded with `yes` followed by `###STOP###`. The benchmark ended before the
return tool executed.

The recorded trajectory had `termination_reason: user_stop`, a database reward of
`0.0`, and no return write call. Two simulator response intervals accounted for
approximately **352 seconds of a 433-second trial**.

### Diagnosis and response

The trace indicated premature simulator termination rather than a demonstrated
network failure or an incorrect return mutation. Simulator response time also
accounted for much of this trial's duration; it should not all be attributed to
the support agent.

The explicit approval requirement was retained, and an alternative simulator
model was evaluated. Subsequent recorded runs completed approval and return
execution. This earlier experiment used a different simulator and is excluded
from the comparison in Section 4.

Approval and execution are separate events. A customer saying yes does not prove
that a write occurred. The current [return workflow](../src/customer_support/agent/workflows/returns.py)
revalidates state before writing and checks the result afterward;
[return workflow tests](../tests/test_return_workflow.py) cover approval,
rejection, and execution paths.

## 3. Provider routing and evaluation visibility

### Configuration failure

A LiteLLM provider-routing error occurred because a model ID lacked the
`openrouter/` prefix required by that integration path. The affected runs failed
before meaningful task execution, so they were classified as infrastructure
errors rather than behavioral task failures.

Correcting the identifier allowed evaluation to resume. The two integration
paths use different formats:

| Integration | Model ID format |
| --- | --- |
| Agent using `ChatOpenRouter` | `<provider>/<model_id>` |
| tau2 simulator or judge using LiteLLM and OpenRouter | `openrouter/<provider>/<model_id>` |

The [configuration guide](../README.md#configuration) documents this distinction.
The [benchmark runner](../scripts/run_tau2_eval.py) records execution errors
separately from completed trials and their rewards.

### Trace discrepancies and limits

Development notes record additional observations that require care when
interpreting results:

- A reference-action product ID was absent from the returned catalog. This was
  recorded as a discrepancy, not established as a benchmark defect.
- Some action checks failed despite apparently matching the intended return
  items and database state. Item ordering was a suspected cause, not a confirmed
  root cause.
- Environment-level traces did not expose the agent's enriched tool messages,
  and agent token usage was unavailable. Local logs helped inspect counts, but
  fuller internal tracing is needed to measure model inputs, token usage, and
  latency by component.

The benchmark reference actions and reward criteria were left unchanged. A
successful database outcome, an expected action sequence, and a correct customer
answer are separate observations and should be reported separately.

## 4. Recorded before-and-after results

Retail Task 2 was evaluated three times before the product discovery changes on
**December 7, 2026**, and three times afterward on **December 8, 2026**. Both
batches used the user simulator described in the development notes as Nemotron
Ultra. The exact simulator ID, agent and judge configurations, and random seeds
are not recorded in this report.

| Metric | Baseline | After improvements |
| --- | ---: | ---: |
| Overall task success | 1/3 (33.3%) | 3/3 (100%) |
| Product availability assertion passed | 1/3 | 3/3 |
| Expected database state reached | 3/3 | 3/3 |
| Sum of task rewards | 1.0/3.0 | 3.0/3.0 |
| Trial execution errors | 0/3 | 0/3 |

The observed success rate increased by **66.7 percentage points**. The unchanged
database result and improved availability assertion are consistent with improved
completion of the product inquiry.

The notes report that all three post-change trajectories used catalog discovery,
reported the correct availability count, obtained explicit approval, executed one
return write, and verified the resulting order status. One write per recorded
trajectory does not establish exactly-once execution across process failures.

Only six trials of one task were compared. The changes were evaluated together,
without an ablation study, so these results do not isolate each change's effect
or establish statistical reliability.

## 5. Running current checks

From the project root, after following the [installation guide](../README.md#installation),
run the availability regression tests without making model API calls:

```bash
uv run --locked python -m pytest tests/test_product_view.py -q
```

To evaluate the current agent on Retail Task 2, configure the agent provider and
both `TAU2_USER_LLM` and `TAU2_EVAL_LLM` in `.env`, then run:

```bash
uv run --locked python -m scripts.run_tau2_eval --task-id 2 --trials 3
```

The benchmark command makes model API requests and may incur provider charges.
It evaluates the current implementation; it does not recreate the historical
baseline. Results are written to the Git-ignored `evals/results/` directory.

For a future reproducible comparison, retain the agent and benchmark commit IDs,
all model IDs, non-secret generation settings, seeds where supported, reward
summaries, and redacted trajectories for each batch. Never include API keys.

## 6. Remaining work

- Broaden evaluation to other tasks, multi-intent combinations, and negative
  policy cases.
- Add integration coverage for the enriched product tool message received by
  the model, beyond the existing count calculation tests.
- Trace model calls, policy decisions, token usage, and latency by component.
- Define freshness controls for inventory and order status.
- Improve approval wording and offer refund options grounded in verified account
  data. The backend already validates refund destinations; customer-facing
  option presentation remains a separate concern.

The approach is to diagnose failures from execution evidence, enforce policy and
validation in code, and distinguish task outcomes from simulator and
infrastructure failures.
