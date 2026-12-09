# Policy-Aware Customer Support

A LangGraph retail customer support agent with application-enforced authorization,
minimal order-data exposure, and human approval before cancellation or return writes.
The agent runs against the simulated retail environment from
[tau2-bench](https://github.com/sierra-research/tau2-bench).

The implementation combines an LLM for conversation and structured intent
classification with Python checks for order ownership, operation eligibility,
approval, and write-result verification.

## Features

- **Intent-aware access:** select order status, items, or shipping views from the
  customer's request; ask for clarification when intent classification fails or
  produces contradictory actions.
- **Authorization:** require successful identity lookup before private reads,
  check order ownership, and reject cross-account access.
- **Data minimization:** expose only the requested order fields to the model;
  keep complete order objects internal for validation.
- **Controlled writes:** expose cancellation and return proposal tools to the
  model. Actual write tools are called by application workflows after approval.
- **Human-in-the-loop:** pause with a LangGraph interrupt and require explicit
  boolean approval before executing a proposed operation.
- **Write verification:** revalidate current data before a write and re-read the
  order afterward; report uncertainty rather than automatically retrying an
  unconfirmed write.
- **Product availability:** calculate available variant counts in Python.
- **Model providers:** select OpenRouter, OpenAI, or Anthropic through environment
  settings, with configurable model IDs.
- **Evaluation:** offline regression tests, custom behavioral cases, and a
  bridge to the tau2 retail simulator.

## Architecture

```mermaid
flowchart TD
    Customer[Customer message] --> Agent[Conversation node: intent and LLM]
    Agent -->|Tool call| Tools[Tool node: guards and dispatch]
    Agent -->|Final response| Answer[Customer-facing answer]
    Tools -->|Authorized read result| Agent
    Tools -->|Validated cancellation proposal| CancelApproval[Cancellation approval]
    Tools -->|Validated return proposal| ReturnApproval[Return approval]
    CancelApproval -->|Approved| CancelWrite[Revalidate, cancel, verify]
    ReturnApproval -->|Approved| ReturnWrite[Revalidate, return, verify]
    CancelApproval -->|Declined| Agent
    ReturnApproval -->|Declined| Agent
    CancelWrite --> Agent
    ReturnWrite --> Agent
```

`graph.py` assembles dependencies and routes. Nodes manage conversation and tool
dispatch; workflows coordinate proposals, approval, and execution. Policy modules
validate eligibility without calling models or executing tools.

```text
src/customer_support/
├── agent/
│   ├── graph.py                  # Graph assembly and routing
│   ├── models.py                 # Provider selection and model configuration
│   ├── state.py                  # Conversation state and typed proposals
│   ├── prompts.py                # Application grounding rules
│   ├── tool_schemas.py           # Allowed tools and proposal schemas
│   ├── nodes/
│   │   ├── conversation.py       # Intent classification and LLM responses
│   │   └── tools.py              # Read guards, result filtering, dispatch
│   ├── workflows/
│   │   ├── cancellation.py       # Cancellation proposal, approval, execution
│   │   └── returns.py            # Return proposal, approval, execution
│   ├── authorization.py          # Order ownership checks
│   ├── cancellation_policy.py    # Cancellation eligibility
│   ├── return_policy.py          # Return eligibility
│   ├── tool_results.py           # Normalization and order-data projection
│   ├── product_view.py           # Product availability calculations
│   └── intent.py                 # Structured intent classification
└── integrations/
    ├── retail_tools.py           # Local tau2 retail environment adapter
    ├── tau2_tools.py             # External benchmark tool interrupts
    └── tau2_agent.py             # LangGraph-to-tau2 agent bridge
```

## Requirements

- Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Python **3.12** for the documented setup, matching `.python-version`.
- An OpenRouter, OpenAI, or Anthropic API key and a model supporting **tool calling and structured
  output** for interactive use. Unit tests use model doubles and need no API key.
- The bundled tau2-bench Git submodule, including its `data/` directory.

## Installation

The repository tracks tau2-bench as a **Git submodule** at
`external/tau2-bench`. Git records the upstream URL and exact commit, while uv
installs that checkout as an editable dependency. The submodule supplies both
Python tools and retail policy/database/task files.

Clone this repository and install its dependencies:

```bash
git clone --recurse-submodules https://github.com/eric20132/policy-aware-customer-support-agent.git
cd policy-aware-customer-support-agent
uv sync --locked
cp .env.example .env
```

If Python 3.12 is not installed, run `uv python install 3.12` before syncing.
If you already cloned without `--recurse-submodules`, initialize the dependency
before running `uv sync`:

```bash
git submodule update --init --recursive
```

The submodule is pinned to
[`c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4`](https://github.com/sierra-research/tau2-bench/commit/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4).
Its detached HEAD is expected. Use the recorded commit rather than switching to
upstream `main`. After pulling changes to this project, run
`git submodule update --init --recursive` again, followed by `uv sync --locked`.
A GitHub source ZIP does not include submodule contents; use Git for this setup.

Expected layout:

```text
policy-aware-customer-support-agent/
├── .gitmodules
├── .env.example
├── LICENSE
├── pyproject.toml
├── uv.lock
├── src/
└── external/
    └── tau2-bench/              # Separate repository, pinned by the parent
        ├── pyproject.toml
        ├── src/
        └── data/tau2/domains/retail/
            ├── db.json
            ├── policy.md
            ├── tasks.json
            └── split_tasks.json
```

**Run all commands below from the `policy-aware-customer-support-agent` root.** The
examples use a POSIX shell, such as macOS Terminal, Linux, or WSL. On PowerShell,
use `Copy-Item .env.example .env` instead of `cp`.

## Configuration

Edit `.env` with your own key and model IDs. Keep the placeholder values out of
actual model requests. Existing shell environment variables take precedence over
values loaded from `.env`.

| Variable | Purpose | Required for |
| --- | --- | --- |
| `LLM_PROVIDER` | `openrouter` (default), `openai`, or `anthropic` | Agent provider selection for CLI and both evaluations |
| `OPENROUTER_API_KEY` | Your OpenRouter credential | Agent when `LLM_PROVIDER=openrouter` |
| `OPENROUTER_MODEL` | OpenRouter model ID, in `<provider>/<model_id>` format | Optional; defaults to `nvidia/nemotron-3-ultra-550b-a55b:free` |
| `OPENAI_API_KEY` | Your OpenAI API credential | Agent when `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | OpenAI model ID | Optional; defaults to `gpt-4.1-mini` |
| `ANTHROPIC_API_KEY` | Your Anthropic API credential | Agent when `LLM_PROVIDER=anthropic` |
| `ANTHROPIC_MODEL` | Claude model ID | Optional; defaults to `claude-sonnet-4-5-20250929` |
| `TAU2_DATA_DIR` | Data root, default example `external/tau2-bench/data` | Retail data loading |
| `TAU2_USER_LLM` | Simulator model in LiteLLM format | tau2 evaluation only |
| `TAU2_EVAL_LLM` | Judge model in LiteLLM format | tau2 evaluation only |

For example, to call OpenAI directly, set these values in `.env`:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=replace_with_your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini
```

To call Anthropic's Claude API directly:

```dotenv
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=replace_with_your_anthropic_api_key
ANTHROPIC_MODEL=claude-sonnet-4-5-20250929
```

Only the selected agent provider's key is required. Model IDs can be changed to
other models supporting tool calling. Intent classification uses structured
output through function calling across all three providers. Existing `.env`
files without `LLM_PROVIDER` continue to use OpenRouter. Blank model settings use
the corresponding default. Missing or blank API keys produce a configuration
error naming the required variable.

The native integrations use LangChain's [ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)
and [ChatAnthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic).
Claude support here means the Anthropic model API.

`TAU2_USER_LLM` and `TAU2_EVAL_LLM` configure the simulator and judge independently
of `LLM_PROVIDER`; they use LiteLLM model IDs and need their own provider credentials.
For OpenRouter-backed tau2 evaluation, set both `TAU2_USER_LLM` and
`TAU2_EVAL_LLM` to `openrouter/<provider>/<model_id>` using real supported IDs.
The agent's `OPENROUTER_MODEL` uses the ID **without** that additional
`openrouter/` prefix. See the [LiteLLM OpenRouter documentation](https://docs.litellm.ai/docs/providers/openrouter).

The data path must point to the directory **containing `tau2/`**, rather than
directly to `domains/retail/`. Restart the process after changing it because tau2
resolves its data paths during import.

Only `.env.example` belongs in version control. `.env` and other local variants
are ignored. Live conversations and evaluations make model API requests and may
incur provider charges.

## Run the interactive agent

```bash
uv run --locked python -m scripts.run_agent
```

Try a public product or policy question first:

```text
What are the valid reasons for cancelling an order?
What product types are available?
```

For a cancellation demo using the pinned benchmark's fixture data:

```text
I want to cancel order #W8665881 because I no longer need it.
My name is Fatima Johnson, ZIP code 78712.
```

These messages are inputs, not a guaranteed transcript: model wording and tool
choices vary. When `[Approval Required]` appears, inspect the proposal and enter
`yes` or `no` at `Confirm? (yes/no):`. Type `exit` to finish.

The CLI currently prints diagnostic state and tool information along with the
conversation. Operations use the in-memory benchmark environment, not a live
retail service. A fresh process loads a new environment from the fixture data.

To inspect the adapter and perform a fixture order lookup without model calls:

```bash
uv run --locked python -m scripts.check_retail_tools
```

To find pending orders in the local benchmark fixtures:

```bash
uv run --locked python -m scripts.find_pending_orders
```

This helper reads the same configured data root as the retail environment and
prints a small sample of pending orders. It does not call a model.

## Tests

```bash
uv run --locked python -m pytest -q
```

The local suite passed **96 tests** on December 8, 2026. Tests cover authorization,
intent selection, order projection, policy validation, approval and rejection,
cancellation and return execution, product counts, external tool interrupts,
provider configuration, and native OpenAI/Anthropic request and response handling.
They do not make model API calls, although the tau2 dependency must be installed.

## Model-based evaluations

For a development case study covering incomplete multi-intent requests,
simulator termination, provider routing, and the recorded Task 2 comparison,
see [Failure analysis and evaluation-driven improvements](docs/failure-analysis.md).
The report distinguishes historical observations from current regression checks
and explains the limits of the six-trial comparison.

### Custom behavioral cases

```bash
uv run --locked python -m evals.run_eval --trials 1
```

This runs the five cases in `evals/cases.json`, including policy inquiry,
ineligible cancellation reasons, approval, rejection, and unauthorized orders.
Assertions check tool usage, HITL behavior, and selected response patterns; they
are targeted behavioral checks, not a complete assessment of answer quality.
Approval decisions come from each case definition, so the run is non-interactive.
Only the agent model settings are required.

### tau2 retail benchmark

Set `TAU2_USER_LLM` and `TAU2_EVAL_LLM` first, then run:

```bash
uv run --locked python -m scripts.run_tau2_eval --task-id 2 --trials 3
```

Each trial creates a fresh environment and uses a simulated customer. The runner
saves a conversation JSON per successful simulation and updates an aggregate
summary after every trial. Inspect `passed_trials`, `error_trials`, and individual
results; completion of the command alone does not establish benchmark success.

Both evaluation runners write to `evals/results/`, which is ignored by Git. Raw
logs are also ignored. Review and redact any output before sharing it separately.

## Scope and limitations

- This is a retail benchmark prototype with order/product reads, cancellation,
  and returns. Other official retail write operations are not exposed.
- Identity lookup follows the benchmark's name-and-ZIP workflow; it is not
  production identity verification.
- Checkpoints are in memory and conversation state does not survive a restart.
- Pre-write checks and post-write verification do not provide durable
  exactly-once execution or transactional guarantees across process failures.
- LLM intent and response quality depend on the selected model. Unit test
  success does not imply success across all tau2 tasks.
- Credentials are configured locally; the project has no hosted application or
  production account-management layer.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `external/tau2-bench` is missing or empty | Run `git submodule update --init --recursive` from the project root, then `uv sync --locked`. |
| Retail database or policy file cannot be found | Check `TAU2_DATA_DIR`, the working directory, and that the initialized submodule includes `data/`. |
| `ModuleNotFoundError` | Run `uv sync --locked`, then use the `uv run --locked python -m ...` commands from the project root. |
| Model authentication or routing error | Replace placeholders, check the API key, and use the correct model ID format for each client. |
| Structured intent classification fails | Check that the agent model supports the requested structured output as well as tool calling. |
| `TAU2_USER_LLM` or `TAU2_EVAL_LLM` is not configured | Populate both optional variables before running the tau2 evaluation command. |
| Lockfile is reported as outdated | Check the tau2 revision and dependency files before intentionally regenerating the lockfile. |

## License

This project's original code is licensed under the [MIT License](LICENSE).

## Attribution

This project implements the LangGraph agent, application authorization and
data-projection layer, approval workflows, and evaluation bridge. tau2-bench
provides the retail environment, tools, policy, fixture data, and benchmark
infrastructure. See its [MIT license](https://github.com/sierra-research/tau2-bench/blob/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4/LICENSE)
for upstream terms. The submodule retains its own copyright and license notices.
