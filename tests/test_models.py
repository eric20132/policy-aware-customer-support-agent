"""Provider configuration and native API compatibility, without live requests."""

import json
from functools import partial
from unittest.mock import MagicMock

import httpx
import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from customer_support.agent import models
from customer_support.agent.graph import create_agent
from customer_support.agent.tool_schemas import READ_TOOLS
from evals.run_eval import get_final_answer


@pytest.fixture(autouse=True)
def clean_provider_environment(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    for provider in ("OPENAI", "ANTHROPIC", "OPENROUTER"):
        for suffix in ("API_KEY", "MODEL"):
            monkeypatch.delenv(f"{provider}_{suffix}", raising=False)


@pytest.mark.parametrize("provider,model_class,default", [
    ("openrouter", models.ChatOpenRouter, "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("openai", models.ChatOpenAI, "gpt-4.1-mini"),
    ("anthropic", models.ChatAnthropic, "claude-sonnet-4-5-20250929"),
])
def test_provider_defaults_and_overrides(monkeypatch, provider, model_class, default):
    # OpenRouter must also work when LLM_PROVIDER is absent (legacy .env files).
    if provider != "openrouter":
        monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "test-key")
    model = models.create_chat_model()
    assert isinstance(model, model_class)
    assert getattr(model, "model_name", getattr(model, "model", None)) == default
    monkeypatch.setenv(f"{provider.upper()}_MODEL", "custom-model")
    model = models.create_chat_model()
    assert getattr(model, "model_name", getattr(model, "model", None)) == "custom-model"
    monkeypatch.setenv(f"{provider.upper()}_MODEL", "  ")
    model = models.create_chat_model()
    assert getattr(model, "model_name", getattr(model, "model", None)) == default


@pytest.mark.parametrize("provider", ["openrouter", "openai", "anthropic"])
@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_selected_key_is_actionable(monkeypatch, provider, key):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    # A different provider's key must not silently switch the service.
    monkeypatch.setenv("OPENAI_API_KEY", "other-key")
    key_variable = f"{provider.upper()}_API_KEY"
    monkeypatch.delenv(key_variable, raising=False)
    if key is not None:
        monkeypatch.setenv(key_variable, key)
    with pytest.raises(ValueError, match=key_variable):
        models.create_chat_model()


def test_invalid_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unsupported")
    with pytest.raises(ValueError, match="LLM_PROVIDER must be one of"):
        models.create_chat_model()


@pytest.mark.parametrize("provider,class_name", [
    ("openai", "ChatOpenAI"), ("anthropic", "ChatAnthropic"),
])
def test_native_graph_classification_tool_call_and_text(monkeypatch, provider, class_name):
    """Exercise real LangChain serializers/parsers with simulated HTTP responses."""
    requests = []
    # Anthropic SDK 2.x uses httpx2; OpenAI uses httpx.
    http = httpx2 if provider == "anthropic" else httpx

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        turn = len(requests)
        name = "IntentAnalysis" if turn == 1 else "list_all_product_types"
        args = {"intents": ["product_availability"]} if turn == 1 else {}
        if provider == "anthropic":
            content = ([{"type": "tool_use", "id": f"toolu_{turn}",
                         "name": name, "input": args}] if turn < 3 else
                       [{"type": "text", "text": "We sell headphones."}])
            body = {"id": f"msg_{turn}", "type": "message", "role": "assistant",
                    "model": payload["model"], "content": content,
                    "stop_reason": "tool_use" if turn < 3 else "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 10}}
        else:
            message = {"role": "assistant", "content": "We sell headphones."}
            if turn < 3:
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"call_{turn}", "type": "function", "function": {
                        "name": name, "arguments": json.dumps(args)}}]}
            body = {"id": f"chatcmpl_{turn}", "object": "chat.completion",
                    "created": 0, "model": payload["model"], "choices": [{
                        "index": 0, "message": message,
                        "finish_reason": "tool_calls" if turn < 3 else "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}
        return http.Response(200, json=body)

    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "test-key")
    model_class = getattr(models, class_name)
    adapter = MagicMock()
    adapter.get_policy.return_value = "Follow retail policy."
    adapter.get_tool_schemas.return_value = [{
        "type": "function", "function": {
            "name": name, "description": name,
            "parameters": {"type": "object", "properties": {}}}
    } for name in sorted(READ_TOOLS | {"cancel_pending_order"})]
    adapter.execute.return_value = ["headphones"]
    with http.Client(transport=http.MockTransport(respond)) as client:
        monkeypatch.setattr(models, class_name, partial(model_class, http_client=client))
        graph = create_agent(adapter=adapter)
        result = graph.invoke(
            {"messages": [HumanMessage(content="What product types are available?")]},
            config={"configurable": {"thread_id": f"test-{provider}"}},
        )
    assert len(requests) == 3
    adapter.execute.assert_called_once_with("list_all_product_types")
    assert get_final_answer(result["messages"]) == "We sell headphones."
    if provider == "anthropic":
        assert requests[1]["tool_choice"]["disable_parallel_tool_use"] is True
    else:
        assert requests[1]["parallel_tool_calls"] is False


def test_anthropic_blocks_preserved_in_conversation_context(fake_intent):
    from customer_support.agent.nodes.conversation import make_agent_node

    classifier = fake_intent()
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="Please continue.")
    node = make_agent_node(llm=llm, intent_classifier=classifier, system_prompt="Policy")
    node({"messages": [
        AIMessage(content=[{"type": "text", "text": "Which order?"},
                           {"type": "thinking", "thinking": "private reasoning"}]),
        HumanMessage(content="My latest order."),
    ]})
    assert classifier.classify.call_args.kwargs["recent_conversation"] == "Agent: Which order?"
