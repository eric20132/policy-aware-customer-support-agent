import pytest
from unittest.mock import MagicMock

from customer_support.agent.intent import IntentAnalysis


@pytest.fixture
def fake_intent():

    def factory(
        *intents,
        identity_only=False,
        needs_clarification=False,
    ):
        classifier = MagicMock()

        classifier.classify.return_value = IntentAnalysis(
            intents=list(intents),
            identity_only=identity_only,
            needs_clarification=needs_clarification,
        )

        return classifier

    return factory
