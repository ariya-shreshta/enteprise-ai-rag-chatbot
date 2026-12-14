import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai import APIConnectionError

from app.exceptions import LLMServiceError
from app.llm_provider import LLMProvider


def stream_chunk(content=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


async def chunks(*items):
    for item in items:
        yield item


class LLMProviderTests(unittest.TestCase):
    def test_wraps_api_connection_error_as_llm_service_error(self):
        provider = object.__new__(LLMProvider)
        provider.model = "test-model"
        provider.client = MagicMock()
        provider.client.chat.completions.create = AsyncMock(
            side_effect=APIConnectionError(request=MagicMock())
        )

        async def collect_response():
            return [
                token
                async for token in provider.stream_chat(
                    system_message="system",
                    user_message="question",
                    user_id="emp-001",
                )
            ]

        with self.assertRaises(LLMServiceError):
            asyncio.run(collect_response())

    def test_tool_call_is_followed_by_final_answer_for_mixed_question(self):
        provider = object.__new__(LLMProvider)
        provider.model = "test-model"
        provider.client = MagicMock()
        tool_call = SimpleNamespace(
            index=0,
            id="call_employee_context",
            function=SimpleNamespace(name="get_employee_context"),
        )
        provider.client.chat.completions.create = AsyncMock(side_effect=[
            chunks(stream_chunk(tool_calls=[tool_call])),
            chunks(stream_chunk(
                "Priority 4 focuses on an AI-first operating model. "
                "Your grade is Senior and your manager is John Smith."
            )),
        ])
        employee_context = {
            "profile": {"name": "Jane Doe", "grade": "Senior"},
            "manager": {"manager": "John Smith"},
            "team": {"team_name": "Platform", "team_size": 8},
        }

        async def collect_response():
            return [
                token
                async for token in provider.stream_chat(
                    system_message="Policy context includes Priority 4.",
                    user_message="Summarize Priority 4 and tell me my grade and manager.",
                    user_id="exec-003",
                )
            ]

        with patch(
            "app.llm_provider.get_employee_context",
            new=AsyncMock(return_value=employee_context),
        ) as get_context:
            response = asyncio.run(collect_response())

        text = "".join(response)
        self.assertIn("Priority 4", text)
        self.assertIn("Senior", text)
        self.assertIn("John Smith", text)
        get_context.assert_awaited_once_with("exec-003")

        follow_up_messages = (
            provider.client.chat.completions.create.await_args_list[1].kwargs["messages"]
        )
        self.assertEqual(follow_up_messages[0]["role"], "system")
        self.assertEqual(follow_up_messages[2]["role"], "assistant")
        self.assertEqual(
            follow_up_messages[2]["tool_calls"][0]["id"],
            "call_employee_context",
        )
        self.assertEqual(follow_up_messages[3]["role"], "tool")
        self.assertEqual(
            json.loads(follow_up_messages[3]["content"])["manager"]["manager"],
            "John Smith",
        )


if __name__ == "__main__":
    unittest.main()
