"""
LLM provider wrapper for OpenAI-compatible chat completion APIs.

Configured with LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL.
"""

import json
import logging
import os
import time
import uuid
from typing import AsyncGenerator

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAIError

from app.exceptions import LLMServiceError
from app.tools import EMPLOYEE_CONTEXT_TOOL, get_employee_context

load_dotenv()

logger = logging.getLogger(__name__)


class LLMProvider:
    """Streams chat completions and handles the employee-context tool."""

    def __init__(self):
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        self.model = os.getenv("LLM_MODEL", "openrouter/free")

        if not self.api_key:
            logger.error("LLM_API_KEY is not set in .env")
            raise LLMServiceError("LLM_API_KEY is not set in .env.")

        try:
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        except Exception as exc:
            logger.exception("Failed to initialize the LLM provider")
            raise LLMServiceError("Could not initialize the LLM provider.") from exc

    async def stream_chat(
        self,
        system_message: str,
        user_message: str,
        user_id: str,
        request_id: str = "",
    ) -> AsyncGenerator[str, None]:
        """Stream a response, running employee-context tool calls server-side."""
        request_id = request_id or uuid.uuid4().hex[:8]
        tool_call_names: dict[int, str] = {}
        tool_call_ids: dict[int, str] = {}
        initial_content = []
        initial_stream_started = time.perf_counter()
        initial_chunks = 0
        initial_chars = 0
        logger.info(
            "LLM request=%s initial stream starting model=%s user_message_chars=%d",
            request_id,
            self.model,
            len(user_message),
        )
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
                tools=[EMPLOYEE_CONTEXT_TOOL],
                tool_choice="auto",
                stream=True,
            )

            async for chunk in response:
                initial_chunks += 1
                for choice in chunk.choices:
                    delta = choice.delta
                    if delta.content:
                        initial_content.append(delta.content)
                        initial_chars += len(delta.content)
                        yield delta.content

                    for tool_call in delta.tool_calls or []:
                        index = tool_call.index
                        if tool_call.id:
                            tool_call_ids[index] = tool_call.id
                        if tool_call.function and tool_call.function.name:
                            tool_call_names[index] = (
                                tool_call_names.get(index, "")
                                + tool_call.function.name
                            )
        except OpenAIError as exc:
            logger.exception("LLM request=%s initial provider stream failed", request_id)
            raise LLMServiceError("The LLM provider request failed.") from exc
        except Exception as exc:
            logger.exception(
                "LLM request=%s unexpected error during initial stream",
                request_id,
            )
            raise LLMServiceError("Unexpected error while contacting the LLM provider.") from exc

        logger.info(
            "LLM request=%s initial stream complete events=%d text_chars=%d "
            "tool_calls=%d elapsed_ms=%.1f",
            request_id,
            initial_chunks,
            initial_chars,
            len(tool_call_names),
            (time.perf_counter() - initial_stream_started) * 1000,
        )

        if not tool_call_names:
            logger.info("LLM request=%s completed without tool calls", request_id)
            return

        if not user_id:
            logger.error(
                "LLM request=%s authenticated user ID is required for employee context",
                request_id,
            )
            raise LLMServiceError(
                "Authenticated user ID is required for employee context"
            )

        for function_name in tool_call_names.values():
            if function_name != "get_employee_context":
                logger.error(
                    "LLM request=%s unsupported tool requested: %s",
                    request_id,
                    function_name,
                )
                raise LLMServiceError(
                    f"Unsupported tool requested by the model: {function_name}"
                )

        tool_started = time.perf_counter()
        logger.info(
            "LLM request=%s executing tool=get_employee_context calls=%d",
            request_id,
            len(tool_call_names),
        )
        try:
            result = await get_employee_context(user_id)
        except Exception as exc:
            logger.exception("LLM request=%s employee context tool failed", request_id)
            raise LLMServiceError("Could not retrieve employee context.") from exc
        logger.info(
            "LLM request=%s tool=get_employee_context completed result_sections=%s "
            "elapsed_ms=%.1f",
            request_id,
            ",".join(result.keys()),
            (time.perf_counter() - tool_started) * 1000,
        )

        assistant_tool_calls = []
        tool_messages = []
        for index, function_name in tool_call_names.items():
            tool_call_id = tool_call_ids.get(index, f"employee_context_{index}")
            assistant_tool_calls.append({
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": function_name,
                    "arguments": json.dumps({"user_id": user_id}),
                },
            })
            tool_messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps(result),
            })

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
            {
                "role": "assistant",
                "content": "".join(initial_content) or None,
                "tool_calls": assistant_tool_calls,
            },
            *tool_messages,
        ]

        followup_started = time.perf_counter()
        followup_chunks = 0
        followup_chars = 0
        logger.info("LLM request=%s final stream starting after tool call", request_id)
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
            )

            async for chunk in response:
                followup_chunks += 1
                for choice in chunk.choices:
                    if choice.delta.content:
                        followup_chars += len(choice.delta.content)
                        yield choice.delta.content
        except OpenAIError as exc:
            logger.exception("LLM request=%s final provider stream failed", request_id)
            raise LLMServiceError("The LLM provider request failed.") from exc
        except Exception as exc:
            logger.exception(
                "LLM request=%s unexpected error during final stream",
                request_id,
            )
            raise LLMServiceError(
                "Unexpected error while generating the final response."
            ) from exc
        logger.info(
            "LLM request=%s final stream complete events=%d text_chars=%d elapsed_ms=%.1f",
            request_id,
            followup_chunks,
            followup_chars,
            (time.perf_counter() - followup_started) * 1000,
        )
