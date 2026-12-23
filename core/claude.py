import json
from dataclasses import dataclass
from typing import Any

from anthropic import Anthropic
from anthropic.types import Message
from portkey_ai import Portkey


@dataclass
class TextBlock:
    type: str
    text: str


@dataclass
class ToolCallBlock:
    type: str
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ChatResponse:
    content: list[TextBlock | ToolCallBlock]
    stop_reason: str


class Claude:
    def __init__(
        self,
        model: str,
        portkey_api_key: str | None = None,
        portkey_base_url: str | None = None,
    ):
        self.model = model
        self.portkey_client = None

        if portkey_api_key:
            if not portkey_base_url:
                raise ValueError(
                    "PORTKEY_BASE_URL is required when using Portkey."
                )
            self.portkey_client = Portkey(
                base_url=portkey_base_url,
                api_key=portkey_api_key,
            )
            self.client = None
        else:
            self.client = Anthropic()

    def add_user_message(self, messages: list, message):
        user_message = {
            "role": "user",
            "content": message.content
            if isinstance(message, Message)
            else message,
        }

        if self.portkey_client and isinstance(user_message["content"], list):
            blocks = user_message["content"]
            tool_results = [
                block for block in blocks
                if isinstance(block, dict) and block.get("type") == "tool_result"
            ]
            if tool_results:
                for block in tool_results:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": block["content"],
                        }
                    )
                return

        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        if isinstance(message, ChatResponse):
            text = self.text_from_message(message)
            tool_calls = [
                block for block in message.content if block.type == "tool_use"
            ]
            assistant_message = {
                "role": "assistant",
                "content": text or None,
            }
            if tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input),
                        },
                    }
                    for block in tool_calls
                ]
            messages.append(assistant_message)
            return

        messages.append(
            {
                "role": "assistant",
                "content": message.content
                if isinstance(message, Message)
                else message,
            }
        )

    def text_from_message(self, message: Message | ChatResponse) -> str:
        return "\n".join(
            [block.text for block in message.content if block.type == "text"]
        )

    @staticmethod
    def _to_portkey_messages(messages: list[dict]) -> list[dict]:
        converted = []
        for message in messages:
            role = message["role"]
            content = message.get("content")

            if role == "user" and isinstance(content, list):
                tool_results = [
                    block for block in content
                    if isinstance(block, dict) and block.get("type") == "tool_result"
                ]
                if tool_results:
                    for block in tool_results:
                        converted.append(
                            {
                                "role": "tool",
                                "tool_call_id": block["tool_use_id"],
                                "content": block["content"],
                            }
                        )
                    continue
                content = "\n".join(
                    block["text"]
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )

            if role == "assistant" and isinstance(content, list):
                text_parts = []
                tool_calls = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": block["id"],
                                "type": "function",
                                "function": {
                                    "name": block["name"],
                                    "arguments": json.dumps(block["input"]),
                                },
                            }
                        )
                converted_message = {
                    "role": "assistant",
                    "content": "\n".join(text_parts) or None,
                }
                if tool_calls:
                    converted_message["tool_calls"] = tool_calls
                converted.append(converted_message)
                continue

            converted_message = {"role": role}
            if "content" in message:
                converted_message["content"] = content
            if "tool_call_id" in message:
                converted_message["tool_call_id"] = message["tool_call_id"]
            if "tool_calls" in message:
                converted_message["tool_calls"] = message["tool_calls"]
            converted.append(converted_message)

        return converted

    @staticmethod
    def _to_portkey_tools(tools: list[dict]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description") or "",
                    "parameters": tool["input_schema"],
                },
            }
            for tool in tools
        ]

    def _portkey_chat(
        self,
        messages: list[dict],
        system: str | None,
        temperature: float,
        stop_sequences: list[str],
        tools: list[dict] | None,
        thinking: bool,
    ) -> ChatResponse:
        if thinking:
            raise ValueError("Thinking mode is not supported by the Portkey chat API.")

        request_messages = self._to_portkey_messages(messages)
        if system:
            request_messages.insert(0, {"role": "system", "content": system})

        params = {
            "model": self.model,
            "max_tokens": 8000,
            "messages": request_messages,
            "temperature": temperature,
        }
        if stop_sequences:
            params["stop"] = stop_sequences
        if tools:
            params["tools"] = self._to_portkey_tools(tools)

        response = self.portkey_client.chat.completions.create(**params)
        if not response.choices:
            raise RuntimeError("Portkey returned no completion choices.")

        choice = response.choices[0]
        content = []
        text = choice.message.content
        if text:
            content.append(TextBlock(type="text", text=text))

        for tool_call in choice.message.tool_calls or []:
            arguments = tool_call.function.arguments
            tool_input = (
                json.loads(arguments) if isinstance(arguments, str) else arguments
            )
            if not isinstance(tool_input, dict):
                raise ValueError(
                    f"Tool arguments for '{tool_call.function.name}' must be a JSON object."
                )
            content.append(
                ToolCallBlock(
                    type="tool_use",
                    id=tool_call.id,
                    name=tool_call.function.name,
                    input=tool_input,
                )
            )

        return ChatResponse(
            content=content,
            stop_reason="tool_use" if choice.message.tool_calls else "end_turn",
        )

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> Message | ChatResponse:
        stop_sequences = stop_sequences or []

        if self.portkey_client:
            return self._portkey_chat(
                messages=messages,
                system=system,
                temperature=temperature,
                stop_sequences=stop_sequences,
                tools=tools,
                thinking=thinking,
            )

        params = {
            "model": self.model,
            "max_tokens": 8000,
            "messages": messages,
            "temperature": temperature,
            "stop_sequences": stop_sequences,
        }

        if thinking:
            params["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget,
            }

        if tools:
            params["tools"] = tools

        if system:
            params["system"] = system

        return self.client.messages.create(**params)
