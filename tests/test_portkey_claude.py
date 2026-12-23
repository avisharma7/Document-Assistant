import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from core.claude import ChatResponse, Claude, TextBlock, ToolCallBlock


class PortkeyClaudeTests(unittest.TestCase):
    def setUp(self):
        self.claude = Claude(
            model="@test/model",
            portkey_api_key="test-key",
            portkey_base_url="https://gateway.example/v1",
        )
        self.create = Mock()
        self.claude.portkey_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )
        )

    def test_sends_openai_tool_schema_and_parses_tool_call(self):
        self.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call-1",
                                function=SimpleNamespace(
                                    name="lookup",
                                    arguments='{"query":"status"}',
                                ),
                            )
                        ],
                    )
                )
            ]
        )

        response = self.claude.chat(
            messages=[{"role": "user", "content": "Check status"}],
            tools=[
                {
                    "name": "lookup",
                    "description": "Look up a status",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                }
            ],
        )

        self.assertIsInstance(response, ChatResponse)
        self.assertEqual(response.stop_reason, "tool_use")
        self.assertEqual(
            response.content,
            [
                ToolCallBlock(
                    type="tool_use",
                    id="call-1",
                    name="lookup",
                    input={"query": "status"},
                )
            ],
        )
        sent_tools = self.create.call_args.kwargs["tools"]
        self.assertEqual(sent_tools[0]["function"]["name"], "lookup")
        self.assertEqual(
            sent_tools[0]["function"]["parameters"]["type"], "object"
        )

    def test_tool_call_and_result_are_kept_in_follow_up_history(self):
        response = ChatResponse(
            content=[
                TextBlock(type="text", text=""),
                ToolCallBlock(
                    type="tool_use",
                    id="call-2",
                    name="lookup",
                    input={"query": "status"},
                ),
            ],
            stop_reason="tool_use",
        )
        messages = [{"role": "user", "content": "Check status"}]

        self.claude.add_assistant_message(messages, response)
        self.claude.add_user_message(
            messages,
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "call-2",
                    "content": json.dumps(["healthy"]),
                    "is_error": False,
                }
            ],
        )

        self.assertEqual(messages[1]["tool_calls"][0]["id"], "call-2")
        self.assertEqual(
            messages[2],
            {
                "role": "tool",
                "tool_call_id": "call-2",
                "content": '["healthy"]',
            },
        )

        self.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Status is healthy", tool_calls=None
                    )
                )
            ]
        )
        self.claude.chat(messages=messages)
        sent_messages = self.create.call_args.kwargs["messages"]
        self.assertEqual(sent_messages[1]["tool_calls"][0]["id"], "call-2")
        self.assertEqual(sent_messages[2]["tool_call_id"], "call-2")


if __name__ == "__main__":
    unittest.main()
