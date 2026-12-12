import os
import unittest
from unittest.mock import MagicMock, patch

import app


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.chat = {"source": "regular", "model": "ChatGPT", "message": "Hello"}

    def test_public_server_key_is_opt_in(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "private", "ALLOW_SERVER_KEYS": "0"}), patch("app.requests.post") as send:
            self.assertFalse(self.client.get("/key_status").json["ChatGPT"]["regular"])
            self.assertEqual(self.client.post("/chat", json=self.chat).status_code, 400)
            send.assert_not_called()

    def test_predict_filters_and_validation(self):
        result = self.client.post("/predict", json={"prompt": "translate a poem", "eligible": ["GLM"]})
        self.assertEqual(result.json["best_model"], "GLM")
        self.assertEqual(set(result.json["scores"]), {"GLM"})
        self.assertEqual(self.client.post("/predict", json={"prompt": "a" * 33000}).status_code, 400)
        self.assertEqual(self.client.post("/predict", json=[]).status_code, 400)
        self.assertEqual(self.client.post("/predict", json={"prompt": "a" * 300000}).status_code, 413)

    @patch("app.requests.post")
    def test_native_history_and_replies(self, send):
        responses = {"Gemini": {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]},
                     "Claude": {"content": [{"text": "OK"}]},
                     "ChatGPT": {"choices": [{"message": {"content": "OK"}}]}}
        for name, response in responses.items():
            send.return_value.json.return_value = response
            result = self.client.post("/chat", json={**self.chat, "model": name, "api_key": "test",
                "history": [{"role": "user", "content": "First"}, {"role": "assistant", "content": "Second"}]})
            self.assertEqual(result.json["reply"], "OK")
            payload = send.call_args.kwargs["json"]
            self.assertEqual(len(payload.get("messages", payload.get("contents"))), 3)

    @patch("app.gateway_models", return_value={"GLM": ["zai/glm-5.4"]})
    @patch("app.requests.post")
    def test_gateway_stream_and_invalid_model(self, send, _catalog):
        upstream = MagicMock()
        upstream.iter_lines.return_value = [b'data: {"choices":[{"delta":{"content":"Hi"}}]}', b"data: [DONE]"]
        send.return_value = upstream
        payload = {**self.chat, "source": "gateway", "model": "GLM", "api_key": "test", "stream": True}
        result = self.client.post("/chat", json=payload)
        self.assertIn(b'"done":true', result.data)
        self.assertIn(b'"Hi"', result.data)
        self.assertEqual(send.call_args.args[0], app.GATEWAY + "/chat/completions")
        self.assertEqual(send.call_args.kwargs["json"]["model"], "zai/glm-5.4")
        result = self.client.post("/chat", json={**payload, "submodel": "unknown"})
        self.assertEqual(result.status_code, 400)
        self.assertEqual(send.call_count, 1)


if __name__ == "__main__":
    unittest.main()
