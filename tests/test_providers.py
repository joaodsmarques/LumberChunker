from io import BytesIO
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import offline  # noqa: F401
from lumberchunker.core import ProviderError
from lumberchunker.providers import (PROVIDER_NAMES, GeminiProvider, OpenAIProvider, make_provider,
                                     post_json)


class Transport:
    """Records each request and answers with a canned provider reply."""

    def __init__(self, reply=None):
        self.reply, self.calls = reply, []

    def __call__(self, url, payload, headers, timeout):
        self.calls.append((url, payload, headers, timeout))
        return self.reply


def openai_reply(text="Answer: ID 2"):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


class ProviderTests(unittest.TestCase):
    def test_constructing_providers_never_connects(self):
        transport = Transport()
        OpenAIProvider("test-model", "test-key", transport=transport)
        GeminiProvider("test-model", "test-key", transport=transport)
        self.assertEqual(transport.calls, [])

    def test_openai_request_and_reply(self):
        transport = Transport(openai_reply())
        provider = OpenAIProvider("test-model", "test-key", transport=transport)
        self.assertEqual(provider.complete("system", "user", 0.1), "Answer: ID 2")
        (url, payload, headers, timeout), = transport.calls
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(payload["messages"], [{"role": "system", "content": "system"},
                                               {"role": "user", "content": "user"}])
        self.assertEqual(payload["temperature"], 0.1)
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(timeout, 60)

    def test_omit_temperature(self):
        transport = Transport(openai_reply())
        OpenAIProvider("test-model", "test-key", transport=transport).complete("s", "u", None)
        self.assertNotIn("temperature", transport.calls[0][1])

    def test_gemini_request_and_reply(self):
        transport = Transport({"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "hidden thoughts", "thought": True}, {"text": "Answer: ID 2"}]}}]})
        self.assertEqual(GeminiProvider("test-model", "test-key", transport=transport).complete("s", "u", 0.1),
                         "Answer: ID 2")
        url, payload, headers, _ = transport.calls[0]
        self.assertNotIn("test-key", url)
        self.assertEqual(headers, {"x-goog-api-key": "test-key"})
        self.assertEqual(payload["contents"][0]["parts"][0]["text"], "s\nu")

    def test_refusals_and_partial_replies_fail_explicitly(self):
        cases = [(OpenAIProvider, {"choices": [{"finish_reason": "length", "message": {"content": "Answer: ID 2"}}]}),
                 (OpenAIProvider, {"choices": [{"finish_reason": "stop", "message": {"refusal": "No", "content": None}}]}),
                 (OpenAIProvider, []), (GeminiProvider, {"candidates": []}),
                 (GeminiProvider, {"candidates": [{"finishReason": "SAFETY"}]}),
                 (GeminiProvider, {"candidates": ["not an object"]}),
                 (GeminiProvider, {"promptFeedback": {"blockReason": "SAFETY"}})]
        for cls, value in cases:
            with self.subTest(cls=cls, value=value), self.assertRaises(ProviderError) as caught:
                cls("test", "test-key", transport=Transport(value)).complete("s", "u", 0.1)
            self.assertFalse(caught.exception.retryable)

    def test_registry_builds_each_named_provider(self):
        self.assertEqual(PROVIDER_NAMES, ("demo", "gemini", "openai"))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "env-key", "GEMINI_API_KEY": "env-key"}):
            for name in PROVIDER_NAMES:
                self.assertEqual(make_provider(name, "test-model").name, name)
        with self.assertRaises(ValueError):
            make_provider("anthropic", "test-model", "key")

    def test_repr_never_shows_the_key(self):
        self.assertNotIn("test-key", repr(OpenAIProvider("test-model", "test-key")))

    def test_http_errors_are_sanitized_and_classified(self):
        for code in [400, 401, 403, 429, 500, 503]:
            with self.subTest(code=code), patch("lumberchunker.providers.request.build_opener") as build:
                build.return_value.open.side_effect = HTTPError("secret-url", code, "secret-key", {}, BytesIO(b"secret-body"))
                with self.assertRaises(ProviderError) as caught:
                    post_json("https://example.invalid", {}, {}, 1)
                self.assertNotIn("secret", str(caught.exception))
                self.assertEqual(caught.exception.retryable, code in {429, 500, 503})

    def test_rate_limits_honor_retry_after_and_otherwise_wait_a_minute(self):
        cases = [(429, {"Retry-After": "7"}, 7.0), (429, {"Retry-After": "5000"}, 60.0), (429, {}, 60.0),
                 (429, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, 60.0), (503, {"Retry-After": "3"}, 3.0),
                 (503, {}, None), (500, None, None), (401, {}, None)]
        for code, headers, expected in cases:
            with self.subTest(code=code, headers=headers), \
                    patch("lumberchunker.providers.request.build_opener") as build:
                build.return_value.open.side_effect = HTTPError("u", code, "m", headers, BytesIO(b""))
                with self.assertRaises(ProviderError) as caught:
                    post_json("https://example.invalid", {}, {}, 1)
                self.assertEqual(caught.exception.retry_after, expected)

    def test_keys_that_cannot_be_sent_in_a_header_are_rejected_up_front(self):
        for key in ["sk-‑abc", "sk-abc\x00", "sk-a\nb", "sk-\tabc"]:
            with self.subTest(key=key), self.assertRaises(ValueError) as caught:
                OpenAIProvider("test-model", key)
            self.assertNotIn(key.strip(), str(caught.exception))

    def test_connection_errors_are_sanitized(self):
        with patch("lumberchunker.providers.request.build_opener") as build:
            build.return_value.open.side_effect = URLError("secret-key")
            with self.assertRaises(ProviderError) as caught:
                post_json("https://example.invalid", {}, {}, 1)
            self.assertNotIn("secret", str(caught.exception))
            self.assertTrue(caught.exception.retryable)

    def test_transport_serialization(self):
        with patch("lumberchunker.providers.request.build_opener") as build:
            build.return_value.open.return_value.__enter__.return_value.read.return_value = b'{"ok":true}'
            self.assertEqual(post_json("https://example.invalid", {"text": "日本語"}, {"Authorization": "test"}, 2), {"ok": True})
            req = build.return_value.open.call_args.args[0]
            self.assertEqual(json.loads(req.data), {"text": "日本語"})
            self.assertEqual(req.get_method(), "POST")

    def test_missing_credentials_and_invalid_models(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                OpenAIProvider("test")
        for model in ["", "https://other-host", "../evil", "a\nb"]:
            with self.subTest(model=model), self.assertRaises(ValueError):
                GeminiProvider(model, "test")


if __name__ == "__main__":
    unittest.main()
