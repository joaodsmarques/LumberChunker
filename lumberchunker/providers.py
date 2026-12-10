"""Live REST providers and the registry the CLI and browser UI choose from.

Constructing or importing a provider makes no requests. Each live provider takes
an optional ``transport`` with the signature of ``post_json``; pass one to route
requests through a proxy or to test without a network.
"""

import json
import math
import os
import re
from urllib import error, request

from .core import DEMO_NAME, MAX_RETRY_WAIT, DemoProvider, ProviderError

MAX_RESPONSE = 2 * 1024 * 1024
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _retry_after(status, headers):
    """Seconds to wait before retrying an HTTP error, or None for the normal backoff.

    Honors a numeric Retry-After header. A rate limit without one waits a full
    minute, like the original research script, because quotas are usually per minute.
    """
    try:
        seconds = float(headers.get("Retry-After", ""))
        if math.isfinite(seconds) and seconds >= 0:
            return min(seconds, MAX_RETRY_WAIT)
    except (AttributeError, TypeError, ValueError):
        pass
    return MAX_RETRY_WAIT if status == 429 else None


def post_json(url, payload, headers, timeout):
    """Default transport: POST JSON, return the decoded reply, raise sanitized ProviderErrors."""
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with request.build_opener(_NoRedirect()).open(req, timeout=timeout) as response:
            data = response.read(MAX_RESPONSE + 1)
        if len(data) > MAX_RESPONSE:
            raise ProviderError("Provider response exceeded the size limit.")
        return json.loads(data)
    except error.HTTPError as exc:
        # Deliberately exclude bodies, URLs, headers, SDK reprs, and key values.
        status, retry_after = exc.code, _retry_after(exc.code, exc.headers)
        exc.close()
        raise ProviderError(f"Provider returned HTTP {status}. Check credentials, model access, and quota.",
                            retryable=status in RETRYABLE_STATUS, retry_after=retry_after) from None
    except (error.URLError, TimeoutError, ConnectionError, OSError):
        raise ProviderError("Provider connection failed or timed out.", retryable=True) from None
    except (json.JSONDecodeError, UnicodeError):
        raise ProviderError("Provider returned invalid JSON.", retryable=True) from None


class _LiveProvider:
    name: str
    key_env: str

    def __init__(self, model, api_key=None, timeout=60, *, transport=post_json):
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", model):
            raise ValueError("Enter a valid provider model ID.")
        key = api_key or os.environ.get(self.key_env, "")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Set {self.key_env} or enter a key for this run.")
        if not key.strip().isascii() or not key.strip().isprintable():
            # Such keys cannot be sent in an HTTP header; usually a copy-paste artifact.
            raise ValueError("API key contains unexpected characters. Copy it again from your provider.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 120:
            raise ValueError("Provider timeout must be between 1 and 120 seconds.")
        self.model, self._key, self.timeout, self._transport = model, key.strip(), timeout, transport

    def __repr__(self):
        return f"{type(self).__name__}(model={self.model!r})"  # never the key


class OpenAIProvider(_LiveProvider):
    name = "openai"
    key_env = "OPENAI_API_KEY"

    def complete(self, system, user, temperature):
        payload = {"model": self.model, "messages": [{"role": "system", "content": system},
                   {"role": "user", "content": user}]}
        if temperature is not None:
            payload["temperature"] = temperature
        response = self._transport("https://api.openai.com/v1/chat/completions", payload,
                                   {"Authorization": f"Bearer {self._key}"}, self.timeout)
        try:
            choice = response["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") != "stop" or message.get("refusal"):
                raise ProviderError("Model refused or did not finish its boundary response.")
            text = message["content"]
            if not isinstance(text, str) or not text.strip():
                raise ProviderError("Model returned an empty boundary response.")
            return text
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("Provider response did not contain a text completion.") from None


class GeminiProvider(_LiveProvider):
    name = "gemini"
    key_env = "GEMINI_API_KEY"

    def complete(self, system, user, temperature):
        # Fixed official endpoint. Keys stay in a header, never in a query string.
        payload = {"contents": [{"role": "user", "parts": [{"text": system + "\n" + user}]}]}
        if temperature is not None:
            payload["generationConfig"] = {"temperature": temperature}
        response = self._transport(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            payload, {"x-goog-api-key": self._key}, self.timeout)
        try:
            candidate = response["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise ProviderError("Model refused or did not finish its boundary response.")
            text = "".join(part.get("text", "") for part in candidate["content"]["parts"]
                           if not part.get("thought"))
            if not text.strip():
                raise ProviderError("Model returned an empty boundary response.")
            return text
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("Provider response did not contain a text completion.") from None


_LIVE = {provider.name: provider for provider in (GeminiProvider, OpenAIProvider)}
PROVIDER_NAMES = (DEMO_NAME, *_LIVE)


def make_provider(name, model="", api_key=None):
    """Build a registered provider by name; the CLI and browser UI offer PROVIDER_NAMES."""
    if name == DEMO_NAME:
        return DemoProvider()
    if name not in _LIVE:
        raise ValueError(f"Choose a provider: {', '.join(PROVIDER_NAMES)}.")
    return _LIVE[name](model, api_key)
