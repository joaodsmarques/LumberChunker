"""Deterministic orchestration of the paper's sequential boundary procedure."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Protocol, runtime_checkable

from .documents import Document
from .results import build_result, estimate_tokens
from .storage import read_json, write_json

ALGORITHM_VERSION = "paper-sequential-v1"
CHECKPOINT_VERSION = 1  # independent of the result schema
MAX_RETRY_WAIT = 60.0
MAX_ATTEMPTS = 10
DEMO_NAME = "demo"
SYSTEM_PROMPT = """You will receive as input an english document with paragraphs identified by 'ID XXXX: <text>'.

Task: Find the first paragraph (not the first one) where the content clearly changes compared to the previous paragraphs.

Output: Return the ID of the paragraph with the content shift as in the exemplified format: 'Answer: ID XXXX'.

Additional Considerations: Avoid very long groups of paragraphs. Aim for a good balance between identifying content shifts and keeping groups manageable."""


class SegmentationError(RuntimeError):
    """A run could not finish. Messages are safe to show and to persist."""


class Cancelled(SegmentationError):
    pass


class ProviderError(SegmentationError):
    """Raised by a provider. ``retryable`` asks segment() to repeat the same window.

    ``retry_after`` is the minimum number of seconds to wait first, for example
    from a rate limit's Retry-After header. Waits are capped at MAX_RETRY_WAIT.
    """

    def __init__(self, message, *, retryable=False, retry_after=None):
        super().__init__(message)
        if retry_after is not None:
            _check_number("Retry after", retry_after, math.inf)
        self.retryable = retryable
        self.retry_after = retry_after


@runtime_checkable
class Provider(Protocol):
    """What segment() needs from a language model.

    ``name`` and ``model`` identify the provider in results and checkpoints.
    ``complete`` returns the model's raw reply text. Raise ProviderError for
    expected failures and set ``retryable=True`` only for transient ones. Any
    other exception fails the run, and only its type name is reported. A reply
    without exactly one ``Answer: ID <number>`` inside the window is retried.
    """

    name: str
    model: str

    def complete(self, system: str, user: str, temperature: float | None) -> str: ...


class DemoProvider:
    """Deterministic midpoint boundaries for exercising the UI, NOT semantic segmentation."""

    name = DEMO_NAME
    model = "offline-midpoint-v1"

    def complete(self, system, user, temperature):
        # Only match markers inserted by make_window, not ID-like text mid-line.
        ids = [int(value) for value in re.findall(r"^ID (\d+):", user, re.MULTILINE)]
        return f"Answer: ID {ids[max(1, len(ids) // 2)]}"


def is_demo(provider):
    return isinstance(provider, DemoProvider)


@dataclass(frozen=True)
class Config:
    threshold: int = 550
    max_attempts: int = 3
    retry_delay: float = 1.0
    temperature: float | None = 0.1

    def __post_init__(self):
        if type(self.threshold) is not int or not 1 <= self.threshold <= 100000:
            raise ValueError("Threshold must be an integer between 1 and 100000.")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= MAX_ATTEMPTS:
            raise ValueError(f"Attempts must be between 1 and {MAX_ATTEMPTS}.")
        _check_number("Retry delay", self.retry_delay, 60)
        if self.temperature is not None:
            _check_number("Temperature", self.temperature, 2)


def _check_number(name, value, maximum):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= maximum):
        raise ValueError(f"{name} must be between 0 and {maximum}.")


def _check_provider(provider):
    if not isinstance(provider, Provider) or not callable(provider.complete):
        raise ValueError("Provider must define name, model, and complete(system, user, temperature).")
    if not isinstance(provider.name, str) or not provider.name.strip() or not isinstance(provider.model, str):
        raise ValueError("Provider name must be nonempty text and model must be text.")
    if provider.name == DEMO_NAME and not is_demo(provider):
        raise ValueError(f"Provider name '{DEMO_NAME}' is reserved for the offline demo.")


def make_window(document, start, threshold):
    lines, words, end = [], 0, start
    # Include the paragraph crossing theta, per Section 3.1. Require two
    # paragraphs so a boundary other than the first is possible.
    while end < len(document.paragraphs):
        paragraph = document.paragraphs[end]
        line = f"ID {end}: {document.text[paragraph.start:paragraph.end]}"
        lines.append(line)
        words += len(line.split())
        end += 1
        if round(1.2 * words) > threshold and end - start >= 2:
            break
    return end, "\n".join(lines)


def parse_boundary(response, start, end):
    """Find 'Answer: ID <n>' anywhere in the reply, as the original script did.

    Surrounding text, markdown and trailing punctuation are tolerated. A reply that
    names two different IDs is ambiguous and rejected.
    """
    if not isinstance(response, str):
        raise ValueError("Model returned no text.")
    answers = {int(value) for value in re.findall(r"Answer:\W*ID\s*(\d+)", response, re.IGNORECASE)}
    if len(answers) != 1:
        raise ValueError("Model must answer with exactly one 'Answer: ID <number>'.")
    boundary = answers.pop()
    if not start < boundary < end:
        raise ValueError("Boundary must be a non-first paragraph in the current window.")
    return boundary


class Checkpoint:
    """Completed boundary decisions for one exact run, saved after each decision.

    A checkpoint is bound to the document text and paragraphs, the settings that
    shape the output (threshold and temperature), provider identity, prompt, and
    algorithm version. Retry settings are not bound, so a run that failed on
    retries can resume with more attempts or a longer delay. restore() replays every
    saved decision against freshly built windows, so a checkpoint can never move
    the cursor past text that was not shown to the provider.
    """

    def __init__(self, path, document, config, provider):
        self.path = Path(path)
        self._document, self._config = document, config
        output_settings = {"threshold": config.threshold, "temperature": config.temperature}
        source = {"document": document.to_dict(), "config": output_settings,
                  "provider": provider.name, "model": provider.model,
                  "algorithm": ALGORITHM_VERSION, "prompt": SYSTEM_PROMPT}
        self._fingerprint = hashlib.sha256(
            json.dumps(source, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def restore(self):
        """Return ``(boundaries, trace)``; raise ValueError if missing or mismatched."""
        if not self.path.is_file():
            raise ValueError("Resume requires an existing checkpoint.")
        try:
            saved = read_json(self.path)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("Checkpoint is not valid JSON.") from exc
        if not isinstance(saved, dict) or saved.get("schema_version") != CHECKPOINT_VERSION \
                or saved.get("fingerprint") != self._fingerprint:
            raise ValueError("Checkpoint input, configuration, model, or algorithm does not match.")
        boundaries, trace = saved.get("boundaries"), saved.get("trace")
        count = len(self._document.paragraphs)
        if (not isinstance(boundaries, list) or not isinstance(trace, list)
                or any(type(x) is not int or not 0 < x < count for x in boundaries)
                or boundaries != sorted(set(boundaries)) or len(trace) != len(boundaries)):
            raise ValueError("Checkpoint has invalid boundaries or trace.")
        previous = 0
        for boundary, decision in zip(boundaries, trace):
            expected_end, expected_window = make_window(self._document, previous, self._config.threshold)
            if (not isinstance(decision, dict) or decision.get("start") != previous
                    or decision.get("boundary") != boundary or decision.get("window_end") != expected_end
                    or not previous < boundary < expected_end
                    or decision.get("estimated_tokens") != estimate_tokens(expected_window)
                    or type(decision.get("attempts")) is not int
                    or not 1 <= decision["attempts"] <= MAX_ATTEMPTS):
                raise ValueError("Checkpoint trace does not match valid window decisions.")
            previous = boundary
        return boundaries, trace

    def save(self, boundaries, trace):
        write_json(self.path, {"schema_version": CHECKPOINT_VERSION, "fingerprint": self._fingerprint,
                               "boundaries": boundaries, "trace": trace})


def _ask(provider, window, start, end, temperature):
    """One request; every failure comes back as a ProviderError with a safe message."""
    try:
        response = provider.complete(SYSTEM_PROMPT, "\nDocument:\n" + window, temperature)
    except ProviderError:
        raise
    except Exception as exc:
        # Third-party messages can echo URLs, document text, or credentials.
        raise ProviderError(f"Provider raised {type(exc).__name__}.") from exc
    try:
        return parse_boundary(response, start, end)
    except ValueError as exc:
        # Never persist raw responses (which can echo document text or secrets).
        raise ProviderError(str(exc), retryable=True) from None


def segment(document: Document, provider: Provider, config: Config | None = None, *,
            checkpoint=None, resume=False, progress=None, cancelled=None):
    """Return contiguous source chunks. Invalid replies never silently move the cursor.

    ``checkpoint`` is a file path, saved after every boundary. ``resume=True``
    continues from it and accepts only identical input, settings, and provider.
    ``progress`` receives event dicts; ``cancelled`` is polled between requests.
    """
    document.validate()
    _check_provider(provider)
    config = config or Config()
    total = len(document.paragraphs)
    store = Checkpoint(checkpoint, document, config, provider) if checkpoint is not None else None
    if resume and store is None:
        raise ValueError("Resume requires an existing checkpoint.")
    boundaries, trace = store.restore() if resume else ([], [])
    start = boundaries[-1] if boundaries else 0

    def report(event, **fields):
        if progress:
            progress({"event": event, "total": total, **fields})

    def check_cancel():
        if cancelled and cancelled():
            raise Cancelled("Run cancelled; completed boundaries were saved.")

    def wait(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            check_cancel()
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))

    if store:
        store.save(boundaries, trace)
    while start < total - 1:
        check_cancel()
        end, window = make_window(document, start, config.threshold)
        for attempt in range(1, config.max_attempts + 1):
            check_cancel()
            report("request", processed=start, window_end=end, attempt=attempt)
            try:
                boundary = _ask(provider, window, start, end, config.temperature)
                break
            except ProviderError as exc:
                if not exc.retryable or attempt == config.max_attempts:
                    raise SegmentationError(f"Boundary selection failed at paragraph {start}: {exc}") from exc
                delay = config.retry_delay * 2 ** (attempt - 1)
                if exc.retry_after is not None:
                    delay = max(delay, exc.retry_after)
                delay = min(MAX_RETRY_WAIT, delay)
                report("retry", processed=start, attempt=attempt, wait=delay)
                wait(delay)
        check_cancel()
        trace.append({"start": start, "window_end": end, "boundary": boundary,
                      "estimated_tokens": estimate_tokens(window), "attempts": attempt})
        boundaries.append(boundary)
        start = boundary  # The selected paragraph starts the NEXT prompt and chunk.
        if store:
            store.save(boundaries, trace)
        report("boundary", processed=start, chunks=len(boundaries))
    check_cancel()
    result = build_result(document, boundaries, config, provider, trace,
                          algorithm=ALGORITHM_VERSION, demo=is_demo(provider))
    report("complete", processed=total, chunks=len(result["chunks"]))
    return result
