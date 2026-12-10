import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import offline  # noqa: F401
from lumberchunker import Config, DemoProvider, Document, segment
from lumberchunker.core import (Cancelled, Checkpoint, ProviderError, SegmentationError, make_window,
                               parse_boundary)


class FakeProvider:
    name, model = "fake", "test-v1"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []

    def complete(self, system, user, temperature):
        self.prompts.append(user)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class CoreTests(unittest.TestCase):
    def test_selected_boundary_reappears_in_next_prompt(self):
        doc = Document.from_records([f"paragraph {i}" for i in range(6)])
        provider = FakeProvider(["Answer: ID 2", "Answer: ID 4", "Answer: ID 5"])
        result = segment(doc, provider)
        self.assertTrue(provider.prompts[1].startswith("\nDocument:\nID 2:"))
        self.assertTrue(provider.prompts[2].startswith("\nDocument:\nID 4:"))
        self.assertEqual([(c["start_paragraph"], c["end_paragraph"]) for c in result["chunks"]],
                         [(0, 2), (2, 4), (4, 5), (5, 6)])
        self.assertEqual("".join(c["text"] for c in result["chunks"]), doc.text)

    def test_window_includes_crossing_paragraph(self):
        doc = Document.from_records(["one two three"] * 4)
        end, _ = make_window(doc, 0, 13)
        self.assertEqual(end, 3)  # ID marker + 3 words => 6 approximate tokens each

    def test_minimum_two_paragraphs_even_when_first_is_long(self):
        doc = Document.from_records(["long " * 100, "second", "third"])
        self.assertEqual(make_window(doc, 0, 1)[0], 2)

    def test_single_paragraph_never_calls_model(self):
        result = segment(Document.from_text("  A single paragraph.\n"), FakeProvider([]))
        self.assertEqual(result["chunks"][0]["text"], "  A single paragraph.\n")
        self.assertEqual(result["trace"], [])

    def test_short_tail_is_processed(self):
        provider = FakeProvider(["Answer: ID 1", "Answer: ID 2"])
        self.assertEqual(len(segment(Document.from_records(["a", "b", "c"]), provider)["chunks"]), 3)

    def test_reject_invalid_ids_and_ambiguous_text(self):
        for response in ["Answer: ID 2", "Answer: ID 5", "Answer: ID 1", "Answer: ID -1",
                         "ID 3", "Answer: ID 3 then Answer: ID 4", "Answer: ID XXXX", "", None]:
            with self.subTest(response=response), self.assertRaises(ValueError):
                parse_boundary(response, 2, 5)

    def test_accept_answer_with_surrounding_text_like_the_original_script(self):
        for response in ["\nAnswer: ID 0003\n", "Answer: ID 3.", "**Answer: ID 3**", "Answer: **ID 3**",
                         "answer: id 3", "The tone changes here.\nAnswer: ID 3",
                         "Answer: ID 3\nParagraph 3 moves to a new scene.", "Answer: ID 3 (Answer: ID 3)"]:
            with self.subTest(response=response):
                self.assertEqual(parse_boundary(response, 2, 5), 3)

    def test_invalid_reply_retries_identical_window(self):
        provider = FakeProvider(["Answer: ID 0", "Answer: ID 1"])
        result = segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0))
        self.assertEqual(provider.prompts[0], provider.prompts[1])
        self.assertEqual(result["trace"][0]["attempts"], 2)

    def test_bounded_retries_never_skip_source(self):
        provider = FakeProvider(["invalid"] * 3)
        with self.assertRaises(SegmentationError):
            segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0))
        self.assertEqual(len(provider.prompts), 3)

    def test_fatal_provider_errors_fail_once(self):
        provider = FakeProvider([ProviderError("Access denied.")])
        with self.assertRaises(SegmentationError):
            segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0))
        self.assertEqual(len(provider.prompts), 1)

    def test_checkpoint_resumes_completed_boundaries(self):
        doc = Document.from_records(["a", "b", "c", "d"])
        config = Config(max_attempts=1, retry_delay=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            first = FakeProvider(["Answer: ID 2", "invalid"])
            with self.assertRaises(SegmentationError):
                segment(doc, first, config, checkpoint=path)
            second = FakeProvider(["Answer: ID 3"])
            result = segment(doc, second, config, checkpoint=path, resume=True)
            self.assertTrue(second.prompts[0].startswith("\nDocument:\nID 2:"))
            self.assertEqual([c["start_paragraph"] for c in result["chunks"]], [0, 2, 3])
            self.assertEqual("".join(c["text"] for c in result["chunks"]), doc.text)

    def test_resume_rejects_changed_input_settings_model_and_chapters(self):
        doc = Document.from_records([{"Chunk": "a", "Chapter": "I"}, "b"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            segment(doc, DemoProvider(), checkpoint=path)
            for changed_doc, config, provider in [
                (Document.from_text("changed"), Config(), DemoProvider()),
                (doc, Config(threshold=100), DemoProvider()),
                (doc, Config(temperature=0.5), DemoProvider()),
                (doc, Config(temperature=None), DemoProvider()),
                (doc, Config(), FakeProvider([])),
                (Document.from_records(["a", "b"]), Config(), DemoProvider()),
            ]:
                with self.subTest(), self.assertRaises(ValueError):
                    segment(changed_doc, provider, config, checkpoint=path, resume=True)

    def test_resume_accepts_changed_retry_settings(self):
        doc = Document.from_records(["a", "b", "c", "d"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            first = FakeProvider([ProviderError("Busy.", retryable=True), "Answer: ID 2",
                                  ProviderError("Busy.", retryable=True), ProviderError("Busy.", retryable=True)])
            with self.assertRaises(SegmentationError):
                segment(doc, first, Config(max_attempts=2, retry_delay=0), checkpoint=path)
            # The saved decision took 2 attempts; resuming with fewer or more must both work.
            for attempts in (1, 5):
                with self.subTest(attempts=attempts):
                    second = FakeProvider(["Answer: ID 3"])
                    result = segment(doc, second, Config(max_attempts=attempts, retry_delay=0.5),
                                     checkpoint=path, resume=True)
                    self.assertEqual([c["start_paragraph"] for c in result["chunks"]], [0, 2, 3])
                    self.assertEqual(result["trace"][0]["attempts"], 2)
                    path.write_text(json.dumps({**json.loads(path.read_text()),
                                                "boundaries": [2], "trace": result["trace"][:1]}))

    def test_retry_waits_at_least_retry_after_and_at_most_the_cap(self):
        events = []
        provider = FakeProvider([ProviderError("Rate limited.", retryable=True, retry_after=0.05), "Answer: ID 1"])
        segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0), progress=events.append)
        self.assertEqual([e["wait"] for e in events if e["event"] == "retry"], [0.05])
        events.clear()
        with patch("lumberchunker.core.MAX_RETRY_WAIT", 0.01):
            provider = FakeProvider([ProviderError("Rate limited.", retryable=True, retry_after=3600), "Answer: ID 1"])
            segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0), progress=events.append)
        self.assertEqual([e["wait"] for e in events if e["event"] == "retry"], [0.01])

    def test_invalid_retry_after_is_rejected(self):
        for value in [-1, float("nan"), float("inf"), "5", True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ProviderError("x", retryable=True, retry_after=value)

    def test_corrupt_checkpoint_boundaries_rejected(self):
        doc = Document.from_records(["a", "b", "c"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            segment(doc, DemoProvider(), checkpoint=path)
            saved = json.loads(path.read_text())
            saved["boundaries"] = [1, 1]
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                segment(doc, DemoProvider(), checkpoint=path, resume=True)

    def test_checkpoint_cannot_skip_beyond_a_submitted_window(self):
        doc = Document.from_records(["a"] * 8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            config = Config(threshold=1)
            segment(doc, DemoProvider(), config, checkpoint=path)
            saved = json.loads(path.read_text())
            saved["boundaries"] = [7]
            saved["trace"] = [saved["trace"][0]]
            saved["trace"][0]["boundary"] = 7
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                segment(doc, DemoProvider(), config, checkpoint=path, resume=True)

    def test_cancel_keeps_checkpoint(self):
        events = []
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            with self.assertRaises(Cancelled):
                segment(Document.from_records(["a", "b", "c"]), DemoProvider(), checkpoint=path,
                        progress=events.append, cancelled=lambda: any(e["event"] == "boundary" for e in events))
            self.assertEqual(json.loads(path.read_text())["boundaries"], [1])

    def test_chapter_metadata_contains_intermediate_chapters(self):
        doc = Document.from_records([{"Chunk": x, "Chapter": y} for x, y in
                                     [("a", "one"), ("b", "two"), ("c", "three"), ("d", "four")]])
        result = segment(doc, FakeProvider(["Answer: ID 3"]))
        self.assertEqual(result["chunks"][0]["chapters"], ["one", "two", "three"])

    def test_randomized_partition_invariants(self):
        rng = random.Random(18)
        for n in range(1, 65):
            source = " \r\n" + "\r\n \r\n".join(f"{i}: " + "word " * rng.randrange(1, 40) for i in range(n)) + "\n\n "
            doc = Document.from_text(source)
            result = segment(doc, DemoProvider(), Config(threshold=rng.randrange(1, 1000)))
            chunks = result["chunks"]
            self.assertEqual("".join(c["text"] for c in chunks), source)
            self.assertEqual([i for c in chunks for i in range(c["start_paragraph"], c["end_paragraph"])], list(range(n)))
            self.assertEqual(chunks[-1]["end_char"], len(source))
            for chunk in chunks:
                self.assertTrue(chunk["text"].strip())
                self.assertEqual(chunk["text"], source[chunk["start_char"]:chunk["end_char"]])

    def test_retryable_provider_errors_retry_then_succeed(self):
        provider = FakeProvider([ProviderError("Busy.", retryable=True), "Answer: ID 1"])
        result = segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0))
        self.assertEqual(result["trace"][0]["attempts"], 2)

    def test_unexpected_provider_exceptions_fail_once_without_their_message(self):
        provider = FakeProvider([RuntimeError("https://x.invalid?key=secret-value")])
        with self.assertRaises(SegmentationError) as caught:
            segment(Document.from_records(["a", "b"]), provider, Config(retry_delay=0))
        self.assertEqual(len(provider.prompts), 1)
        self.assertNotIn("secret", str(caught.exception))
        self.assertIn("RuntimeError", str(caught.exception))

    def test_malformed_providers_fail_before_any_request(self):
        class NoComplete:
            name, model = "custom", "m"

        class Impostor(FakeProvider):
            name = "demo"

        class NotCallable:
            name, model, complete = "custom", "m", "text"

        for provider in [object(), NoComplete(), Impostor([]), NotCallable()]:
            with self.subTest(provider=type(provider).__name__), self.assertRaises(ValueError):
                segment(Document.from_records(["a", "b"]), provider)

    def test_custom_provider_results_are_not_marked_demo(self):
        self.assertFalse(segment(Document.from_records(["a", "b"]), FakeProvider(["Answer: ID 1"]))["demo"])
        self.assertTrue(segment(Document.from_records(["a", "b"]), DemoProvider())["demo"])

    def test_checkpoint_round_trip_and_missing_file(self):
        doc, config, provider = Document.from_records(["a", "b", "c"]), Config(), DemoProvider()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Checkpoint(Path(temp) / "checkpoint.json", doc, config, provider)
            with self.assertRaises(ValueError):
                checkpoint.restore()
            end, window = make_window(doc, 0, config.threshold)
            trace = [{"start": 0, "window_end": end, "boundary": 1,
                      "estimated_tokens": round(1.2 * len(window.split())), "attempts": 1}]
            checkpoint.save([1], trace)
            self.assertEqual(checkpoint.restore(), ([1], trace))
            other = Checkpoint(checkpoint.path, doc, Config(threshold=10), provider)
            with self.assertRaises(ValueError):
                other.restore()
            checkpoint.path.write_text("not json")
            with self.assertRaises(ValueError):
                checkpoint.restore()

    def test_invalid_settings(self):
        for setting in [{"threshold": 0}, {"threshold": True}, {"max_attempts": 0}, {"retry_delay": float('nan')},
                        {"temperature": 3}, {"temperature": True}, {"threshold": 2.5}]:
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                Config(**setting)


if __name__ == "__main__":
    unittest.main()
