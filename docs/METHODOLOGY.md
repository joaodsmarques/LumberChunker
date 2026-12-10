# Methodology and compatibility

Source: [LumberChunker, EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.377/),
Section 3.1, Figure 1, Section 5.1, Appendix B. The default prompt is taken from
the original repository's `system_prompt`, which follows Appendix B.

## Maintained algorithm

1. Identify ordered paragraphs and assign zero-based global IDs. TXT uses blank
   lines; JSON preserves explicit paragraph units and chapter metadata.
2. Add whole paragraphs to a window, including the paragraph that crosses the
   approximate context threshold. Default threshold: 550.
3. Ask the selected LLM for the first paragraph at which the narrative shifts.
   Look for `Answer: ID <number>` anywhere in the reply, as the original script
   did, so surrounding text, markdown and punctuation are tolerated. A reply that
   names two different IDs is ambiguous and is retried.
4. Validate that the ID is inside the submitted window and strictly after its
   first paragraph. The chunk ends before that paragraph.
5. Start the next window at that same paragraph. Continue until the remaining
   tail has a single paragraph, which is appended without a model call.

The target is a context-window threshold, not a fixed output chunk size or a
guaranteed model context limit. The word-based estimator from the research script
is retained: `round(1.2 * whitespace_word_count)`. Numbered paragraph markers are
included in window estimates; instruction text and protocol overhead are not.
This is not a model tokenizer. A paragraph is never truncated or split merely to
fit the target. If the first paragraph alone exceeds the target, include a second
paragraph so the model has a valid non-first boundary to select. A very large
paragraph can therefore exceed a provider's context limit; split it explicitly
before running if necessary.

## Explicit edge cases and corrections

The paper does not prescribe retry, refusal, single-paragraph, or final-tail
policies. This implementation makes those choices explicit:

- A single paragraph becomes one chunk without calling an LLM. Every other tail
  is processed, even if below the context target. No last-five-paragraph shortcut.
- Invalid IDs or malformed replies retry the **same** window, up to a finite
  attempt limit (default 3). Failure stops the run. Source text is not skipped.
- Authentication/client errors and refusals fail explicitly; they do not become
  fabricated semantic boundaries. Transient network errors, selected HTTP server
  errors and rate limits are retryable. Retries back off exponentially from the
  retry delay; a rate limit waits as long as its `Retry-After` header asks, or a
  full minute without one, like the original script. No wait exceeds 60 seconds.
  Requests time out after 60 seconds by
  default; API callers can configure a provider timeout up to 120 seconds.
- Cancellation is cooperative between requests and during retry waits. An active
  request can finish or time out before cancellation takes effect. Completed
  boundaries are saved atomically. A response received after cancellation may
  need to be requested again on resume.
- The original loop's unconditional increment after selecting a boundary is
  removed. The selected paragraph starts both the next chunk and next prompt.
- The original script builds its window by removing a paragraph after crossing
  the threshold. The maintained loop includes the crossing paragraph, following
  the paper's description. It also includes the last source paragraph.

These corrections change segmentation behavior relative to the historical
script. They are versioned as `paper-sequential-v1`. New results are not asserted
to match the paper's reported retrieval numbers. The original Gemini 1.0-Pro
setup, manual corpus preparation, embedding model, benchmark evaluation and
provider behavior all affect comparability. The supported Gemini adapter uses
the Gemini Developer API rather than the historical Vertex preview SDK. Safety
settings are left at provider defaults; refusals remain explicit failures.

## Fidelity and provenance

Chunk text is sliced from the submitted source using character offsets.
Concatenating all chunk texts reconstructs `Document.text` exactly, including
separators and leading/trailing whitespace. Offsets are Python Unicode character
indices, not bytes or JavaScript UTF-16 positions. Paragraph ranges are zero-based
and end exclusive. Chapter lists include every distinct chapter in source order,
including intermediate chapters crossed by a chunk.

UTF-8 BOMs are stripped during file decoding. JSON paragraphs are joined with
two newlines to create the canonical source. EPUB and PDF create an extracted
text source; fidelity is relative to that extracted text, not to book pagination
or the original binary file. The UI editor intentionally lets users review this
text. Editing imported text discards explicit JSON paragraph/chapter annotations
and splits again at blank lines.

Checkpoints fingerprint the exact text, paragraph offsets/chapter metadata,
threshold, temperature, provider/model identity, prompt, and algorithm version.
Resume rejects mismatches rather than mixing outputs. Retry settings (attempts and
delay) are not fingerprinted, so a run that failed on retries can resume with more
attempts or a longer delay. A checkpoint stores only completed
boundaries and a trace, never credentials. It does not guarantee that a changed
remote model behind the same ID will behave identically.

## Offline demo and research scope

`DemoProvider` selects the midpoint paragraph of each window. It exists solely
to exercise document handling, orchestration and UI without a key. Demo outputs
are visibly labeled in the browser, CLI and JSON and must not be reported as
semantic segmentation results.

The maintained entry point covers segmentation. Retrieval, RAG, question
generation and the original benchmark comparisons remain in the historical
notebooks; they have not been converted into a verified benchmark runner here.
No network dataset download, embedding model download, or API request happens on
package import or offline UI startup.
