# LumberChunker

LumberChunker segments long-form narrative documents into contiguous chunks by
asking a language model, one window at a time, where the content shifts.

## Source

**Document**:
The exact source text being segmented, together with its ordered paragraphs.
_Avoid_: book, corpus, input

**Paragraph**:
The smallest unit a boundary can fall on; a span of the document with an optional
chapter label. Paragraph IDs are zero-based and global to the document.
_Avoid_: passage, line, record

**Chapter**:
A label carried by a paragraph and reported, in source order, on every chunk that
contains it.

## Segmentation

**Window**:
The consecutive paragraphs, starting at the current position, shown to the
provider in one request.
_Avoid_: batch, group, context

**Context target**:
The approximate token size at which a window stops growing; the paragraph that
crosses it is still included.
_Avoid_: chunk size, limit

**Boundary**:
The paragraph a provider selects as the first one whose content shifts. It ends
the current chunk and starts both the next chunk and the next window.
_Avoid_: split point, break, cut

**Chunk**:
A contiguous span of the document between two boundaries. Concatenating all
chunks reproduces the document exactly.
_Avoid_: segment, passage

**Trace**:
The ordered record of every boundary decision: its window, chosen boundary, and
number of attempts.

## Running

**Provider**:
Something that answers a window with a boundary choice: a language model behind
an API, or the offline demo.
_Avoid_: backend, model, LLM, engine

**Demo**:
The offline provider that always picks each window's midpoint paragraph. It
exercises the workflow and is never a semantic result.
_Avoid_: mock, fake

**Run**:
One segmentation of one document with fixed settings and provider, which can be
cancelled, interrupted, and resumed.
_Avoid_: job, task

**Checkpoint**:
The saved boundaries and trace of an unfinished run, valid only for the exact
document, threshold, temperature, prompt, and provider it was made with. Retry
settings may change on resume.
_Avoid_: snapshot, save file

**Result**:
The finished output of a run: its chunks, trace, and the provenance needed to
interpret them.
_Avoid_: output, response
