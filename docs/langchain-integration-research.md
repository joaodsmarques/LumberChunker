# LumberChunker and LangChain integration feasibility

Checked 2026-11-18. This is research and a proposed design; no integration code,
package publication, issue, or pull request was created.

## Answer

A LumberChunker integration is technically feasible. The supported contribution
route is an independently maintained package, followed by a LangChain documentation
listing request. A new splitter implementation PR to `langchain-ai/langchain`
(including `libs/text-splitters`, `libs/core`, or `libs/partners`) is outside the
current new-integration policy. The official guide explicitly requires independent
publication and rules out new integration code PRs to any `langchain-ai` repository.
[Official integration policy](https://docs.langchain.com/oss/python/contributing/integrations-langchain)

## Verified contribution rules

- The main monorepo's `core` package owns abstractions, `text-splitters` owns splitter
  utilities, and `partners` contains selected integrations maintained by LangChain.
  Most providers maintain separate packages/repositories. Those existing locations
  do not imply that a new contribution is eligible there.
  [Monorepo package map](https://github.com/langchain-ai/langchain/blob/master/libs/README.md)
- `langchain-community` is sunset and its repository was archived on June 19, 2026.
  It is not a destination for a new LumberChunker integration.
  [Community repository](https://github.com/langchain-ai/langchain-community)
- Publish the independent package before requesting a listing. File the
  [Integration listing issue](https://github.com/langchain-ai/docs/issues/new?template=06-integration-submission.yml)
  in **`langchain-ai/docs`**. Maintainer application of `integration-run` triggers
  an automated listing PR. Manual listing PRs are closed by automation.
  The default is external documentation via `scripts/data/integration_external_docs.yaml`.
  A hosted guide needs 50,000 monthly package downloads or maintainer featured status;
  hosted documentation remains documentation only, with code hosted independently.
  [Publication and listing guide](https://docs.langchain.com/oss/python/contributing/publish-langchain)
- The issue form includes `document_transformers` but no `text_splitters` component.
  Its required fields include name, language, component, docs URL, description,
  and confirmation that the package is published; Python needs its actual PyPI name.
  [Current issue form source](https://github.com/langchain-ai/docs/blob/main/.github/ISSUE_TEMPLATE/06-integration-submission.yml)
- Splitters are absent from the encouraged component list; document transformers
  are explicitly discouraged for niche use cases. This does not prohibit independent
  interoperability, but it makes listing classification/acceptance uncertain.
  Ask maintainers to confirm the right category rather than presenting a
  `document_transformers` listing as guaranteed acceptance.
  [Component guidance](https://docs.langchain.com/oss/python/contributing/integrations-langchain)
- Larger upstream contributions require a linked issue, maintainer approval, and
  assignment before a PR. All contributions must be in English. These are conditions
  for an eventual upstream submission, not permission to bypass the integration rule.
  [Contribution requirements](https://docs.langchain.com/oss/python/contributing/overview)

## Existing LumberChunker work and licensing

The original project's open [issue #4, “LangChain TextSplitter Implement”](https://github.com/joaodsmarques/LumberChunker/issues/4)
was opened January 1, 2025. It requests an adapter resembling `CharacterTextSplitter`;
the issue page shows no linked development PR. An organization-scoped GitHub issue
search and web searches found no LangChain-owned LumberChunker issue or integration.
This is a bounded search, not proof that no private or unindexed implementation exists.
[Search query](https://github.com/search?q=org%3Alangchain-ai+LumberChunker&type=issues)

The original public repository's GitHub metadata reports `license: null`; its license
endpoint returns 404. This checkout also lacks a license declaration in `pyproject.toml`.
Resolve the rights and attribution for reused source/prompt text with the relevant
authors before distributing a derivative integration; do not assume the upstream
project is MIT licensed because LangChain is.
[Upstream metadata](https://api.github.com/repos/joaodsmarques/LumberChunker),
[upstream license endpoint](https://api.github.com/repos/joaodsmarques/LumberChunker/license)

## Technical fit

`TextSplitter` is a `BaseDocumentTransformer` with abstract
`split_text(text) -> list[str]`. It supplies `create_documents`, `split_documents`,
and `transform_documents`. Its defaults describe a maximum chunk size, 200-character
overlap and whitespace stripping; inherited start-index calculation searches the
source using the configured overlap. Those defaults need deliberate treatment for
exact semantic partitions.
[TextSplitter source](https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/base.py)

The inspected upstream `langchain-text-splitters` source declares Python >=3.11
and `langchain-core>=1.4.7,<2`. This checkout's `pyproject.toml` declares Python >=3.10
and no runtime dependencies. A current standalone adapter may require Python >=3.11
without raising the minimum for the independent core. These are source snapshots,
not a verified package release/compatibility matrix.
[Upstream package metadata](https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/pyproject.toml),
[local package metadata](../pyproject.toml)

Locally, `segment` already accepts a small provider protocol (`lumberchunker.Provider`) and returns contiguous
source slices with exact character/paragraph offsets. Its threshold is the approximate
input-window target, not a hard output size; the algorithm makes sequential boundary
decisions. See [core](../lumberchunker/core.py),
[methodology](METHODOLOGY.md), and [README](../README.md). The maintained local package
is newer than the original repository's legacy scripts and must itself be releasable
if a published adapter depends on it.

## Recommended package design (proposal, not upstream requirements)

1. Create an independent distribution provisionally named `langchain-lumberchunker`
   with import `langchain_lumberchunker` and class `LumberChunkerTextSplitter`.
   Check registry availability and choose a supported dependency range during
   implementation. Depend on the released `lumberchunker` core and
   `langchain-text-splitters`; avoid depending on the full `langchain` package.
2. Accept a caller-configured `BaseChatModel`. Adapt the existing provider's
   `complete(system, user, temperature)` into system/user messages and model invocation.
   Keep provider model selection and credentials with the caller. Normalize text
   output explicitly and surface refusals, non-text replies, and failures.
3. Reuse core paragraph/window/boundary logic. Implement `split_text`, and override
   document creation as needed to use returned exact offsets. Deep-copy source
   metadata, preserve exact source text, and document offset metadata/collision rules.
4. Expose the algorithm's window `threshold` and retry settings explicitly. Use no
   overlap and no whitespace stripping. Reject unsupported `chunk_size`,
   `chunk_overlap`, token-length, or separator options instead of silently ignoring
   them or claiming a hard size cap. Explain that very long paragraphs can exceed
   model context limits.
5. Keep decisions within each document sequential. For an initial adapter, an
   executor-backed async transformer can reuse the synchronous core; native
   `ainvoke` would need a shared async-capable orchestration path. Parallelizing
   independent documents is a separate opt-in feature with cost/rate-limit controls.

## Validation and release prerequisites

Use focused contract tests: exact reconstruction and offsets; metadata isolation;
empty/single/multiple paragraphs; repeated text; Unicode; malformed/out-of-window
boundaries; retry exhaustion; provider exceptions; supported constructor options;
and synchronous/asynchronous behavior. Mock models should make offline CI possible.
Run a small real-model example before claiming provider compatibility, and distinguish
the deterministic demo from semantic results.

LangChain asks integrations to use standard tests **if applicable**. Its current
guide does not identify a splitter-specific standard suite, so do not claim that a
chat-model suite is required for this wrapper. Add applicable suites if one exists
when implementing; custom splitter contract tests are still necessary.
[Standard-test guide](https://docs.langchain.com/oss/python/contributing/standard-tests-langchain)

Before publication: resolve licensing; release the maintained core; build/install
the adapter in a clean environment; test the declared Python/dependency range;
publish honest installation/examples/limitations; and establish a maintainer and
source/issues links. Publication and filing the external issue remain future actions.

## Prepared listing fields (fill after release)

| Field | Proposed value |
| --- | --- |
| Display or class name | `LumberChunkerTextSplitter` |
| Language | Python |
| Component | Confirm with maintainers; no splitter option currently exists |
| PyPI package | `langchain-lumberchunker` **only if actually released under that name** |
| Docs URL | Public usage guide URL after publication; no URL asserted here |
| Source repository | Actual public adapter owner/repository after creation |
| Description | “LLM-guided paragraph segmentation for long narrative documents.” |
| Capability flags | Leave blank; chat/vectorstore flags do not describe this splitter |
| Published confirmation | Check only after the registry release exists |

The actionable upstream path is the listing issue after release and category
confirmation. A hosted splitter guide would require explicit maintainer direction
and eligibility; a new code PR to the LangChain monorepo is not the current path.
