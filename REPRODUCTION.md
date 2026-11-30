# Runtime and data requirements

## Offline use

Run `./g3 scorecards` to recompute all published counts from the CSV files. The equivalent Python entry point is `python3 scripts/verify_results.py`. The synthetic preflight exercises the study contracts offline. Use `./g3 --help` for the full command list. The CPU suite exercises routing, abstention, registration, checkpoint handling and statistical aggregation. Integration tests that need the original chart or reader files report a skip when those files are absent.

## Local research assets

Set `G3_ASSET_ROOT` to a restored asset checkout. The research adapters expect `work/reference/`, `work/chartqa/`, `work/models/`, `reference_kit/` and the locally pinned `results/reference_v2/` there. The full reference contains the original output rows and its own checksum manifest. For tests with this material, set `G3_RELEASE_FOR_TESTS` to the same absolute directory.

For model work, supply the registered local weights, processor and manifests for Qwen3-VL-2B-Instruct or Qwen3-VL-4B-Instruct as required by the operation. Install the compatible inference environment and specify its interpreter with `G3_GPU_PYTHON`. The reader checks local digests and uses offline model loading. For live OCR, supply the registered Tesseract executable and English language data through the reader configuration. A new machine needs its own device and runtime checks before live work.

The fixed wording for the synthetic extrema, slots, publisher questions and four-choice retention is provided by the study owner. Set `G3_QUESTION_BANK` to a local UTF-8 JSON object mapping each ID in `configs/question-digests.json` to its original text. The model adapter verifies the UTF-8 SHA-256 of each entry. The retention entry has the named substitutions `{word}` and `{choices}`. Caller-supplied job inputs retain their registered identities. No model or wording bank is needed for the released scorecards.

## Inspect a registered operation

```bash
./g3 study p3 plan --template
```

Use `./g3 study --help` to inspect phase names and each phase's help to list its operations. Bind inputs, hashes and local resource admission to a job before executing it. Codes, input identities, seeds and completed cases are written to the operation's output. Independent evaluation requires a locked candidate and comparison, family-disjoint inputs, and predictions committed before opening the answer key.

## Upstream materials

ChartQA images and publisher charts are obtained from their respective sources. Qwen model files, fonts, Tesseract and language data have their own distribution terms. The release contains the study implementation, synthetic fixtures and derived correctness indicators. Chart IDs in the released score tables are pseudonymous and stable across the two ChartQA definitions.
