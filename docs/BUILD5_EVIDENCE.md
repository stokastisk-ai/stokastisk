# Build 5: evidence recorded after publication

This is **source documentation**, written after the immutable build-5 wheel
(`stokastisk-0.1.0-5-cp313-cp313-linux_x86_64.whl`, 38,057,515 bytes, SHA-256
`fe80d7c36fa78cf8a26feb1e00bb5f1f006ca45a027450353603976320ae0b3e`) was published. The wheel, `sdk/` and therefore
`stokastisk.check_model()`, `compat.FEATURES` and the generated [feature matrix](guide/feature-matrix.md) are unchanged: they report the
build-3 evidence they were built with. Where they say "TP=2, PP=2" they mean two separate layouts, TP=2/PP=1 and TP=1/PP=2; the combined
layout was never run and the SDK refuses it on the supported target (world size above 2).

## What has been shown, and on which build

| Claim | Build | Evidence class | Status |
|---|---|---|---|
| Distributed offline runs: Qwen2.5-0.5B, 3B and Coder-7B with TP=2/PP=1 and TP=1/PP=2 (FP16) | 3 | Kaggle 2×T4 (notebooks 15, 18, 19) | verified on build 3; not repeated on build 5 |
| Install, serve and generate: Qwen2.5-0.5B-Instruct, TP=1/PP=1, FP16, `TRITON_ATTN` | 5 | Kaggle 2×T4, Enigma notebooks, run by the owner | verified |
| Enigma integration through Firebase: identity, registration, heartbeat, telemetry, clean shutdown | 5 | Kaggle 2×T4, notebook 03, 2026-12-02 | verified |
| Browser-to-GPU Playground inference, committed and read back | 5 | same session | verified for **one** job |
| Two-job Playground acceptance | 5 | same session | **partial (1 of 2)**; overall verdict inconclusive |
| Gemma 3 1B IT, FP16, Transformers (not Stokastisk) | none | owner's separate baseline notebook: model load only, no FP16 generation recorded | reference only |
| Gemma 3 1B IT on Stokastisk, any parallel layout | 5 | notebook 04 | **not verified**: no Kaggle run yet |

## Gemma 3 1B IT: static audit of the build-5 wheel

* The wheel ships `vllm/model_executor/models/gemma3.py` and registers `Gemma3ForCausalLM`. Registration is not runtime evidence;
  `check_model()` correctly answers `UNKNOWN_REQUIRES_EVIDENCE`.
* The pinned vLLM refuses `float16` for model type `gemma3_text` (numerical instability), and the T4 has no native `bfloat16`. The unchanged
  wheel can therefore only attempt this checkpoint in **float32**, unquantized. The guard is not removed or bypassed.
* Notebook [04](../notebooks/04_enigma_stokastisk_build5_gemma3_1b_parallel_firebase.ipynb) records the FP16 refusal at run time, then tests
  TP=1/PP=1, TP=2/PP=1 and TP=1/PP=2 in float32 with per-worker proof, and gates TP=2/PP=2 without allocating CUDA memory.
* No candidate wheel is proposed. One would only be justified by a runtime failure in that notebook that needs a source change, under a new
  build identity and with its own Kaggle validation.

Notebooks 01-04 in `notebooks/` are generated in the Enigma repository; do not edit them here.
