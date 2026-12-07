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
| Browser-to-GPU Playground inference, committed and read back | 5 | notebook 03, 2026-12-02 (attempt `20261202T233252Z-20aa459a`) | verified for one job; that attempt's two-job acceptance was partial (1 of 2), overall inconclusive |
| **Notebook 03 end-to-end acceptance**: platform, SDK, local inference, auth, production index, registration, heartbeat, telemetry, five browser jobs, connector and server shutdown | 5 | notebook 03, 2026-12-03 (attempt `20261203T145640Z-088db3ae`, connector `4e2d3a06`), Qwen2.5-0.5B-Instruct TP=1/PP=1 | **`END_TO_END_PASS`**. Evidence manifest 19/19; a later read-only check of production found all five jobs `succeeded` on attempt 1, gap-free events that reassemble to the committed hash, a committed assistant message for each, and the run ended |
| Gemma 3 1B IT, FP16, Transformers (not Stokastisk) | none | owner's separate baseline notebook | reference only |
| Gemma 3 1B IT original checkpoint: gated download, 8 files verified; two-rank NCCL all-reduce on 2×T4 | 5 | notebook 04, 2026-12-03 (attempt `20261203T154047Z-0cab08cc`, with cells edited by the owner) | verified |
| Gemma 3 1B IT, FP16 on the build-5 engine | 5 | same attempt | **refused** by the engine ("does not support float16 ... Numerical instability") |
| Gemma 3 1B IT, float32: TP=1/PP=1 and TP=1/PP=2 offline, TP=2/PP=1 serving | 5 | same attempt | **failed**: `OutOfResources: shared memory, Required: 81920, Hardware limit: 65536`. TP=2/PP=1 offline proof was not run (no TP=1 reference) |
| Gemma 3 1B IT on the experimental candidate `7rc1`, float32: TP=1, TP=2/PP=1, TP=1/PP=2 | 7rc1 (unpublished) | Kaggle 2×T4, 2026-12-04 (attempt `20261204T180648Z-2b821454`) | passed; evidence belongs to 7rc1, not to build 5 ([CANDIDATE_7RC1_EVIDENCE.md](CANDIDATE_7RC1_EVIDENCE.md)) |

## Gemma 3 1B IT on build 5

* The wheel ships `vllm/model_executor/models/gemma3.py` and registers `Gemma3ForCausalLM`. Registration is not runtime evidence.
* The pinned vLLM refuses `float16` for model type `gemma3_text`, and the T4 has no native `bfloat16`. The guard is not removed or bypassed.
* In `float32`, build 5 cannot start this model on a T4: the unified-attention kernel for the **global** (no sliding window) layers needs
  81920 bytes of shared memory with a 32-token K/V tile. This is a per-kernel limit, not VRAM exhaustion, and no run-time setting of
  build 5 changes that tile. A source change is therefore needed; it is proposed as an experimental candidate with its own build tag.
* Notebook [04](../notebooks/04_enigma_stokastisk_build7_gemma3_1b_parallel_firebase.ipynb) (now installs build 7) could run the stock wheel or the candidate at the time; each
  result belongs to the artifact it names. TP=2 with PP=2 needs four GPUs and stays gated.

Notebooks 01-07 in `notebooks/` are generated in the Enigma repository; do not edit them here.
