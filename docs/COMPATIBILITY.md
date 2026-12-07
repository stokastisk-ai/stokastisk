# Compatibility matrix (Stokastisk 0.1.0)

Machine-readable copy: [compatibility-matrix.json](compatibility-matrix.json).

**Read this first.** Every row below was executed on `0.1.0-7rc1` on Kaggle 2 x Tesla T4. The published release, build 7, differs from `7rc1` only in the
`WHEEL` and `RECORD` files. **The published build 7 file itself was not run on a GPU.**

## Executed configurations

| Model | Layout | Precision | Offline | Serving | Streaming | Structured output | Telemetry and Playground | Status |
|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | TP=1, PP=1 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | PASS |
| `Qwen/Qwen2.5-0.5B-Instruct` | TP=2, PP=1 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | PASS |
| `Qwen/Qwen2.5-0.5B-Instruct` | TP=1, PP=2 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | EXPERIMENTAL |
| `Qwen/Qwen2.5-3B-Instruct` | TP=1, PP=1 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | PASS |
| `Qwen/Qwen2.5-3B-Instruct` | TP=2, PP=1 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | PASS |
| `Qwen/Qwen2.5-3B-Instruct` | TP=1, PP=2 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | EXPERIMENTAL |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | TP=1, PP=1 | FP16 | NOT_RECORDED | BLOCKED | BLOCKED | BLOCKED | NOT_RECORDED | BLOCKED_INSUFFICIENT_MEMORY |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | TP=2, PP=1 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | PASS |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | TP=1, PP=2 | FP16 | NOT_RECORDED | PASS | PASS | PASS | NOT_RECORDED | EXPERIMENTAL |
| `google/gemma-3-1b-it` | TP=1, PP=1 | FP32 | PASS | PASS | PASS | NOT_TESTED | PASS | PASS |
| `google/gemma-3-1b-it` | TP=2, PP=1 | FP32 | PASS | PASS | PASS | NOT_TESTED | PASS | PASS |
| `google/gemma-3-1b-it` | TP=1, PP=2 | FP32 | PASS | PASS | PASS | NOT_TESTED | PASS | EXPERIMENTAL |

`NOT_RECORDED`: no verdict for that API exists for this artifact and model. `NOT_TESTED`: the run did not try it. `BLOCKED`: does not fit (Coder-7B on one T4).
PP=2 passed but remains experimental. TP=2 and PP=2 cannot be combined on two GPUs.

Common settings: `max_model_len=2048`, eager execution, custom all-reduce disabled, `TRITON_ATTN`, xgrammar. Qwen2.5: `float16`, `gpu_memory_utilization=0.88`.
Gemma 3: `float32`, `gpu_memory_utilization=0.65`, server flag `--max-num-seqs 8`. No other context length, batch size or utilisation is claimed.

## Model revisions

| Model | Revision |
|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| `google/gemma-3-1b-it` | `dcc83ea841ab6100d6b47a070329e1ba4cf78752` |

## Older builds (historical, not repeated on `7rc1`)

| Build | What ran |
|---|---|
| 3 (withdrawn) | offline generation: Qwen2.5-0.5B (TP=1, TP=2, PP=2, two replicas), 3B and Coder-7B (TP=2, PP=2); server and structured output for 0.5B at TP=1 ([evidence](../evidence/kaggle/)) |
| 5 (superseded) | Qwen2.5-0.5B TP=1 server and five Enigma Playground jobs on 2026-12-03 ([record](BUILD5_EVIDENCE.md)) |

## `check_model()` is older than this table

`stokastisk.check_model()` inside the build 7 wheel reads a registry frozen at the build 3 runs. It answers `UNKNOWN_REQUIRES_EVIDENCE` for Gemma 3 and
reports only the older modes and evidence for Qwen2.5. That answer means "not in the embedded registry", not "inference is unsupported". This table is the
newer, external record. The wheel is not being changed for it.
