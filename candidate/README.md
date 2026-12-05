# Experimental candidate `0.1.0-7rc1`: SM75 FP32 head-256 attention

**Status: experimental; not published, not supported.** First run on 2×T4 on 2026-12-04: kernel check and Gemma 3 1B IT in TP=1, TP=2 and
PP=2 passed in FP32 ([evidence](../docs/CANDIDATE_7RC1_EVIDENCE.md)); Qwen regression is still open
([checklist](../docs/RELEASE_ACCEPTANCE_CHECKLIST.md)). Build 5 stays the only released artifact and is never modified.

## Failure it addresses

On a Tesla T4 (SM75), build 5 cannot start `google/gemma-3-1b-it` in float32:
`triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 81920, Hardware limit: 65536`
(Kaggle attempt `20261203T154047Z-0cab08cc`: TP=1/PP=1, TP=1/PP=2 and TP=2/PP=1 serving). Same failure class:
[vllm-project/vllm#36802](https://github.com/vllm-project/vllm/issues/36802); a contributor there proposed a 16-token tile.

## Measured with Triton 3.6.0 compiling for sm_75 (compile evidence; the T4 run confirmed 49152)

| Kernel shape (FP32 unless said) | build 5 | candidate |
|---|---|---|
| head 256, **global** prefill | **81920** (tile 32) | **49152** (tile 16) |
| head 256, sliding-window prefill | 51200 | 51200 (unchanged) |
| head 256, decode paths | 33792 - 51200 | unchanged |
| head 256 FP16, head 128, head 64 | within 65536 | unchanged |

Only global attention exceeds the limit, so the patch is narrower than a blanket head-256 rule: CUDA capability exactly 7.5, 4-byte
elements, no KV quantization, padded head size 256, no sliding window. The tile halves, so that prefill path runs twice as many tile
iterations; the speed cost is not yet measured. Head size 512 (Gemma 4 global layers) is not addressed.

Triton's CPU interpreter reproduces an independent PyTorch reference for both build 5 and the candidate on all nine shapes (maximum
absolute error about 2e-6 FP32, 1e-3 FP16). That checks masking and block-table arithmetic, **not** GPU execution.

## Use

```bash
python3.13 candidate/sm75_shmem_candidate.py <published build-5 wheel> <new directory> --report report.json
python3.13 candidate/sm75_attention_check.py --mode gpu --out attention-gpu.json          # on a T4, with the candidate installed
python3.13 candidate/sm75_attention_check.py --mode compile  --tree <extracted wheel>     # no GPU
python3.13 candidate/sm75_attention_check.py --mode interpret --tree <extracted wheel>    # no GPU
```

The builder is standard library only. It accepts only the exact published build 5, changes `vllm/v1/attention/ops/triton_unified_attention.py`
(hash-guarded before and after), `WHEEL` (`Build: 7rc1`) and `RECORD`, and refuses to overwrite. No native binary is rebuilt: the change
is Python source that Triton compiles at run time, so the ABI and every binary and dependency pin are build 5's. Build tag 6 belonged to a
discarded, never-published candidate and is not reused.

## Promotion criteria (all on real hardware; Qwen regression still open)

T4 attention check PASS with compiler-reported shared memory at or below 65536; Gemma 3 1B TP=1 generation; TP=2 and PP=2 proofs for any
claim about those modes; Qwen regression on the candidate. Promotion is an owner decision.
