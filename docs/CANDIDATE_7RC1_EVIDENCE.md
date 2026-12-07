# Experimental candidate `0.1.0-7rc1`: Kaggle 2×T4 evidence, 2026-12-04

**Status (2026-12-08): published as wheel build 7**, which differs from this candidate only in `WHEEL` and `RECORD`. `7rc1` itself was never published; the results below are its results.

Source of every number here: the redacted record [`evidence/candidate-7rc1/2026-12-04-acceptance.json`](../evidence/candidate-7rc1/2026-12-04-acceptance.json),
produced by `scripts/audit/inspect_kaggle_evidence.py` from the owner's evidence archive of attempt `20261204T180648Z-2b821454`
(270,049 bytes, 67 files plus manifest, all verified; SHA-256 `36a2895045306d0ba510eb24167dc7326d032ff87c984155004516943c989271`).
The raw archive and executed notebook are not published.

## What ran

| Item | Value |
|---|---|
| Platform | Kaggle, Python 3.13, 2 × Tesla T4 (compute capability 7.5, driver 580.178.04), CUDA 13.0 |
| Packages | PyTorch 2.11.0+cu130, Triton 3.6.0, Transformers 5.20.2, NCCL 2.28.9 |
| Wheel | `0.1.0-7rc1`, SHA-256 `b07bb7adaff26b7f4c5e9a72d78a03aa15acc19959cb1f432835fb8d6146fc1b`, rebuilt in-session from published build 5 by `candidate/sm75_shmem_candidate.py` at `4257b99cfdd04ba9c9387a23acd693533b1d30ea` |
| Model | `google/gemma-3-1b-it` at `dcc83ea841ab6100d6b47a070329e1ba4cf78752`, 999,885,952 parameters, BF16 checkpoint, **executed in FP32**, unquantized |
| Engine | `TRITON_ATTN`, eager, `max_model_len` 2048, `gpu_memory_utilization` 0.65, at most 8 concurrent sequences |

## Results

| Check | Result |
|---|---|
| Nine GPU attention-kernel cases against an independent PyTorch reference, all within 65,536 bytes of shared memory | PASS |
| NCCL all-reduce across two distinct GPUs (transport: shared memory, not peer-to-peer) | PASS |
| TP=1/PP=1: offline, serving, benchmark, shutdown | PASS |
| TP=2/PP=1: offline (26 layers on each rank), serving, benchmark, shutdown | PASS |
| TP=1/PP=2: offline (layers 0–12 and 13–25), serving, benchmark, shutdown | PASS |
| TP=2 with PP=2 | BLOCKED: needs 4 GPUs (the SDK also refuses TP×PP above 2) |
| FP16 request | BLOCKED: vLLM refuses `float16` for `gemma3_text` ("Numerical instability") |
| Enigma/Firebase: registration, runtime scope, heartbeats, telemetry acknowledgement, connector shutdown | PASS |
| Enigma Playground, TP=2 and PP=2: two verified browser jobs each | PASS |
| Enigma Playground, TP=1 | NOT_TESTED (no prompt was submitted) |
| Separate live health check | NOT_TESTED |
| Engine exit code 0; process group, port and GPU memory released | PASS |
| Qwen2.5 end-to-end regression on the candidate | NOT_TESTED |
| Structured output, streaming API features beyond the Playground and benchmark on the candidate | NOT_TESTED |

`pip check` reported the same eight Kaggle-image conflicts before and after installation: none was introduced, and the Kaggle
environment is **not** conflict-free. Installing build 5 downgraded `pydantic-settings` 2.16.3 → 2.16.2 (the wheel pins it; 2.16.3 is a
security release), which was acknowledged for this disposable session only.

## Shared memory, compiled and launched on the T4

| Kernel case (FP32 unless said) | tile | shared bytes |
|---|---:|---:|
| Gemma 3 global prefill, head 256 (the patched path; build 5 needs 81,920) | 16 | 49,152 |
| Gemma 3 global decode | 16 | 49,152 |
| Gemma 3 sliding-window prefill (unchanged) | 32 | 51,200 |
| Gemma 3 sliding-window decode (unchanged) | 16 | 33,792 |
| Window 1024, head 256, decode | 32 | 51,200 |
| Head 256, FP16 prefill | 32 | 49,152 |
| Head 128, FP32 prefill | 32 | 40,960 |
| Head 64, FP32 prefill / decode (Qwen2.5-0.5B shape) | 32 / 16 | 20,480 / 12,288 |

Maximum absolute error against the reference: below 2×10⁻⁶ for FP32 cases (tolerance 2×10⁻⁴) and about 1.1×10⁻³ for the FP16 case
(tolerance 8×10⁻³). The patch changes one Python source file and applies only when all of these hold: CUDA capability exactly 7.5,
4-byte elements, no KV quantization, padded head size 256, no sliding window. No native binary was rebuilt.

## Benchmark

| Metric | TP=1/PP=1 | TP=2/PP=1 | TP=1/PP=2 |
|---|---:|---:|---:|
| Cold start, s (one sample) | 48.0 | 68.0 | 62.0 |
| TTFT p50, ms | 78.2 | 78.8 | 66.0 |
| End-to-end p50, ms | 2105.5 | 3699.8 | 1950.4 |
| Server inter-token latency, mean ms | 37.26 | 66.28 | 34.48 |
| Output tokens/s per request, p50 | 27.0 | 15.0 | 29.4 |
| 4 concurrent requests, aggregate output tokens/s | 90.4 | 50.4 | 95.6 |
| Aggregate tokens/s per GPU used | 90.4 | 25.2 | 47.8 |
| Weights loaded per GPU, GiB (vLLM log) | 3.86 | 2.01 | 2.52 |
| KV-cache memory available, GiB (vLLM log) | 5.35 | 7.30 | 6.72 |
| Peak GPU memory used, MiB | 9771 | 9885 / 9885 | 9803 / 9865 |

### Definition

Four fixed prompts, two rounds sent one at a time (8 measured requests) after 2 warm-up requests, `max_tokens` 64, temperature 0
(mean 56 completion tokens in every mode), then **one** wave of 4 concurrent requests. Percentiles use linear interpolation and were
recomputed from the raw per-request rows. The same model revision, dtype, backend and engine limits were used in all modes, in one
session, in the order TP=1, TP=2, PP=2.

### Limitations

One session, one pair of GPUs, eight sequential requests and a single concurrent wave: no confidence intervals, no statistical
comparison. Prompts are about 20 tokens and outputs at most 64. Cold start is a single measurement and later modes may benefit from a
warm file cache. Long contexts, larger batches, FP16 and other models were not measured. **None of this generalises to other models.**

### Reading the numbers

Measured facts:

* PP=2 had the highest sequential and concurrent throughput in this run, by about 9 % and 6 % over TP=1.
* TP=1 delivered about twice PP=2's aggregate throughput per GPU used; the second GPU stayed at 0 MiB used.
* TP=2 was the slowest: about 1.8× TP=1's inter-token latency.
* NCCL used the shared-memory transport (`SHM/direct`), so inter-GPU traffic crossed host memory over PCIe.
* The driver reported software power capping at times on the TP=1 GPU and on one PP=2 GPU, not during TP=2.

Hypotheses, not isolated by any experiment here:

* TP=2 exchanges data between ranks in every one of the 26 layers. With a 1B model the compute saved by halving each layer is probably
  smaller than that communication cost over the host path.
* PP=2 exchanges data only at the stage boundary and token return. Its small advantage may come from splitting heat and power between
  two boards, or from differences in vLLM's multi-process executor and scheduling; a single request cannot run both stages on the same
  token at once, so no general speed-up should be expected.

### Memory

Peak memory is close to the configured limit (0.65 × 15,360 MiB ≈ 9,984 MiB) in every mode because vLLM reserves the KV cache up front.
It is **not** the size of the model: the weights take 3.86 GiB on one GPU in FP32. The checkpoint stores BF16; FP32 represents every BF16
value exactly at twice the size. That says nothing about FP16, which has a narrower exponent range and which this engine refuses for
Gemma 3. TP=2 with PP=2 needs 2 × 2 = 4 GPUs.

## 2026-12-05 and 2026-12-06 runs

Owner's Kaggle 2×T4 runs of the first versions of notebooks 05-07 (connector `551518d`). Archives and executed notebooks are not committed.

| Run | Result | Evidence SHA-256 |
|---|---|---|
| 05, Qwen2.5 FP16 | NCCL PASS. 0.5B TP=1 PASS. Six TP=2 / PP=2 cases (0.5B, 3B, Coder-7B) recorded FAIL on serving; streaming, structured output and shutdown PASS in all seven | `9f3b3617b65620b8192e73675c26b33bc5ad61b19eb607d5631e2aaf7042251f` |
| 06, Gemma 3 TP=1 | Offline, serving, benchmark, shutdown PASS; Playground PASS (2 verified jobs); independent live health PASS | `af2fe4167f49e325341a9f417592b52bafc46d74e799459003f95196b7a1ecbc` |
| 07, Gemma 3 PP=2 (owner-edited copy) | Offline proof PASS; serving recorded FAIL; shutdown PASS; Playground not reached | no archive |

**Cause of the serving FAILs:** the connector required a rank assignment log line from every worker, but vLLM 0.25.1 logs it for rank 0 only.
[enigma#16](https://github.com/stokastisk-ai/enigma/pull/16) fixes the check. Replayed on the seven 05 server logs it finds the requested layout in each,
but a replay is not a run: those cases stay FAIL until the rewritten notebook 05 passes on a T4.

## 2026-12-06 reruns: all executed layouts pass

Owner's Kaggle 2×T4 runs of the stepped notebooks 05-07 (connector `2b94aff33a2746e3c4b3000c28c53ff7125b4928`, candidate wheel
`b07bb7adaff26b7f…`). Times are UTC. The executed code cells are the generated ones, unedited. Every archive manifest verified and no secret pattern was found.
Redacted records are in [`evidence/candidate-7rc1/`](../evidence/candidate-7rc1/); archives and executed notebooks are not committed.

| Run | Attempt | Result | Evidence ZIP SHA-256 |
|---|---|---|---|
| [05, Qwen2.5 FP16](../evidence/candidate-7rc1/2026-12-06-qwen25-regression.json) | `20261206T221221Z-5e21a5be` | 8 of 8 executed cases PASS (serving, streaming, structured output, shutdown); Coder-7B TP=1 BLOCKED by memory | `0340bc29f5df23c9b59dbbb903f7313ba52265b4cb6584ecc36d6377a062a868` |
| [06, Gemma 3 FP32 acceptance](../evidence/candidate-7rc1/2026-12-06-live-acceptance.json) | `20261206T224305Z-e50a5ffe` | TP=1, TP=2, PP=2 PASS offline, serving, benchmark, shutdown; Playground 6 of 6 jobs verified (2 per layout); independent live health PASS per layout | `57092e1fa8cd19390e7737fc7f6546b5357bf2dc6d9ba7776192fd47a30ae2ff` |
| [07, Gemma 3 FP32 interactive](../evidence/candidate-7rc1/2026-12-06-interactive.json) | `20261206T234135Z-5998bd38` | the same layouts PASS; Playground 17 of 17 jobs verified (7, 6, 4); independent live health PASS per layout | `35a89eeb4168534bf22c442b9532678d447ae6f445ce10c143653928d23243da` |

TP=2 with PP=2 stays BLOCKED (needs 4 GPUs). This closes the open rows of the 2026-12-05 runs: with the corrected rank check, the serving
workers show the requested layout on their assigned GPUs.

### Qwen2.5 on 7rc1

One streamed request per case, so these are smoke timings, not a benchmark.

| Model | TP=1 tokens/s | TP=2 tokens/s | PP=2 tokens/s |
|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 37.2 | 12.0 | 34.9 |
| Qwen2.5-3B-Instruct | 26.1 | 11.4 | 27.3 |
| Qwen2.5-Coder-7B-Instruct | does not fit | 13.5 | 15.1 |

### Gemma 3 1B IT benchmark, two more sessions

Same definition as the 2026-12-04 benchmark above. Values are 06 / 07.

| Metric | TP=1 | TP=2 | PP=2 |
|---|---:|---:|---:|
| Cold start, s | 52 / 50 | 70 / 68 | 66 / 64 |
| TTFT p50, ms | 84.8 / 76.9 | 79.7 / 83.2 | 69.1 / 65.0 |
| Output tokens/s per request, p50 | 24.7 / 26.8 | 14.2 / 14.7 | 27.3 / 29.1 |
| 4 concurrent, aggregate tokens/s | 81.5 / 90.8 | 48.3 / 49.9 | 88.9 / 99.7 |

### Observed in these runs

* Stopping the TP=2 server logs one `EngineDeadError` traceback from vLLM after the shutdown signal (06 and 07). The engine exited with code 0
  and the port and GPU memory were released.
* A Playground reply that reaches *Max new tokens* (default 256) is stored as completed; the console does not mark it as cut off.
