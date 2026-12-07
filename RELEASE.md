# Release — Stokastisk 0.1.0

Project version **0.1.0** (locked — [VERSION_POLICY.md](VERSION_POLICY.md)); git tag / GitHub release `v0.1.0` is unchanged. The PEP 427 **build tag** is independent of the version: build 7 is the current recommended release. Machine-readable identities: [RELEASE.json](RELEASE.json).

| Build | File | Size | SHA256 | Role |
|---|---|---|---|---|
| **7** | `stokastisk-0.1.0-7-cp313-cp313-linux_x86_64.whl` (Hugging Face `wheels/` and release asset) | 38,057,907 | `2c3b0af1c2e8d726f91cde9d2684b6732772bb20a23b938e3e259b0e3f1964f4` | current |
| — | `vllm-0.25.1-cp38-abi3-linux_x86_64.whl` (byte-pinned **build input**, release asset, not for end users) | 38,067,501 | `cc3bcafb6516791990ca302073ae153a08465d3df1e460d666e3ec09b4e98f5e` | build input |

Install (build 7, pinned by URL and SHA256, PyPI as the only index): see [INSTALL.md](INSTALL.md). The PEP 503 index (`https://stokastisk-ai.github.io/stokastisk/simple/`) lists build 7 only.

## Build 7
Build 7 is build 5 plus one hash-guarded change to `vllm/v1/attention/ops/triton_unified_attention.py` (a 16-token K/V tile for global FP32 attention with padded head size 256 on compute capability 7.5), applied by `scripts/release/build_sm75_wheel.py`. 2,579 of 2,582 members are byte-identical to build 5, including all native binaries and every dependency pin; the others are that file, `WHEEL` and `RECORD`. Audit: `evidence/release/build-7/`.

| Class | What | State |
|---|---|---|
| Tested equivalent | `0.1.0-7rc1`, which differs from build 7 only in the build tag and file manifest, ran on Kaggle 2 × T4 on 2026-12-06: Qwen2.5-0.5B and 3B in TP=1, TP=2/PP=1 and TP=1/PP=2, Qwen2.5-Coder-7B in TP=2/PP=1 and TP=1/PP=2 (FP16), and Gemma 3 1B IT (FP32) in all three layouts, with the OpenAI-compatible server, streaming, structured output (Qwen) and clean shutdown | **Kaggle-tested** ([evidence](docs/CANDIDATE_7RC1_EVIDENCE.md)) |
| **Build 7** | independent wheel audit, reproducible build, member delta | **verified on CPU**. **Build 7's own bytes were not run on Kaggle.** |

Build 5 is withdrawn as an install target, although its file is still downloadable from Hugging Face until it is retired. It remains the build input of build 7, fetched from a pinned Hugging Face revision recorded in `RELEASE.json`.

## History: what builds 4 and 5 changed (and what they did not)
**Build 5** differs from build 4 in three wheel members: `stokastisk/serving.py`, `WHEEL` and `RECORD`. In `serving.py` only string constants changed: the `MissingDependencyError` remedy for missing server packages now says to reinstall with the pinned command in `INSTALL.md` instead of naming the removed bundle installer (the audit proves the AST is identical once strings are blanked). 2,579 of 2,582 members are byte-identical to build 4, including all 2,517 `vllm/**` files, all 6 native binaries, `METADATA` and every dependency pin; no CUDA binary was rebuilt.

**Build 4** (withdrawn) had corrected the compatibility **reporting** shipped in the SDK: `stokastisk.compat` now records the Kaggle evidence that existed (OpenAI server, streaming, metrics, structured output, chat and generation) and `check_model()` answers per exact model id (`MODEL_EVIDENCE`) instead of per architecture; the `stokastisk.serving` docstring no longer says server verification is pending. Everything that executes inference is untouched: of 2,582 wheel members, 2,577 are byte-identical to build 3 — all 2,517 `vllm/**` files, all 6 native binaries, every dependency pin. The five that differ are `stokastisk/compat.py`, `stokastisk/serving.py` (docstring only, identical AST) and `METADATA`, `WHEEL`, `RECORD`. Report: `scripts/audit/wheel_delta.py` (summary in [docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md)).

## Verification — three separate classes
| Class | What | State |
|---|---|---|
| **Build 3, Kaggle 2 × T4, notebook 15 acceptance** (2026-11-13, acceptance wheel `b31588c9…`) | installer 32/32 · static 79/79 · engine 44/44 · parallel 23/23 · server 21/21 · summary 15/15; one wheel SHA throughout, `TRITON_ATTN`, no Flash library, xgrammar native library mapped, graceful server shutdown, GPU memory released | **Kaggle-tested**; raw reports in `evidence/kaggle/` |
| The published build-3 wheel vs the acceptance wheel | identical except `METADATA`/`RECORD`: 2,580 of 2,582 members byte-identical | verified |
| **Build 3, end-user notebooks 16, 18, 19** (2026-11-13/14; Python 3.13.16, PyTorch 2.11.0+cu130, Triton 3.6.0) | the published install; Qwen2.5-0.5B (TP=1), Qwen2.5-3B (TP=2/PP=1 and TP=1/PP=2), Qwen2.5-Coder-7B-Instruct (TP=2/PP=1 and TP=1/PP=2), all `TRITON_ATTN`, FP16, `max_model_len` 2048; GPUs back to 14.46 of 14.56 GiB free after every engine | **Kaggle-tested**; executed notebooks in `evidence/kaggle/` |
| **Build 5** — CPU only | independent wheel audit (RECORD, Flash-free, natives = pinned vLLM), member delta vs build 4, reproducible rebuild, `check_model`/feature-matrix unit tests, documentation consistency tests | **verified on CPU** |
| **Build 5 on Kaggle** | — | **not run** (no further T4 verification was requested); its inference, server and native code is byte-identical to build 4, which was byte-identical to build 3 there, so build 3's Kaggle evidence is inherited for those paths |

Archived audit of build 5 (release manifest, 21-check verification, member-by-member delta against build 4, Flash scan, transform report): `evidence/release/build-5/`. It also records the verified publication (Hugging Face file re-downloaded and hashed, pip index, documentation site) and that GitHub Actions rebuilt the wheel from source with an identical SHA256.

**Builds 3 and 4 withdrawn.** Their files are no longer supported install targets (identities kept in `RELEASE.json` under `withdrawn_builds`). The Kaggle evidence recorded below was produced on build 3 and remains archived in `evidence/kaggle/`; the code paths that ran there were byte-identical in build 5.

## Known facts
TP=2/PP=1, TP=1/PP=2 and replicas are **slower** than TP=1 for a model that fits one T4 (PCIe host bridge, no NVLink). Kaggle resolves NCCL to its cu12 build 2.32.3; our binaries do not link it. Unsupported: bfloat16, Flash*, FP8/FP4, L4/SM89, Mistral-family models, OpenTelemetry exporters, direct `vllm.LLM`/`vllm serve`. Limits: [docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md).
