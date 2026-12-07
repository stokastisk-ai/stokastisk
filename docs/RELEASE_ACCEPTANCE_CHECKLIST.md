# Release acceptance checklist

For promoting any candidate wheel to a published build. Promotion is an owner decision; nothing here promotes automatically.
State on 2026-12-07 for candidate `0.1.0-7rc1`: rows 1-19 pass; published as build 7, whose bytes differ from the tested `7rc1` only in `WHEEL` and `RECORD`. "Build 3" results are historical and are not inherited by a changed attention kernel.

| # | Criterion | 7rc1 | Evidence |
|---:|---|---|---|
| 1 | Candidate wheel generation is reproducible from published build 5 | PASS | `tests/test_candidate_sm75_shmem.py`; rebuilt bit-identical on CPU and on Kaggle |
| 2 | Artifact hashes recorded (wheel, content digest, patched member) | PASS | [candidate/README.md](../candidate/README.md) |
| 3 | Dependency compatibility: pins unchanged, no new `pip check` conflict | PASS, with the `pydantic-settings` 2.16.3 → 2.16.2 downgrade open | [CANDIDATE_7RC1_EVIDENCE.md](CANDIDATE_7RC1_EVIDENCE.md) |
| 4 | SM75 attention numerics against a reference, on a T4 | PASS (9 cases) | same |
| 5 | Compiled shared memory within 65,536 bytes on the T4 | PASS | same |
| 6 | NCCL across two distinct GPUs | PASS | same |
| 7 | Gemma 3 1B IT TP=1, TP=2, PP=2: offline, serving, benchmark | PASS (FP32) | same |
| 8 | Qwen2.5-0.5B-Instruct regression | PASS (TP=1, TP=2, PP=2; FP16) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 9 | Qwen2.5-3B-Instruct regression | PASS (TP=1, TP=2, PP=2; FP16) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 10 | Qwen2.5-Coder-7B-Instruct regression | PASS (TP=2, PP=2; TP=1 does not fit one T4) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 11 | Structured output | PASS (all 8 Qwen cases) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 12 | OpenAI-compatible serving | PASS (Gemma 3 and Qwen2.5) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 13 | Streaming | PASS (Gemma 3 and Qwen2.5) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 14 | Telemetry to Enigma | PASS | same |
| 15 | Graceful shutdown | PASS | same |
| 16 | GPU memory released | PASS | same |
| 17 | Installation introduces no dependency conflict | PASS (8 pre-existing Kaggle conflicts remain) | same |
| 18 | Enigma Playground in TP=1 | PASS (2 verified jobs in 06, 7 in 07) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 19 | Independent live health check | PASS (TP=1, TP=2, PP=2) | [2026-12-06 reruns](CANDIDATE_7RC1_EVIDENCE.md#2026-12-06-reruns-all-executed-layouts-pass) |
| 20 | Owner approves a new build tag, `RELEASE.json`, upload and index | PASS: published as build 7 on the owner's instruction (2026-12-08) | [../VERSION_POLICY.md](../VERSION_POLICY.md) |

Rules: a CPU test, a compilation or a mock never satisfies a GPU row.
Published files are never overwritten; the project version stays 0.1.0.
