# Release acceptance checklist

For promoting any candidate wheel to a published build. Promotion is an owner decision; nothing here promotes automatically.
State on 2026-12-06 for candidate `0.1.0-7rc1`. "Build 3" results are historical and are not inherited by a changed attention kernel.

| # | Criterion | 7rc1 | Evidence |
|---:|---|---|---|
| 1 | Candidate wheel generation is reproducible from published build 5 | PASS | `tests/test_candidate_sm75_shmem.py`; rebuilt bit-identical on CPU and on Kaggle |
| 2 | Artifact hashes recorded (wheel, content digest, patched member) | PASS | [candidate/README.md](../candidate/README.md) |
| 3 | Dependency compatibility: pins unchanged, no new `pip check` conflict | PASS, with the `pydantic-settings` 2.16.3 → 2.16.2 downgrade open | [CANDIDATE_7RC1_EVIDENCE.md](CANDIDATE_7RC1_EVIDENCE.md) |
| 4 | SM75 attention numerics against a reference, on a T4 | PASS (9 cases) | same |
| 5 | Compiled shared memory within 65,536 bytes on the T4 | PASS | same |
| 6 | NCCL across two distinct GPUs | PASS | same |
| 7 | Gemma 3 1B IT TP=1, TP=2, PP=2: offline, serving, benchmark | PASS (FP32) | same |
| 8 | Qwen2.5-0.5B-Instruct regression | TP=1 PASS; TP=2, PP=2 recorded FAIL (rank checker defect, rerun needed) | [2026-12-05 runs](CANDIDATE_7RC1_EVIDENCE.md#2026-12-05-and-2026-12-06-runs) |
| 9 | Qwen2.5-3B-Instruct regression | TP=2, PP=2 recorded FAIL (same defect, rerun needed) | [notebook 05](../notebooks/05_stokastisk_candidate_qwen25_regression_t4.ipynb) |
| 10 | Qwen2.5-Coder-7B-Instruct regression | TP=2, PP=2 recorded FAIL (same defect, rerun needed) | notebook 05 |
| 11 | Structured output | PASS (all 7 Qwen cases) | [2026-12-05 runs](CANDIDATE_7RC1_EVIDENCE.md#2026-12-05-and-2026-12-06-runs) |
| 12 | OpenAI-compatible serving | PASS for Gemma 3 (benchmark requests) | [CANDIDATE_7RC1_EVIDENCE.md](CANDIDATE_7RC1_EVIDENCE.md) |
| 13 | Streaming | PASS for Gemma 3 (TTFT and per-chunk timing measured) | same |
| 14 | Telemetry to Enigma | PASS | same |
| 15 | Graceful shutdown | PASS | same |
| 16 | GPU memory released | PASS | same |
| 17 | Installation introduces no dependency conflict | PASS (8 pre-existing Kaggle conflicts remain) | same |
| 18 | Enigma Playground in TP=1 | PASS (2 verified jobs) | [2026-12-05 runs](CANDIDATE_7RC1_EVIDENCE.md#2026-12-05-and-2026-12-06-runs) |
| 19 | Independent live health check | PASS (TP=1) | [2026-12-05 runs](CANDIDATE_7RC1_EVIDENCE.md#2026-12-05-and-2026-12-06-runs) |
| 20 | Owner approves a new build tag, `RELEASE.json`, upload and index | NOT_STARTED | [../VERSION_POLICY.md](../VERSION_POLICY.md) |

Rules: a CPU test, a compilation or a mock never satisfies a GPU row. Build 5 and its install command are not changed by a candidate.
Published files are never overwritten; the project version stays 0.1.0.
