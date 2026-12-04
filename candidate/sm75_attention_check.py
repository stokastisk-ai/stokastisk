#!/usr/bin/env python3.13
"""Checks of the unified-attention kernel for the SM75 candidate. Three modes, three DIFFERENT kinds of evidence:

    --mode gpu                          on a real GPU with the installed engine (stock build 5 or the candidate): output against an
                                        independent PyTorch reference, and the shared memory the compiled kernel actually reports.
    --mode compile  --tree <wheel dir>  no GPU: Triton compiles the kernel for sm_75 and reports its shared memory. Not an execution.
    --mode interpret --tree <wheel dir> no GPU: Triton's interpreter runs the kernel on the CPU against the same reference. Checks the
                                        attention arithmetic and masking of the chosen tiles; says nothing about GPU execution.

``--tree`` is a directory holding the extracted ``vllm/`` package of the wheel under test; the vLLM package itself is not imported (small
stand-ins for platform, logging and environment modules are installed). One JSON report on stdout and in ``--out``."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import types
from enum import IntEnum
from pathlib import Path

BLOCK_SIZE, SEGMENTS, SEQ_THRESHOLD_3D = 16, 16, 8
SHARED_LIMIT_SM75 = 65536

# name, head size, query heads, KV heads, window_size[0] (-1 = global), dtype, [(context tokens, query tokens)]
PREFILL = [(0, 37), (600, 21), (0, 1), (0, 16), (31, 33)]
DECODE = [(0, 1), (14, 1), (31, 1), (32, 1), (600, 1)]
CASES = [
    ("gemma3-1b local prefill fp32", 256, 4, 1, 511, "float32", PREFILL),
    ("gemma3-1b local decode fp32", 256, 4, 1, 511, "float32", DECODE),
    ("gemma3-1b global prefill fp32", 256, 4, 1, -1, "float32", PREFILL),
    ("gemma3-1b global decode fp32", 256, 4, 1, -1, "float32", DECODE),
    ("window-1024 head256 decode fp32", 256, 8, 4, 1023, "float32", [(0, 1), (1100, 1), (33, 1)]),
    ("head256 prefill fp16", 256, 4, 1, 511, "float16", PREFILL),
    ("head128 gqa prefill fp32", 128, 8, 2, -1, "float32", PREFILL),
    ("head64 gqa prefill fp32 (Qwen2.5-0.5B shape)", 64, 14, 2, -1, "float32", PREFILL),
    ("head64 gqa decode fp32 (Qwen2.5-0.5B shape)", 64, 14, 2, -1, "float32", DECODE),
]
TOLERANCE = {"float32": 2e-4, "float16": 8e-3}          # max absolute error of the attention output (inputs are standard normal)


def install_stand_ins(tree: Path, capability: tuple[int, int]) -> None:
    import torch
    import triton

    def module(name: str, path: Path | None = None, **attrs):
        m = types.ModuleType(name)
        if path is not None:
            m.__path__ = [str(path)]
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Platform:
        cap = capability

        def is_cuda(self):
            return True

        def is_xpu(self):
            return False

        def is_device_capability(self, c, device_id=0):
            return self.cap == (c if isinstance(c, tuple) else divmod(c, 10))

        def has_device_capability(self, c, device_id=0):
            return self.cap >= (c if isinstance(c, tuple) else divmod(c, 10))

        def is_device_capability_family(self, c, device_id=0):
            return self.cap[0] == c // 10

        def fp8_dtype(self):
            return torch.float8_e4m3fn

    class KVQuantMode(IntEnum):
        NONE = 0
        FP8_PER_TENSOR = 1
        INT8_PER_TOKEN_HEAD = 2
        FP8_PER_TOKEN_HEAD = 3
        INT4_PER_TOKEN_HEAD = 4
        NVFP4 = 5

    import logging
    root = tree / "vllm"
    module("vllm", root)
    module("vllm.envs", VLLM_BATCH_INVARIANT=False, VLLM_TRITON_ATTN_USE_TD=None)
    module("vllm.logger", init_logger=logging.getLogger)
    module("vllm.platforms", current_platform=Platform())
    module("vllm.triton_utils", triton=triton, tl=triton.language, HAS_TRITON=True)
    module("vllm.v1", root / "v1")
    module("vllm.v1.attention", root / "v1" / "attention")
    module("vllm.v1.attention.ops", root / "v1" / "attention" / "ops")
    module("vllm.v1.kv_cache_interface", KVQuantMode=KVQuantMode)


def fix_interpreter_index() -> None:
    """Triton 3.6.0's interpreter calls int() on one-element arrays of shape (1,), which newer NumPy rejects. Interpreter mode only."""
    from triton.runtime import interpreter
    original = interpreter._patch_lang_tensor

    def patched(tensor, scope):
        original(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()))

    interpreter._patch_lang_tensor = patched


def fake_sm75_driver() -> None:
    """Let Triton's compiler (not its runtime) target sm_75 on a machine without that GPU."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compiler
    from triton.runtime import driver

    class Driver:
        def get_current_target(self):
            return GPUTarget("cuda", 75, 32)

        def get_current_device(self):
            return 0

        def get_current_stream(self, device=None):
            return 0

        def get_active_torch_device(self):
            import torch
            return torch.device("cpu")

    driver.set_active(Driver()) if hasattr(driver, "set_active") else setattr(driver, "_active", Driver())
    compiler.CompiledKernel._init_handles = lambda self: None


class Recorder:
    """Wraps a Triton kernel object to keep the TILE_SIZE it was launched with and, when compiled, the shared memory it reports."""

    def __init__(self, name, kernel, log, warmup_only):
        self.name, self.kernel, self.log, self.warmup_only = name, kernel, log, warmup_only

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            row = {"kernel": self.name, "tile_size": kwargs.get("TILE_SIZE"), "block_m": kwargs.get("BLOCK_M"), "shared_bytes": None}
            self.log.append(row)
            if self.warmup_only:
                compiled = self.kernel.run(*args, grid=grid, warmup=True, **kwargs)
            else:
                compiled = self.kernel[grid](*args, **kwargs)
            meta = getattr(compiled, "metadata", None)
            if meta is not None:
                row["shared_bytes"] = int(meta.shared)
        return launch


def make_case(head, hq, hk, window, dtype, seqs, device):
    import torch
    g = torch.Generator().manual_seed(1234)
    dt = getattr(torch, dtype)
    blocks = [(c + q + BLOCK_SIZE - 1) // BLOCK_SIZE for c, q in seqs]
    total = sum(blocks)
    order = torch.randperm(total, generator=g)
    table = torch.zeros((len(seqs), max(blocks)), dtype=torch.int32)
    at = 0
    for i, n in enumerate(blocks):
        table[i, :n] = order[at:at + n].to(torch.int32)
        at += n
    n_q = sum(q for _, q in seqs)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32).to(dt)          # noqa: E731
    t = {"q": rnd(n_q, hq, head), "k": rnd(total, BLOCK_SIZE, hk, head), "v": rnd(total, BLOCK_SIZE, hk, head),
         "out": torch.full((n_q, hq, head), float("nan"), dtype=dt), "table": table,
         "cu": torch.tensor([0] + [sum(q for _, q in seqs[:i + 1]) for i in range(len(seqs))], dtype=torch.int32),
         "used": torch.tensor([c + q for c, q in seqs], dtype=torch.int32), "scale": head ** -0.5, "window": window}
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in t.items()}


def reference(t, seqs):
    """Plain PyTorch softmax attention over the block table, on the CPU in float32: causal, optionally the last window+1 tokens only."""
    import torch
    q, k, v = (t[x].float().cpu() for x in ("q", "k", "v"))
    table = t["table"].cpu()
    out = torch.empty_like(q)
    per_kv = q.shape[1] // k.shape[2]
    start = 0
    for i, (ctx, qlen) in enumerate(seqs):
        n = ctx + qlen
        idx = table[i, :(n + BLOCK_SIZE - 1) // BLOCK_SIZE].long()
        keys, vals = k[idx].flatten(0, 1)[:n], v[idx].flatten(0, 1)[:n]               # [n, kv heads, head]
        keys = keys.repeat_interleave(per_kv, dim=1)
        vals = vals.repeat_interleave(per_kv, dim=1)
        score = torch.einsum("qhd,khd->hqk", q[start:start + qlen], keys) * t["scale"]
        qpos = torch.arange(ctx, n)[:, None]
        kpos = torch.arange(n)[None, :]
        allowed = kpos <= qpos
        if t["window"] >= 0:
            allowed &= qpos - kpos <= t["window"]
        weights = torch.softmax(score.masked_fill(~allowed[None], float("-inf")), dim=-1)
        out[start:start + qlen] = torch.einsum("hqk,khd->qhd", weights, vals)
        start += qlen
    return out


def run_case(ops, case, mode, device, log):
    import torch
    name, head, hq, hk, window, dtype, seqs = case
    t = make_case(head, hq, hk, window, dtype, seqs, device)
    n = len(seqs)
    max_q = max(q for _, q in seqs)
    ones = torch.ones((n, hk), dtype=torch.float32, device=device)
    kw = {}
    if max_q == 1:                                              # the decode (3D, segmented softmax) path
        kw = {"seq_threshold_3D": SEQ_THRESHOLD_3D, "num_par_softmax_segments": SEGMENTS,
              "softmax_segm_output": torch.empty((SEQ_THRESHOLD_3D, hq, SEGMENTS, head), dtype=torch.float32, device=device),
              "softmax_segm_max": torch.empty((SEQ_THRESHOLD_3D, hq, SEGMENTS), dtype=torch.float32, device=device),
              "softmax_segm_expsum": torch.empty((SEQ_THRESHOLD_3D, hq, SEGMENTS), dtype=torch.float32, device=device)}
    first = len(log)
    row = {"case": name, "head_size": head, "query_heads": hq, "kv_heads": hk, "window_size": window, "dtype": dtype,
           "path": "decode-3d" if kw else "prefill-2d"}
    try:
        ops.unified_attention(q=t["q"], k=t["k"], v=t["v"], out=t["out"], cu_seqlens_q=t["cu"], max_seqlen_q=max_q, seqused_k=t["used"],
                              max_seqlen_k=max(c + q for c, q in seqs), softmax_scale=t["scale"], causal=True, window_size=(window, 0 if window >= 0 else -1),
                              block_table=t["table"], softcap=0.0, q_descale=None, k_descale=ones, v_descale=ones, **kw)
        if mode == "gpu":
            torch.cuda.synchronize()
        if mode != "compile":
            got, want = t["out"].float().cpu(), reference(t, seqs)
            finite = bool(torch.isfinite(got).all())
            err = float((got - want).abs().max()) if finite else None
            row.update(finite=finite, max_abs_error=err, tolerance=TOLERANCE[dtype])
            row["status"] = "PASS" if finite and err <= TOLERANCE[dtype] else "FAIL"
        else:
            row["status"] = "COMPILED"
    except Exception as e:                                       # noqa: BLE001 - the engine's own message is the evidence
        row.update(status="ERROR", error=f"{type(e).__name__}: {str(e)[:300]}")
        if mode != "gpu":
            traceback.print_exc()
    row["kernels"] = log[first:]
    if mode == "compile" and row["status"] == "COMPILED":
        worst = max((k["shared_bytes"] or 0) for k in row["kernels"])
        row.update(max_shared_bytes=worst, status="FITS_SM75" if worst <= SHARED_LIMIT_SM75 else "EXCEEDS_SM75")
    return row


def run(mode: str, tree: str | None = None, capability: tuple[int, int] = (7, 5), select: list[str] | None = None) -> dict:
    if mode == "interpret":
        os.environ["TRITON_INTERPRET"] = "1"
    if mode != "gpu":
        if not tree:
            raise SystemExit("--tree is required without a GPU")
        install_stand_ins(Path(tree), capability)
        if mode == "compile":
            fake_sm75_driver()
        else:
            fix_interpreter_index()
    import importlib
    import torch
    import triton
    ops = importlib.import_module("vllm.v1.attention.ops.triton_unified_attention")
    device = "cuda" if mode == "gpu" else "cpu"
    log: list[dict] = []
    ops.kernel_unified_attention = Recorder("unified_attention", ops.kernel_unified_attention, log, mode == "compile")
    ops.reduce_segments = Recorder("reduce_segments", ops.reduce_segments, log, mode == "compile")
    report = {"mode": mode, "torch": torch.__version__, "triton": triton.__version__, "ops_file": ops.__file__,
              "patched": hasattr(ops, "_sm75_shared_memory_tile_size"),
              "evidence": {"gpu": "executed on this GPU", "compile": "compiled for sm_75, NOT executed",
                           "interpret": "Triton interpreter on CPU, NOT GPU execution"}[mode]}
    if mode == "gpu":
        p = torch.cuda.get_device_properties(0)
        report["device"] = {"name": p.name, "capability": f"{p.major}.{p.minor}",
                            "shared_memory_limit": int(triton.runtime.driver.active.utils.get_device_properties(0)["max_shared_mem"])}
    else:
        report["assumed_capability"] = f"{capability[0]}.{capability[1]}"
    report["cases"] = [run_case(ops, c, mode, device, log) for c in CASES if not select or c[0] in select]
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=("gpu", "compile", "interpret"))
    ap.add_argument("--tree")
    ap.add_argument("--capability", default="7.5", help="assumed compute capability without a GPU")
    ap.add_argument("--case", action="append", help="run only this case (repeatable)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    report = run(a.mode, a.tree, tuple(int(x) for x in a.capability.split(".")), a.case)
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if all(c["status"] in ("PASS", "FITS_SM75") for c in report["cases"]) else 1


if __name__ == "__main__":
    sys.exit(main())
