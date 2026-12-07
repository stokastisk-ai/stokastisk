#!/usr/bin/env python3.13
"""Experimental candidate wheel 0.1.0-7rc1: build 5 with ONE vLLM source member changed (SM75 FP32 head-256 attention shared memory).

    python3.13 sm75_shmem_candidate.py <build-5 wheel> <output directory> [--report report.json]

Standard library only; no GPU, compiler or network. The input must be the exact published build 5 (size + SHA-256). The patch is a pair of
exact-text insertions into ``vllm/v1/attention/ops/triton_unified_attention.py`` guarded by the SHA-256 of that member before AND after.
Only that member, ``WHEEL`` (build tag) and ``RECORD`` differ; every native binary and every dependency pin is byte-identical. Build 5 is
never modified or overwritten. NOT a published or supported release: nothing about it is proven until it has run on a Tesla T4.

Why: on SM75 the unified-attention kernel keeps one Q tile and one K and one V tile in shared memory. For FP32, padded head size 256,
BLOCK_M=16 and a 32-token K/V tile that is (16 + 2*32) * 256 * 4 = 81920 bytes; the T4 allows 65536 (vllm-project/vllm#36802). A 16-token
tile needs 49152. Triton 3.6.0 compiled for sm_75 confirms both numbers, and shows that only GLOBAL attention exceeds the limit (the
sliding-window variants compile to 51200 bytes at tile 32). The cap therefore applies only to CUDA capability exactly 7.5, 4-byte elements,
no KV quantization, padded head size 256 and no sliding window: only launches that could not run before. Padded head size 512 and wider are
NOT addressed."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import zipfile
from pathlib import Path

BASE_NAME = "stokastisk-0.1.0-5-cp313-cp313-linux_x86_64.whl"
BASE_SIZE = 38057515
BASE_SHA256 = "fe80d7c36fa78cf8a26feb1e00bb5f1f006ca45a027450353603976320ae0b3e"
BUILD_TAG = "7rc1"                                       # 6 was used by a discarded, never-published candidate and is not reused
CANDIDATE_NAME = f"stokastisk-0.1.0-{BUILD_TAG}-cp313-cp313-linux_x86_64.whl"
MEMBER = "vllm/v1/attention/ops/triton_unified_attention.py"
DIST_INFO = "stokastisk-0.1.0.dist-info"
ORIGINAL_MEMBER_SHA256 = "a653bd1e1c200be4189804956f680bb462ca80e582b418d279b5afc6ff855311"
PATCHED_MEMBER_SHA256 = "b0dba9779077743376f47614806ae07cf48a4bda40a7bf48c95f2ea0d917c76c"

HELPER_ANCHOR = "def unified_attention(\n"
HELPER = '''def _sm75_shared_memory_tile_size(
    tile_size: int,
    head_size: int,
    element_size: int,
    block_m: int,
    kv_quant_mode: KVQuantMode,
    sliding_window: int,
) -> int:
    """Stokastisk SM75 patch: keep the Q, K and V tiles within 64 KiB.

    Applies only to CUDA compute capability 7.5 (Turing / T4), unquantized
    4-byte elements, a padded head size of 256 and global (no sliding window)
    attention, where a 32-token K/V tile needs 81920 bytes of shared memory.
    Sliding-window kernels compile within the limit and are left unchanged.
    """
    if kv_quant_mode != KVQuantMode.NONE or element_size != 4 or sliding_window > 0:
        return tile_size
    if triton.next_power_of_2(head_size) != 256:
        return tile_size
    if not (current_platform.is_cuda() and current_platform.is_device_capability(75)):
        return tile_size
    while tile_size > 16 and (block_m + 2 * tile_size) * 256 * element_size > 65536:
        tile_size //= 2
    return tile_size


'''

CALL_ANCHOR = "    if tuned_large_head:\n        TILE_SIZE_PREFILL = 128\n\n"
CALL = '''    # Stokastisk SM75 patch (global FP32 head-256 attention only).
    TILE_SIZE_PREFILL = _sm75_shared_memory_tile_size(
        TILE_SIZE_PREFILL, head_size, q.element_size(), BLOCK_M, kv_quant_mode, sliding_window_val
    )
    TILE_SIZE_DECODE = _sm75_shared_memory_tile_size(
        TILE_SIZE_DECODE, head_size, q.element_size(), BLOCK_M, kv_quant_mode, sliding_window_val
    )

'''


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patch_source(original: bytes) -> bytes:
    """The patched member. Refuses any input other than build 5's exact file and any output other than the reviewed one."""
    if sha256(original) != ORIGINAL_MEMBER_SHA256:
        raise ValueError(f"{MEMBER}: not the build-5 source (sha256 {sha256(original)})")
    text = original.decode("utf-8")
    for anchor in (HELPER_ANCHOR, CALL_ANCHOR):
        if text.count(anchor) != 1:
            raise ValueError(f"patch anchor found {text.count(anchor)} times: {anchor!r}")
    text = text.replace(HELPER_ANCHOR, HELPER + HELPER_ANCHOR).replace(CALL_ANCHOR, CALL_ANCHOR + CALL)
    patched = text.encode("utf-8")
    if sha256(patched) != PATCHED_MEMBER_SHA256:
        raise ValueError(f"{MEMBER}: patched output differs from the reviewed one (sha256 {sha256(patched)})")
    return patched


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def content_digest(wheel: str | Path) -> str:
    """Identity of a wheel's CONTENT (independent of the zlib version that compressed it): sha256 over sorted ``name sha256`` lines."""
    with zipfile.ZipFile(wheel) as z:
        lines = [f"{n} {sha256(z.read(n))}" for n in sorted(z.namelist())]
    return sha256("\n".join(lines).encode())


def wheel_name_for(build_tag: str) -> str:
    return f"stokastisk-0.1.0-{build_tag}-cp313-cp313-linux_x86_64.whl"


def build(base: str | Path, out_dir: str | Path, build_tag: str = BUILD_TAG) -> dict:
    """``build_tag`` changes only the file name, ``WHEEL`` and ``RECORD``: "7rc1" is the candidate that ran on Kaggle, "7" the published build."""
    base, out = Path(base), Path(out_dir) / wheel_name_for(build_tag)
    data = base.read_bytes()
    if len(data) != BASE_SIZE or sha256(data) != BASE_SHA256:
        raise ValueError(f"{base.name} is not the published build 5 ({len(data)} bytes, sha256 {sha256(data)})")
    if out.exists():
        raise ValueError(f"{out} exists; nothing is overwritten")
    record_name, wheel_name = f"{DIST_INFO}/RECORD", f"{DIST_INFO}/WHEEL"
    with zipfile.ZipFile(base) as src:
        changed = {MEMBER: patch_source(src.read(MEMBER))}
        meta = src.read(wheel_name).decode()
        if meta.count("Build: 5\n") != 1:
            raise ValueError("unexpected WHEEL build tag")
        changed[wheel_name] = meta.replace("Build: 5\n", f"Build: {build_tag}\n").encode()
        rows, seen = [], set()
        for line in src.read(record_name).decode().splitlines():
            name = line.rsplit(",", 2)[0]
            if name in changed:
                rows.append(_record_line(name, changed[name]))
                seen.add(name)
            else:
                rows.append(line)
        if seen != set(changed):
            raise ValueError(f"RECORD does not list {sorted(set(changed) - seen)}")
        changed[record_name] = ("\n".join(rows) + "\n").encode()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w") as dst:
            for info in src.infolist():
                dst.writestr(info, changed.get(info.filename, None) or src.read(info.filename), compress_type=info.compress_type)
        tmp.rename(out)
    with zipfile.ZipFile(base) as a, zipfile.ZipFile(out) as b:
        if a.namelist() != b.namelist():
            raise ValueError("member list differs")
        differs = sorted(n for n in a.namelist() if a.read(n) != b.read(n))
    if differs != sorted(changed):
        raise ValueError(f"unexpected delta: {differs}")
    result = out.read_bytes()
    return {"path": str(out), "filename": out.name, "build_tag": build_tag,
            "status": "experimental candidate" if build_tag == BUILD_TAG else f"build {build_tag}: these bytes were not themselves run on a GPU",
            "size": len(result), "sha256": sha256(result), "content_digest": content_digest(out), "changed_members": differs,
            "base": {"filename": BASE_NAME, "sha256": BASE_SHA256}, "patched_member": {"path": MEMBER, "before": ORIGINAL_MEMBER_SHA256,
                                                                                       "after": PATCHED_MEMBER_SHA256}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("out_dir")
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    report = build(a.base, a.out_dir)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
