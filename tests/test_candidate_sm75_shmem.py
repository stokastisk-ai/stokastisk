"""Experimental SM75 candidate (candidate/): tile policy, hash guards and, when the published build-5 wheel is available, the wheel delta.

CPU only. Nothing here is GPU evidence. The wheel tests run when STOKASTISK_BUILD5_WHEEL (or dist/ref/<name>) points at the published file."""
import importlib.util
import json
import os
import zipfile
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sm75_shmem_candidate", ROOT / "candidate" / "sm75_shmem_candidate.py")
cand = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cand)
BUILD5 = Path(os.environ.get("STOKASTISK_BUILD5_WHEEL") or ROOT / "dist" / "ref" / cand.BASE_NAME)
needs_wheel = pytest.mark.skipif(not BUILD5.is_file(), reason="published build-5 wheel not available")


class KVQuantMode(IntEnum):
    NONE = 0
    FP8_PER_TENSOR = 1


def helper(capability=(7, 5), cuda=True):
    platform = SimpleNamespace(is_cuda=lambda: cuda, is_device_capability=lambda c: capability == divmod(c, 10))
    ns = {"KVQuantMode": KVQuantMode, "current_platform": platform,
          "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length())}
    exec("from __future__ import annotations\n" + cand.HELPER, ns)
    return ns["_sm75_shared_memory_tile_size"]


def policy(tile=32, head=256, element=4, block_m=16, quant=KVQuantMode.NONE, window=0, **hw):
    return helper(**hw)(tile, head, element, block_m, quant, window)


def test_sm75_fp32_head256_global_attention_gets_a_16_token_tile():
    assert policy() == 16
    assert (16 + 2 * 32) * 256 * 4 == 81920 > 65536 >= (16 + 2 * 16) * 256 * 4 == 49152
    assert policy(head=192) == 16                         # padded to 256: the same footprint
    assert policy(tile=16) == 16                          # never below 16
    assert policy(block_m=32) == 16                       # 65536: exactly the limit


@pytest.mark.parametrize("change", [
    {"capability": (8, 0)}, {"capability": (8, 9)}, {"capability": (7, 0)}, {"cuda": False},          # other devices
    {"element": 2}, {"quant": KVQuantMode.FP8_PER_TENSOR},                                          # FP16 / quantized KV
    {"head": 128}, {"head": 64}, {"head": 512},                                                     # other head sizes (512 is NOT addressed)
    {"window": 512}, {"window": 1024},                                                              # sliding window compiles within the limit
])
def test_everything_else_keeps_the_stock_tile(change):
    assert policy(**change) == 32


def test_the_patch_refuses_any_other_source_and_any_other_wheel(tmp_path):
    with pytest.raises(ValueError, match="not the build-5 source"):
        cand.patch_source(b"def unified_attention(\n")
    fake = tmp_path / cand.BASE_NAME
    fake.write_bytes(b"not a wheel")
    with pytest.raises(ValueError, match="not the published build 5"):
        cand.build(fake, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert cand.BUILD_TAG != "5" and cand.CANDIDATE_NAME != cand.BASE_NAME


def test_base_identity_matches_the_release_record():
    w = json.loads((ROOT / "RELEASE.json").read_text())["base_build5_wheel"]
    assert (w["filename"], w["size"], w["sha256"]) == (cand.BASE_NAME, cand.BASE_SIZE, cand.BASE_SHA256)


@needs_wheel
def test_candidate_changes_exactly_three_members_and_is_reproducible(tmp_path):
    before = BUILD5.read_bytes()
    one, two = cand.build(BUILD5, tmp_path / "a"), cand.build(BUILD5, tmp_path / "b")
    assert one["sha256"] == two["sha256"] and one["content_digest"] == two["content_digest"]
    assert one["changed_members"] == sorted([cand.MEMBER, f"{cand.DIST_INFO}/WHEEL", f"{cand.DIST_INFO}/RECORD"])
    with zipfile.ZipFile(one["path"]) as z:
        compile(z.read(cand.MEMBER), cand.MEMBER, "exec")
        assert f"Build: {cand.BUILD_TAG}\n" in z.read(f"{cand.DIST_INFO}/WHEEL").decode()
        with zipfile.ZipFile(BUILD5) as base:
            assert z.read(f"{cand.DIST_INFO}/METADATA") == base.read(f"{cand.DIST_INFO}/METADATA")
    assert BUILD5.read_bytes() == before
    with pytest.raises(ValueError, match="nothing is overwritten"):
        cand.build(BUILD5, tmp_path / "a")


@needs_wheel
def test_build_7_is_the_candidate_with_only_the_build_tag_changed_and_matches_release_json(tmp_path):
    rc, b7 = cand.build(BUILD5, tmp_path / "rc"), cand.build(BUILD5, tmp_path / "b7", build_tag="7")
    w = json.loads((ROOT / "RELEASE.json").read_text())["builds"]["7"]
    assert (b7["filename"], b7["size"], b7["sha256"]) == (w["filename"], w["size"], w["sha256"])
    with zipfile.ZipFile(rc["path"]) as a, zipfile.ZipFile(b7["path"]) as b:
        assert a.namelist() == b.namelist()
        assert sorted(n for n in a.namelist() if a.read(n) != b.read(n)) == [f"{cand.DIST_INFO}/RECORD", f"{cand.DIST_INFO}/WHEEL"]
