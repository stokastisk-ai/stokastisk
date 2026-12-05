#!/usr/bin/env python3.13
"""Inspect executed Kaggle notebooks and their evidence ZIPs without executing or extracting anything.

usage: inspect_kaggle_evidence.py FILE [FILE ...] [--json OUT.json] [--markdown OUT.md] [--record OUT.json]

``--json`` / ``--markdown`` write the full inspection (paths of local inputs are reduced to file names).
``--record`` writes the compact, publishable acceptance record of the single evidence ZIP that has a ``summary.json``.

Every input is untrusted data: archive members are only read into memory, notebook cells are only parsed, and everything
written out is redacted (credentials, e-mail addresses, GPU UUIDs, platform identifiers). Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import pathlib
import re
import stat
import statistics
import sys
import zipfile

MAX_MEMBERS = 5000
MAX_MEMBER_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MANIFEST_NAMES = ("MANIFEST.sha256.json", "MANIFEST.json")
MODES = ("TP1", "TP2", "PP2")

SECRET_PATTERNS = {
    "huggingface_token": r"\bhf_[A-Za-z0-9]{20,}",
    "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})",
    "enigma_runtime_token": r"\befb1\.[A-Za-z0-9_\-]{8,}(?:\.[A-Za-z0-9_\-]+)*",
    "google_api_key": r"\bAIza[0-9A-Za-z_\-]{35}",
    "google_oauth_token": r"\bya29\.[0-9A-Za-z_\-]{20,}",
    "google_client_secret": r"\bGOCSPX-[0-9A-Za-z_\-]{20,}",
    "jwt": r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "bearer_header": r"(?i)\bauthorization\s*[:=]\s*bearer\s+[A-Za-z0-9._\-]{16,}",
}
IDENTIFIER_PATTERNS = {
    "gpu_uuid": r"\b(?:GPU-)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    "run_id": r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])",
    "email": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    "short_id": r"\b[0-9a-f]{8}…",
}
_SECRETS = {k: re.compile(v) for k, v in SECRET_PATTERNS.items()}
_IDENTIFIERS = {k: re.compile(v) for k, v in IDENTIFIER_PATTERNS.items()}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def redact(text: str) -> str:
    """Replace credentials and private identifiers. 40-hex git revisions and 64-hex SHA-256 digests are kept."""
    for name, rx in _SECRETS.items():
        text = rx.sub(f"[REDACTED:{name}]", text)
    for name, rx in _IDENTIFIERS.items():
        text = rx.sub(f"[{name}]", text)
    return text


def secret_findings(text: str) -> dict[str, int]:
    """Counts only; a matched value is never returned."""
    return {k: n for k, rx in _SECRETS.items() if (n := len(rx.findall(text)))}


def redact_obj(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {redact(str(k)): redact_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_obj(v) for v in value]
    return value


# ---------------------------------------------------------------- notebooks
def _output_text(output: dict) -> str:
    parts = [output.get("text", "")]
    parts.append(output.get("data", {}).get("text/plain", ""))
    if output.get("output_type") == "error":
        parts.append(f"{output.get('ename')}: {output.get('evalue')}")
    return "".join("".join(p) if isinstance(p, list) else str(p) for p in parts)


def inspect_notebook(data: bytes) -> dict:
    nb = json.loads(data)
    code = [(i, c) for i, c in enumerate(nb.get("cells", [])) if c.get("cell_type") == "code"]
    executed, unexecuted, empty, errors, tracebacks, verdicts, findings = [], [], [], [], [], [], {}
    for index, cell in code:
        source = "".join(cell.get("source", ""))
        outputs = cell.get("outputs", [])
        text = "".join(_output_text(o) for o in outputs)
        if not source.strip():
            empty.append(index)
        elif cell.get("execution_count") is None and not outputs:
            unexecuted.append(index)
        else:
            executed.append(index)
        for o in outputs:
            if o.get("output_type") == "error":
                errors.append({"cell": index, "ename": o.get("ename"), "evalue": redact(str(o.get("evalue", "")))[:300]})
        if "Traceback (most recent call last)" in text:
            tracebacks.append(index)
        for m in re.finditer(r"^VERDICT\s+([\w.\-]+):\s+([A-Z_]+)(?:\s+\|\s+(.*))?$", text, re.M):
            verdicts.append({"cell": index, "step": m[1], "status": m[2], "reason": redact(m[3] or "")[:300]})
        for k, n in secret_findings(source + "\n" + json.dumps(outputs)).items():
            findings[k] = findings.get(k, 0) + n
    return {
        "kind": "notebook", "cells": len(nb.get("cells", [])), "code_cells": len(code), "executed": len(executed),
        "unexecuted": unexecuted, "empty_code_cells": empty, "error_outputs": errors, "cells_with_traceback_text": tracebacks,
        "verdicts": verdicts, "secret_pattern_counts": findings,
    }


# ---------------------------------------------------------------- archives
def unsafe_members(zf: zipfile.ZipFile) -> list[str]:
    problems, seen, total = [], set(), 0
    infos = zf.infolist()
    if len(infos) > MAX_MEMBERS:
        problems.append(f"too many members: {len(infos)}")
    for info in infos:
        name = info.filename
        parts = name.replace("\\", "/").split("/")
        if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name) or ".." in parts or "\0" in name:
            problems.append(f"path traversal: {name!r}")
        if stat.S_ISLNK(info.external_attr >> 16):
            problems.append(f"symlink: {name!r}")
        if name in seen:
            problems.append(f"duplicate member: {name!r}")
        seen.add(name)
        total += info.file_size
        if info.file_size > MAX_MEMBER_BYTES:
            problems.append(f"member too large: {name!r}")
    if total > MAX_TOTAL_BYTES:
        problems.append(f"uncompressed size too large: {total}")
    return problems


def check_manifest(files: dict[str, bytes]) -> dict:
    name = next((m for m in MANIFEST_NAMES if m in files), None)
    if name is None:
        return {"present": False, "ok": False, "problems": ["no manifest"]}
    manifest = json.loads(files[name])
    listed = manifest.get("files", {})
    problems = []
    for member, entry in listed.items():
        if member not in files:
            problems.append(f"listed but missing: {member}")
            continue
        if sha256(files[member]) != entry.get("sha256"):
            problems.append(f"sha256 mismatch: {member}")
        size = entry.get("size", entry.get("bytes"))
        if size is not None and size != len(files[member]):
            problems.append(f"size mismatch: {member}")
    problems += [f"present but not listed: {m}" for m in sorted(set(files) - set(listed) - {name}) if not m.endswith("/")]
    return {"present": True, "name": name, "listed": len(listed), "ok": not problems, "problems": problems,
            "excluded": manifest.get("excluded", manifest.get("not_included")), "redactions": manifest.get("redactions")}


def _json(files: dict[str, bytes], name: str):
    try:
        return json.loads(files[name])
    except (KeyError, ValueError):
        return None


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (the definition the connector's benchmark uses)."""
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def recompute_benchmark(bench: dict) -> dict:
    """Recompute the sequential statistics from the raw per-request rows and compare them with the reported summary."""
    reported = bench.get("sequential", {})
    n = reported.get("ttft_s", {}).get("n", 0)
    rows = bench.get("requests", [])[:n]
    out, mismatches = {}, []
    for key in ("ttft_s", "e2e_s", "inter_chunk_s", "output_tokens_per_s", "completion_tokens"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if not values or key not in reported:
            continue
        got = {"n": len(values), "mean": statistics.fmean(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
        out[key] = got
        mismatches += [f"{key}.{s}: reported {reported[key].get(s)}, recomputed {got[s]}" for s in got
                       if not math.isclose(got[s], reported[key].get(s, math.nan), rel_tol=1e-6)]
    concurrent = bench.get("concurrent", {})
    if concurrent.get("wall_s"):
        rate = concurrent["completion_tokens"] / concurrent["wall_s"]
        out["concurrent_tokens_per_s"] = rate
        if not math.isclose(rate, concurrent.get("aggregate_output_tokens_per_s", math.nan), rel_tol=1e-6):
            mismatches.append("concurrent aggregate throughput does not equal tokens / wall time")
    return {"requests_used": len(rows), "statistics": out, "mismatches": mismatches}


def server_memory(files: dict[str, bytes], mode: str) -> dict:
    """What the vLLM server log of the mode reports per worker line (one value per reporting process)."""
    text = files.get(f"{mode}/vllm-server.log", b"").decode("utf-8", "replace")
    found = {"model_loading_gib": r"Model loading took ([\d.]+) GiB", "model_loading_s": r"Model loading took [\d.]+ GiB and ([\d.]+) seconds",
             "available_kv_cache_gib": r"Available KV cache memory: ([\d.]+) GiB", "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens"}
    return {k: [float(v.replace(",", "")) for v in re.findall(rx, text)] for k, rx in found.items()}


def mode_evidence(files: dict[str, bytes], mode: str) -> dict | None:
    result = _json(files, f"{mode}-result.json")
    if not result:
        return None
    ranks = (_json(files, f"{mode}-ranks.json") or {})
    proof = _json(files, f"{mode}/server-worker-proof.json") or {}
    bench = result.get("benchmark") or {}
    gpus = result.get("gpu") or {}
    return {
        "tensor_parallel_size": result.get("tp"), "pipeline_parallel_size": result.get("pp"), "world_size": result.get("world_size"),
        "effective": ranks.get("effective"),
        "ranks": [{k: r.get(k) for k in ("rank", "tp_rank", "pp_rank", "local_device", "gpu_name")}
                  | {"layers": len(r.get("layers") or []), "first_layer": min(r.get("layers") or [None]), "last_layer": max(r.get("layers") or [None]),
                     "parameter_gib": round(sum(v for v in (r.get("params") or {}).values() if isinstance(v, (int, float))) * 4 / 2**30, 3)}
                  for r in ranks.get("ranks", [])],
        "distinct_gpus": len({r.get("gpu_uuid") for r in ranks.get("ranks", [])}),
        "server_worker_proof": {"workers": len(proof.get("workers", {})), "problems": proof.get("problems"),
                                "nccl_communicators": len(proof.get("nccl_communicators", {}))} if proof else None,
        "cold_start_s": result.get("cold_start_s"),
        "server_log_memory": server_memory(files, mode),
        "benchmark": {"config": bench.get("config"), "sequential": bench.get("sequential"), "concurrent": bench.get("concurrent"),
                      "server_itl_mean_s": bench.get("server_itl_mean_s"),
                      "recomputed": recompute_benchmark(bench)} if bench else None,
        "gpu_samples": [{k: v for k, v in g.items() if k != "uuid"} | {"index": int(i)} for i, g in sorted(gpus.items())],
    }


def inspect_evidence(files: dict[str, bytes]) -> dict:
    out: dict = {}
    summary = _json(files, "summary.json")
    if summary:
        model = summary.get("model") or {}
        out["attempt"] = summary.get("attempt")
        out["notebook_id"] = summary.get("notebook")
        out["provenance"] = {
            "connector_revision": summary.get("connector_revision"), "base_wheel_sha256": summary.get("wheel_sha256"), "sdk": summary.get("sdk"),
            "stokastisk_candidate_revision": (_json(files, "sdk-artifact.json") or {}).get("stokastisk_rev"),
            "model": {k: model.get(k) for k in ("model_id", "revision", "architecture", "model_type", "source_dtype", "source_parameters", "quantization")},
            "runtime_dtype": summary.get("dtype"),
        }
        out["matrix"] = summary.get("matrix")
    kernel = _json(files, "attention-gpu.json")
    if kernel:
        out["kernel_check"] = {k: kernel.get(k) for k in ("torch", "triton", "patched", "evidence", "device")}
        out["kernel_check"]["cases"] = kernel.get("cases")
    nccl = _json(files, "nccl.json")
    if nccl:
        ranks = nccl.get("ranks", [])
        out["nccl"] = {"ok": nccl.get("ok"), "world_size": nccl.get("world_size"), "distinct_gpus": len({r.get("gpu_uuid") for r in ranks}),
                       "versions": sorted({r.get("nccl_version") for r in ranks}), "all_sums_ok": all(r.get("sum_ok") for r in ranks)}
    if "topology.txt" in files:
        text = files["topology.txt"].decode("utf-8", "replace")
        out["topology"] = [{"index": int(m[1]), "name": m[2].strip(), "compute_capability": m[3], "driver": m[4], "memory": m[5].strip()}
                           for m in re.finditer(r"^(\d+), GPU-\S+, ([^,]+), ([\d.]+), ([\d.]+), (.+)$", text, re.M)]
    pip = _json(files, "pip-check.json")
    if pip:
        before, after = set(pip.get("before", [])), set(pip.get("after", []))
        out["pip_check"] = {"conflicts_before": len(before), "conflicts_after": len(after), "introduced": sorted(after - before),
                            "reported_introduced_matches": sorted(after - before) == sorted(pip.get("introduced", []))}
    modes = {m: e for m in MODES if (e := mode_evidence(files, m))}
    if modes:
        out["modes"] = modes
    live = {}
    for mode in MODES:
        job = _json(files, f"job-evidence-{mode}.json")
        if job:
            live[mode] = {"jobs": len(job.get("jobs", [])), "verified_jobs": sum(bool(j.get("verified") and j.get("accepted")) for j in job.get("jobs", [])),
                          "distinct_job_ids": len({j.get("job_id") for j in job.get("jobs", [])}), "verdict": (job.get("verdict") or [None])[0]}
    if live:
        out["playground"] = live
    return out


def inspect_zip(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        problems = unsafe_members(zf)
        report = {"kind": "zip", "members": len(zf.infolist()), "unsafe": problems}
        if problems:
            return report                      # an unsafe archive is reported, never read further
        files = {i.filename: zf.read(i) for i in zf.infolist() if not i.is_dir()}
    report["manifest"] = check_manifest(files)
    findings: dict[str, int] = {}
    for content in files.values():
        for k, n in secret_findings(content.decode("utf-8", "replace")).items():
            findings[k] = findings.get(k, 0) + n
    report["secret_pattern_counts"] = findings
    report["member_sha256"] = {name: sha256(content) for name, content in sorted(files.items())}
    report.update(inspect_evidence(files))
    return report


def inspect_file(path: pathlib.Path) -> dict:
    data = path.read_bytes()
    base = {"file": redact(path.name), "location": redact("/".join(path.resolve().parts[-3:-1])), "size": len(data), "sha256": sha256(data)}
    try:
        if path.suffix == ".ipynb":
            return base | inspect_notebook(data)
        if path.suffix == ".zip":
            return base | inspect_zip(data)
    except (ValueError, KeyError, zipfile.BadZipFile) as e:
        return base | {"kind": "unreadable", "error": f"{type(e).__name__}: {redact(str(e))[:200]}"}
    return base | {"kind": "unsupported"}


def cross_check(reports: list[dict]) -> list[dict]:
    """Duplicate files, and how archives of the same attempt relate to each other."""
    out, by_hash = [], {}
    for r in reports:
        by_hash.setdefault(r["sha256"], []).append(f"{r.get('location', '')}/{r['file']}")
    out += [{"type": "identical_files", "files": names} for names in by_hash.values() if len(names) > 1]
    zips = sorted((r for r in reports if r.get("member_sha256")), key=lambda r: r["members"])
    attempt = lambda r: (re.search(r"\d{8}T\d{6}Z-[0-9a-f]{8}", r["file"]) or [None])[0]  # noqa: E731
    for i, small in enumerate(zips):
        for big in (z for z in zips[i + 1:] if attempt(small) and attempt(z) == attempt(small)):
            shared = set(small["member_sha256"]) & set(big["member_sha256"]) - set(MANIFEST_NAMES)
            same = sorted(n for n in shared if small["member_sha256"][n] == big["member_sha256"][n])
            if same:
                out.append({"type": "same_attempt_archives", "attempt": attempt(small), "smaller": small["file"], "larger": big["file"], "identical_members": len(same),
                            "changed_members": sorted(shared - set(same)),
                            "only_in_smaller": sorted(set(small["member_sha256"]) - set(big["member_sha256"]) - set(MANIFEST_NAMES))})
    return out


def acceptance_record(report: dict) -> dict:
    """The compact, redacted, publishable record of one acceptance archive."""
    if not report.get("matrix") or not report.get("manifest", {}).get("ok"):
        raise SystemExit("a record needs an evidence ZIP with summary.json and a verified manifest")
    matrix = json.loads(json.dumps(report["matrix"]))
    matrix.pop("live_by_mode", None)
    live = report["matrix"].get("live_by_mode") or {}
    matrix["live_by_mode"] = {m: {"status": v.get("status"), "playground": v.get("playground"),
                                  "stages": {k: s.get("status") for k, s in (v.get("stages") or {}).items()}} for m, v in live.items()}
    record = {"schema": 1, "attempt": report["attempt"], "notebook_id": report["notebook_id"],
              "archive": {"sha256": report["sha256"], "size": report["size"], "members": report["members"], "manifest_listed": report["manifest"]["listed"],
                          "manifest_ok": True, "secret_pattern_counts": report["secret_pattern_counts"]},
              "matrix": matrix}
    for key in ("provenance", "topology", "kernel_check", "nccl", "pip_check", "modes", "playground"):
        if key in report:
            record[key] = report[key]
    return redact_obj(record)


def markdown(reports: list[dict], checks: list[dict]) -> str:
    lines = ["# Kaggle evidence inspection", "", "| file | kind | size | sha256 | result |", "|---|---|---:|---|---|"]
    for r in reports:
        if r["kind"] == "notebook":
            result = (f"{r['executed']}/{r['code_cells']} code cells executed, {len(r['unexecuted'])} unexecuted, "
                      f"{len(r['error_outputs'])} error outputs, {len(r['cells_with_traceback_text'])} with traceback text")
        elif r["kind"] == "zip":
            result = "UNSAFE: " + "; ".join(r["unsafe"][:3]) if r["unsafe"] else (
                f"{r['members']} members, manifest {'OK' if r['manifest']['ok'] else 'PROBLEMS: ' + '; '.join(r['manifest']['problems'][:3])}")
        else:
            result = r.get("error", r["kind"])
        if r.get("secret_pattern_counts"):
            result += f", secret-pattern matches {r['secret_pattern_counts']}"
        lines.append(f"| {r['file']} | {r['kind']} | {r['size']} | `{r['sha256']}` | {result} |")
    if checks:
        lines += ["", "## Relationships", "", "```json", json.dumps(checks, indent=1), "```"]
    for r in reports:
        if r["kind"] == "notebook" and (r["error_outputs"] or r["unexecuted"]):
            lines += ["", f"## {r['file']}", ""]
            lines += [f"- cell {e['cell']}: {e['ename']}: {e['evalue']}" for e in r["error_outputs"]]
            if r["unexecuted"]:
                lines.append(f"- unexecuted code cells: {r['unexecuted']}")
        if r.get("matrix"):
            lines += ["", f"## Attempt {r['attempt']} ({r['file']})", "", "```json", json.dumps(r["matrix"] | {"live_by_mode": "see JSON"}, indent=1), "```"]
        if r.get("modes"):
            lines += ["", "| mode | cold start s | TTFT p50 ms | e2e p50 ms | inter-chunk p50 ms | out tok/s p50 | x4 tok/s | VRAM peak MiB | recomputation |",
                      "|---|---:|---:|---:|---:|---:|---:|---|---|"]
            for mode, e in r["modes"].items():
                b = e["benchmark"]
                s, c = b["sequential"], b["concurrent"]
                vram = " / ".join(f"{g['mem_used_mib_peak']:.0f}" for g in e["gpu_samples"] if g["index"] < e["world_size"])
                lines.append(f"| {mode} | {e['cold_start_s']} | {s['ttft_s']['p50']*1000:.1f} | {s['e2e_s']['p50']*1000:.1f} | {s['inter_chunk_s']['p50']*1000:.2f} | "
                             f"{s['output_tokens_per_s']['p50']:.1f} | {c['aggregate_output_tokens_per_s']:.1f} | {vram} | "
                             f"{'matches' if not b['recomputed']['mismatches'] else 'MISMATCH'} |")
    return redact("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--markdown", type=pathlib.Path)
    ap.add_argument("--record", type=pathlib.Path)
    args = ap.parse_args(argv)
    reports = [inspect_file(p) for p in args.files]
    checks = cross_check(reports)
    if args.json:
        args.json.write_text(json.dumps(redact_obj({"files": reports, "relationships": checks}), indent=1) + "\n")
    text = markdown(reports, checks)
    if args.markdown:
        args.markdown.write_text(text)
    if args.record:
        candidates = [r for r in reports if r.get("matrix")]
        if len(candidates) != 1:
            raise SystemExit(f"--record needs exactly one archive with summary.json, got {len(candidates)}")
        args.record.write_text(json.dumps(acceptance_record(candidates[0]), indent=1) + "\n")
    print(text)
    bad = [r["file"] for r in reports if r["kind"] == "unreadable" or r.get("unsafe") or (r["kind"] == "zip" and r.get("manifest", {}).get("present") and not r["manifest"]["ok"])]
    if bad:
        print("FAILED integrity: " + ", ".join(bad), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
