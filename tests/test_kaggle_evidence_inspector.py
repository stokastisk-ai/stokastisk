"""scripts/audit/inspect_kaggle_evidence.py: archive safety, manifest checks, redaction, notebook accounting and the published acceptance record. CPU only."""
import hashlib, importlib.util, io, json, pathlib, zipfile
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("inspect_kaggle_evidence", ROOT / "scripts/audit/inspect_kaggle_evidence.py")
ins = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ins)
RECORD = ROOT / "evidence/candidate-7rc1/2026-12-04-acceptance.json"


def archive(tmp_path, members, manifest=True, name="e.zip"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
        if manifest:
            z.writestr("MANIFEST.sha256.json", json.dumps({"files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)} for n, b in members.items()}}))
    return path


@pytest.mark.parametrize("name", ["../x", "a/../../x", "/abs", "C:/x", "a\\..\\x"])
def test_traversal_names_are_refused_and_the_archive_is_not_read(tmp_path, name):
    r = ins.inspect_file(archive(tmp_path, {name: b"1"}, manifest=False))
    assert r["unsafe"] and "member_sha256" not in r


def test_symlinks_and_duplicates_are_unsafe(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        link = zipfile.ZipInfo("l"); link.external_attr = 0o120777 << 16
        z.writestr(link, "/etc/passwd"); z.writestr("d", "1")
        with pytest.warns(UserWarning):
            z.writestr("d", "2")
    (tmp_path / "s.zip").write_bytes(buf.getvalue())
    problems = " ".join(ins.inspect_file(tmp_path / "s.zip")["unsafe"])
    assert "symlink" in problems and "duplicate" in problems


def test_manifest_detects_tamper_missing_and_unlisted(tmp_path):
    good = archive(tmp_path, {"a": b"1"})
    assert ins.inspect_file(good)["manifest"]["ok"]
    files = {"a": b"2", "extra": b"x", "MANIFEST.json": json.dumps({"files": {"a": {"sha256": hashlib.sha256(b"1").hexdigest(), "bytes": 1}, "gone": {"sha256": "0"}}}).encode()}
    problems = " ".join(ins.check_manifest(files)["problems"])
    for word in ("mismatch: a", "missing: gone", "not listed: extra"):
        assert word in problems


def test_secrets_are_counted_and_never_written(tmp_path):
    token = "hf_" + "Z" * 34
    r = ins.inspect_file(archive(tmp_path, {"log.txt": f"token {token}".encode()}))
    assert r["secret_pattern_counts"] == {"huggingface_token": 1} and token not in json.dumps(r)
    assert token not in ins.redact(token)


def test_redaction_removes_identifiers_and_keeps_digests():
    text = "GPU-0a1b2c3d-1111-2222-3333-444455556666 run " + "a" * 32 + " user@example.com rev " + "b" * 40 + " sha " + "c" * 64
    out = ins.redact(text)
    assert "0a1b2c3d" not in out and "a" * 32 + " " not in out and "@example.com" not in out
    assert "b" * 40 in out and "c" * 64 in out


def test_notebook_accounting(tmp_path):
    cell = lambda src, n, outs: {"cell_type": "code", "source": src, "execution_count": n, "outputs": outs}  # noqa: E731
    nb = {"cells": [cell("a", 1, [{"output_type": "stream", "text": "VERDICT step.x: PASS | fine\n"}]), cell("b", None, []), cell("", None, []),
                    cell("c", 2, [{"output_type": "error", "ename": "ValueError", "evalue": "bad"}])]}
    (tmp_path / "n.ipynb").write_text(json.dumps(nb))
    r = ins.inspect_file(tmp_path / "n.ipynb")
    assert (r["executed"], r["unexecuted"], r["empty_code_cells"]) == (2, [1], [2])
    assert r["error_outputs"][0]["ename"] == "ValueError" and r["verdicts"][0]["step"] == "step.x"


def test_benchmark_recomputation_flags_a_wrong_summary():
    rows = [{"ttft_s": 0.1, "e2e_s": 1.0}, {"ttft_s": 0.3, "e2e_s": 3.0}]
    bench = {"requests": rows, "sequential": {"ttft_s": {"n": 2, "mean": 0.2, "p50": 0.2, "p95": 0.29}}}
    assert not ins.recompute_benchmark(bench)["mismatches"]
    bench["sequential"]["ttft_s"]["p50"] = 0.1
    assert ins.recompute_benchmark(bench)["mismatches"]


def test_published_record_is_redacted_and_never_upgrades_untested_results():
    text = RECORD.read_text()
    record = json.loads(text)
    assert not ins.secret_findings(text) and ins.redact(text) == text
    m = record["matrix"]
    assert record["archive"]["sha256"] == "36a2895045306d0ba510eb24167dc7326d032ff87c984155004516943c989271"
    assert record["archive"]["manifest_ok"] and record["archive"]["manifest_listed"] == 67
    assert m["TP2_PP2"].startswith("BLOCKED") and m["fp16_request"].startswith("BLOCKED")
    assert m["live_by_mode"]["TP1"]["playground"] == "PLAYGROUND_NOT_TESTED"
    assert all(m["live_by_mode"][k]["stages"]["live_health"] == "NOT_TESTED" for k in ("TP1", "TP2", "PP2"))
    assert record["provenance"]["sdk"]["sha256"].startswith("b07bb7ad")
    for mode in ("TP1", "TP2", "PP2"):
        assert not record["modes"][mode]["benchmark"]["recomputed"]["mismatches"]


def test_documented_benchmark_table_matches_the_record():
    modes = json.loads(RECORD.read_text())["modes"]
    doc = (ROOT / "docs/CANDIDATE_7RC1_EVIDENCE.md").read_text()
    row = lambda label: [c.strip() for c in next(l for l in doc.splitlines() if l.startswith("| " + label)).split("|")[2:5]]  # noqa: E731
    m = [modes[k] for k in ("TP1", "TP2", "PP2")]
    b = [x["benchmark"] for x in m]
    assert row("Cold start") == [f"{x['cold_start_s']:.1f}" for x in m]
    assert row("TTFT p50") == [f"{x['sequential']['ttft_s']['p50'] * 1000:.1f}" for x in b]
    assert row("End-to-end p50") == [f"{x['sequential']['e2e_s']['p50'] * 1000:.1f}" for x in b]
    assert row("Server inter-token") == [f"{x['server_itl_mean_s'] * 1000:.2f}" for x in b]
    assert row("Output tokens/s") == [f"{x['sequential']['output_tokens_per_s']['p50']:.1f}" for x in b]
    assert row("4 concurrent") == [f"{x['concurrent']['aggregate_output_tokens_per_s']:.1f}" for x in b]
    assert row("Peak GPU memory") == [" / ".join(f"{g['mem_used_mib_peak']:.0f}" for g in x["gpu_samples"][: x["world_size"]]) for x in m]
