#!/usr/bin/env python3.13
"""Build the published wheel build 7 from the published build 5.

    python3.13 scripts/release/build_sm75_wheel.py <build-5 wheel> <output directory> [--report report.json]

Build 7 is build 5 plus the one hash-guarded SM75 attention patch of ``candidate/sm75_shmem_candidate.py``. It differs from the candidate
``0.1.0-7rc1`` that ran on Kaggle only in the build tag (``WHEEL``) and ``RECORD``. Standard library only; no GPU, compiler or network."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "candidate"))
import sm75_shmem_candidate as sm75  # noqa: E402

BUILD_TAG = "7"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("out_dir")
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    report = sm75.build(a.base, a.out_dir, build_tag=BUILD_TAG)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
