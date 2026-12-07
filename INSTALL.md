# Install on Kaggle (2 × T4, Python 3.13)

1. Notebook settings: *Accelerator: GPU T4 × 2*, *Internet: ON*.
2. One cell — this pins the wheel by URL **and SHA256** and uses PyPI as the only package index:
```bash
!python -m pip install --index-url https://pypi.org/simple "stokastisk @ https://huggingface.co/waqasm86/stokastisk/resolve/main/wheels/stokastisk-0.1.0-7-cp313-cp313-linux_x86_64.whl#sha256=2c3b0af1c2e8d726f91cde9d2684b6732772bb20a23b938e3e259b0e3f1964f4"
```
pip downloads the 38 MB wheel from the Hugging Face CDN, **refuses it if its SHA256 differs**, and installs 19 pinned dependencies from PyPI. Kaggle's PyTorch, Triton, transformers and every other pre‑installed package stay untouched. The current file name, size and hash are recorded in [RELEASE.json](RELEASE.json).
3. Check: `python -c "import stokastisk; print(stokastisk.__version__, stokastisk.prohibited_report()['clean'])"` → `0.1.0 True`.

## Why not `--extra-index-url`?
`pip install stokastisk --extra-index-url https://stokastisk-ai.github.io/stokastisk/simple/` also works (the index lists the same build‑7 file with the same SHA256), but `--extra-index-url` makes pip consider **PyPI as well as the extra index** and pick the best match. If someone later published a different project named `stokastisk` on PyPI, pip could install that instead. The name is unregistered on PyPI today; the pinned command above removes the question. The index is kept as a convenience only.

Build 7 is the current recommended release. The version string is `0.1.0` for every build, so check the installed `WHEEL` file for `Build: 7`:

```python
import importlib.metadata as md
print(md.distribution("stokastisk").read_text("WHEEL"))
```

To replace an older build that already installed the dependencies, add `--force-reinstall --no-deps` to the pinned command, then restart the kernel if `stokastisk` or `vllm` was imported. On a fresh session install without those options. pip may change a preinstalled package to satisfy a pin (on the recorded Kaggle image: `pydantic-settings` 2.16.3 → 2.16.2). Uninstall: `pip uninstall stokastisk`.
