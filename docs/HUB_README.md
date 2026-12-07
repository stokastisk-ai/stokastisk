---
license: apache-2.0
library_name: stokastisk
tags: [vllm, kaggle, tesla-t4, sm75, cuda-13, triton, inference, python-3.13]
---
# Stokastisk 0.1.0 — vLLM 0.25.1 + Triton attention + CUDA binaries for Kaggle's 2 × Tesla T4

This repository is the **CDN for the Stokastisk wheel** (SDK + bundled vLLM 0.25.1 + CUDA 13.0 `sm_75` binaries, no FlashAttention/FlashInfer/FlashMLA). Source, docs and tests: <https://github.com/stokastisk-ai/stokastisk> · Documentation: <https://stokastisk-ai.github.io/>

## Install (one line, Kaggle: GPU T4 × 2, Internet ON, Python 3.13)
```bash
!pip install stokastisk --extra-index-url https://stokastisk-ai.github.io/stokastisk/simple/
```
(outside a notebook: `pip install stokastisk --extra-index-url https://stokastisk-ai.github.io/stokastisk/simple/`). The index points pip at `wheels/stokastisk-0.1.0-7-cp313-cp313-linux_x86_64.whl` in this repository (38 MB) with its SHA256, which pip verifies; 19 pinned dependencies come from PyPI. It never changes Kaggle's PyTorch 2.11.0+cu130 / Triton 3.6.0 or any other pre‑installed package.

Hardened alternative — PyPI as the only index, wheel pinned by URL and SHA256 (immune to a same‑named PyPI project; trade‑off of `--extra-index-url` in the GitHub [INSTALL.md](https://github.com/stokastisk-ai/stokastisk/blob/main/INSTALL.md)):
```bash
python -m pip install --index-url https://pypi.org/simple "stokastisk @ https://huggingface.co/waqasm86/stokastisk/resolve/main/wheels/stokastisk-0.1.0-7-cp313-cp313-linux_x86_64.whl#sha256=2c3b0af1c2e8d726f91cde9d2684b6732772bb20a23b938e3e259b0e3f1964f4"
```

Upgrading from an older build: add `--force-reinstall --no-deps` to the command above and restart the session; `importlib.metadata.distribution("stokastisk").read_text("WHEEL")` must then contain `Build: 7`.

## Quick Kaggle example — a Python `main()` function
```python
%%writefile main.py
import stokastisk


def main():
    config = stokastisk.StokastiskConfig(max_model_len=2048)
    with stokastisk.LLM("Qwen/Qwen2.5-0.5B-Instruct", config=config) as llm:
        print(llm.verify_attention_backend())                                  # TRITON_ATTN
        print(llm.complete("The capital of France is", max_tokens=16))
        print(llm.chat([{"role": "user", "content": "Say hello in five words."}])[0].outputs[0].text)


if __name__ == "__main__":      # required: vLLM starts its engine in a spawned process
    main()
```
then run `!python main.py` (in a script keep engine code under the `__main__` guard; plain notebook cells work too). Structured output, the OpenAI‑compatible server, tensor/pipeline parallelism and replicas: see the GitHub README user guide.

## File
| File | Size | SHA256 | Role |
|---|---|---|---|
| `wheels/stokastisk-0.1.0-7-cp313-cp313-linux_x86_64.whl` | 38,057,907 B | `2c3b0af1c2e8d726f91cde9d2684b6732772bb20a23b938e3e259b0e3f1964f4` | **current** (build 7) |

The wheel belongs to project version 0.1.0 (locked); its PEP 427 build tag is 7. It is the current recommended release; an older build 5 file may still be listed under `wheels/` and should not be installed.

## Status — what was run where
* **Tested equivalent:** `0.1.0-7rc1`, which differs from build 7 only in the build tag and file manifest, ran on Kaggle 2 × T4 on 2026-12-06: Qwen2.5-0.5B and 3B in TP=1, TP=2/PP=1 and TP=1/PP=2, Qwen2.5-Coder-7B in TP=2/PP=1 and TP=1/PP=2 (FP16), and Gemma 3 1B IT (FP32) in all three layouts, with the OpenAI-compatible server, streaming, structured output (Qwen) and clean shutdown.
* **Build 7 (this install):** build 5 plus one change to `vllm/v1/attention/ops/triton_unified_attention.py` so that global FP32 attention with head size 256 fits the T4's 64 KiB shared memory (needed for Gemma 3). No CUDA binary was rebuilt. **Build 7's own bytes were not run on Kaggle.**
* PP=2 is experimental. TP=2 together with PP=2 needs more than two GPUs and is not offered.
* Gemma 3 requires `dtype="float32"` and accepting its licence on Hugging Face.
* `stokastisk.check_model(model_id)` knows only the earlier build-3 runs. `UNKNOWN_REQUIRES_EVIDENCE` there does not mean unsupported; see the [compatibility matrix](https://github.com/stokastisk-ai/stokastisk/blob/main/docs/COMPATIBILITY.md).
* Unsupported: bfloat16, Flash*, FP8/FP4, L4/SM89, Mistral‑family models, OpenTelemetry exporters, SageMaker endpoints.

## Observability
[Enigma](https://github.com/stokastisk-ai/enigma) is the companion authenticated Playground and GPU/vLLM observability console, built on Firebase with your own Kaggle GPUs. It is optional: inference does not need it.

## License
Apache‑2.0. vLLM is Apache‑2.0 © the vLLM project.
