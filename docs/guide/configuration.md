# 2. Configuration

`StokastiskConfig` is a validated dataclass.

## Four kinds of value on this page

| Kind | Meaning |
|---|---|
| **SDK default** | what `StokastiskConfig()` uses when you set nothing. A default is not evidence that a model runs with it. |
| **Verified** | executed on Kaggle 2 × T4 for the named model, on `0.1.0-7rc1` (the runtime equivalent of build 7; the build 7 file itself was not run on a GPU). |
| **Experimental** | PP=2 and replica parallelism. |
| **Unsupported** | bfloat16, any attention backend except `TRITON_ATTN`, `structured_output_backend="auto"`, TP × PP above 2. |

## Fields and SDK defaults

| Field | Default | Meaning |
|---|---|---|
| `tensor_parallel_size` | `1` | 1 or 2. TP=2 splits each layer over both T4s (traffic over PCIe, no NVLink). |
| `pipeline_parallel_size` | `1` | 1 or 2. PP=2 puts part of the layers on each GPU. **Experimental.** |
| `execution_strategy` | `None` | `single_gpu`, `tensor_parallel`, `pipeline_parallel`, `replica_parallel`, `auto`. `None` is inferred from TP and PP. |
| `replica_devices` | `None` | GPU indices, only with `replica_parallel`. |
| `dtype` | `"half"` | FP16 (same as `"float16"`). Gemma 3 needs `"float32"`. bfloat16 is refused. |
| `kv_cache_dtype` | `"auto"` | Passed to vLLM. |
| `attention_backend` | `"TRITON_ATTN"` | The only allowed value. |
| `enforce_eager` | `True` | No CUDA graphs or `torch.compile`. |
| `disable_custom_all_reduce` | `True` | Custom all-reduce needs CUDA peer access, which varies between Kaggle VMs. |
| `gpu_memory_utilization` | `0.88` | Fraction of each GPU vLLM may use (0.1 to 0.98). |
| `max_model_len` | `4096` | `None` or an integer of at least 16. |
| `structured_output_backend` | `"xgrammar"` | Pinned. |
| `apply_nccl_env`, `nccl_env` | `True`, see below | NCCL settings that do not rely on peer access. |

**The 4096 default does not mean every model works at 4096.** All recorded runs used `max_model_len=2048`. Other lengths are unverified.

**Why no bfloat16:** the Tesla T4 (compute capability 7.5) has no native BF16 support, so the SDK refuses it before the engine starts. A checkpoint stored as BF16 is loaded in FP16 (Qwen2.5) or FP32 (Gemma 3). vLLM refuses FP16 for Gemma 3, so FP32 is the only recorded path.

## Strategy, parallel sizes and replicas

* `tensor_parallel_size` and `pipeline_parallel_size` decide how **one engine** is split. Their product may not exceed 2.
* `execution_strategy` names the layout. Left at `None` it is inferred. If set, it must match the sizes: `single_gpu` is TP=1 and PP=1, `tensor_parallel` is TP=2, `pipeline_parallel` is PP=2. `auto` only produces a recommendation; `LLM` and `ServerProcess` refuse it.
* `replica_parallel` runs one TP=1 engine per GPU in `replica_devices`, through `stokastisk.parallel.ReplicaPool`. `ServerProcess` refuses it.

Stokastisk does not choose a model configuration or allocate GPUs for you. See [Parallelism](multi-gpu.md).

## Verified model configurations

Copy the block for your model, then pick one layout. All use eager execution, `TRITON_ATTN` and xgrammar.

```python
from stokastisk import StokastiskConfig

LAYOUTS = {"TP1": (1, 1), "TP2": (2, 1), "PP2": (1, 2)}   # PP2 is experimental
tp, pp = LAYOUTS["TP1"]

# Qwen/Qwen2.5-0.5B-Instruct (revision 7ae557604adf67be50417f59c2c2f167def9a775)   TP1, TP2, PP2
# Qwen/Qwen2.5-3B-Instruct   (revision aa8e72537993ba99e69dfaafa59ed015b17504d1)   TP1, TP2, PP2
# Qwen/Qwen2.5-Coder-7B-Instruct (revision c03e6d358207e414f1eca0bb1891e29f1db0e242)   TP2, PP2 only: TP1 does not fit
qwen = StokastiskConfig(tensor_parallel_size=tp, pipeline_parallel_size=pp, dtype="float16",
                        max_model_len=2048, gpu_memory_utilization=0.88)
```

```python
from stokastisk import StokastiskConfig
from stokastisk.serving import ServerProcess

# google/gemma-3-1b-it (revision dcc83ea841ab6100d6b47a070329e1ba4cf78752)   TP1, TP2, PP2
tp, pp = (1, 1)                      # or (2, 1), or (1, 2) experimental
gemma = StokastiskConfig(tensor_parallel_size=tp, pipeline_parallel_size=pp, dtype="float32",
                         max_model_len=2048, gpu_memory_utilization=0.65)
server = ServerProcess("google/gemma-3-1b-it", gemma, extra_args=("--max-num-seqs", "8"))
```

Gemma 3 needs its licence accepted on Hugging Face and an `HF_TOKEN`. The recorded runs downloaded the pinned revision with `huggingface_hub.snapshot_download` and passed that directory to `ServerProcess` with `served_model_name` set to the model id.

### GPU memory seen in those runs

| Model | `gpu_memory_utilization` | Memory used per GPU | Limitation |
|---|---:|---|---|
| Qwen2.5 (all three) | 0.88 | about 12.9 to 13.6 GiB of 15, mostly vLLM's reservation | Coder-7B does not fit one T4 |
| Gemma 3 1B IT, FP32 | 0.65 | about 9.5 to 9.7 GiB peak | structured output not tested |

## Conservative recommendations

These are advice, not extra evidence: use TP=1 when the model fits one T4 (two GPUs were slower for the small models); keep `max_model_len=2048`; keep the NCCL defaults; start from the verified block for your model.

## Where values come from

1. A `config=` object you pass is used as is. `STOKASTISK_*` variables are then **not** read.
2. Without `config=`, `LLM` and `ServerProcess` call `StokastiskConfig.from_env()`: defaults overridden by `STOKASTISK_*`.
3. Extra keyword arguments to `LLM` override the config, except the attention and structured-output backend policy.

`from_env()` reads: `STOKASTISK_TENSOR_PARALLEL_SIZE`, `STOKASTISK_PIPELINE_PARALLEL_SIZE`, `STOKASTISK_EXECUTION_STRATEGY`, `STOKASTISK_GPU_MEMORY_UTILIZATION`, `STOKASTISK_MAX_MODEL_LEN`, `STOKASTISK_DTYPE`, `STOKASTISK_ATTENTION_BACKEND`, `STOKASTISK_STRUCTURED_OUTPUT_BACKEND`, `STOKASTISK_ENFORCE_EAGER`, `STOKASTISK_DISABLE_CUSTOM_ALL_REDUCE`. It does not read `kv_cache_dtype`, `replica_devices` or the NCCL fields. Booleans accept `1/true/yes/on` and `0/false/no/off`.

## Process environment: `apply_environment()`

It sets these only where you have not already set them:

* NCCL (when `apply_nccl_env`): `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, `NCCL_CUMEM_ENABLE=0`
* `VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_ALLREDUCE_USE_FLASHINFER=0`
* `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`: the CPU budget (at most 4) divided by `tensor_parallel_size × pipeline_parallel_size`

**Return value:** a dict of the **NCCL variables it newly set**, and only those. The FlashInfer and thread variables are not listed; the dict is empty if you had already set the NCCL ones or `apply_nccl_env=False`.

**Existing values win.** A variable already in your environment is never overwritten, so a leftover value changes the tested setup silently. For example `NCCL_P2P_DISABLE=0` makes NCCL rely on peer access, which not every Kaggle VM has, and `VLLM_USE_FLASHINFER_SAMPLER=1` asks for FlashInfer, which this wheel does not ship. Unset such variables before starting, or restart the session. `ServerProcess` gives its child process the same NCCL and FlashInfer defaults under the same rule (not the thread variables).

## Properties and methods

| Name | Returns |
|---|---|
| `strategy` | the effective strategy string |
| `world_size` | `tensor_parallel_size × pipeline_parallel_size` |
| `is_experimental` | `True` for `pipeline_parallel` and `replica_parallel` |
| `validate()` | re-checks the object and raises on error |
| `as_dict()` | plain dict of all fields |
| `engine_kwargs()` | the keyword arguments handed to the engine |
| `StokastiskConfig.from_env(prefix="STOKASTISK_")` | builds a config from environment variables |

Invalid values raise `ConfigurationError`, and impossible layouts `UnsupportedParallelismError`, before any GPU work.

Model-by-model verdicts: the [compatibility matrix](https://stokastisk-ai.github.io/models/). Next: [The LLM engine](engine.md).
