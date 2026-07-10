# AI Development Record: use_prefill_query_quantization

## Task

Adapt vLLM Ascend for:

```bash
--attention-config '{"use_prefill_query_quantization": true}'
```

The goal is to consume vLLM's `AttentionConfig.use_prefill_query_quantization`
on Ascend and enable guarded prefill query quantization where the Ascend
attention path can safely support it.

## Implementation Strategy

- Use latest `vllm-project/vllm-ascend` main as the development base.
- Keep vLLM's public CLI/config unchanged; vLLM already defines
  `AttentionConfig.use_prefill_query_quantization`.
- Split the Ascend decision into two layers:
  - `use_prefill_query_quantization(vllm_config)`: user explicitly enabled the
    flag.
  - `enable_prefill_query_quantization(vllm_config, layer_name)`: the current
    Ascend quantization configuration/layer supports FA quantization.
- Add a guarded dense `PrefillNoCache` path:
  - pad vLLM's flattened TND prefill tensors to BSND,
  - dynamically quantize Q/K/V to int8,
  - call `torch_npu.npu_prompt_flash_attention`,
  - flatten the output back to TND.
- Keep unsupported MLA/C8/chunked prefill paths on the existing attention
  kernels and emit `warning_once` fallback messages instead of crashing.

## Model Strategy

- No model download is required for implementation and unit tests.
- First smoke test can use an existing small dense model such as
  `/mnt/moark-models/Qwen3-0.6B`.
- Real functional/performance validation should use an Ascend W8A8/ModelSlim
  model with `quant_model_description.json`, for example a small DeepSeek or
  Qwen W8A8 model when available.
- Large W8A8 models should be downloaded only after the code path and unit
  tests are stable.

## Validation Commands

```bash
python -m py_compile \
  vllm_ascend/quantization/utils.py \
  vllm_ascend/attention/attention_v1.py \
  vllm_ascend/attention/mla_v1.py \
  tests/ut/quantization/test_utils.py \
  tests/ut/attention/a2/test_attention_v1.py \
  tests/ut/attention/a2/test_mla_v1.py

git diff --check

python -m pytest tests/ut/quantization/test_utils.py::TestPrefillQueryQuantization -q
python -m pytest \
  tests/ut/attention/a2/test_attention_v1.py::TestAscendAttentionBackendImpl::test_forward_prefill_query_quantization_prefill_no_cache \
  tests/ut/attention/a2/test_attention_v1.py::TestAscendAttentionBackendImpl::test_forward_prefill_query_quantization_fallback \
  -q
python -m pytest \
  tests/ut/attention/a2/test_mla_v1.py::TestAscendMLAImpl::test_forward_prefill_query_quantization_fallback \
  -q
```

## Current Environment Note

Validated on the current Ascend host with:

- CANN runtime sourced from `/usr/local/Ascend/cann-9.0.0/set_env.sh`.
- `torch==2.10.0`, `torch_npu==2.10.0`, `torch.version.cann == 9.0.0`.
- `torch.npu.is_available() == True`, one visible Ascend 910B2C device.
- vLLM source at `/root/vllm`, checked out to
  `.github/vllm-main-verified.commit`:
  `1f486d96a17303ce8db8e02be39545b2be338446`.
- vLLM-Ascend source at `/root/vllm-ascend`, branch
  `feat/use-prefill-query-quantization-latest`.

Because `/root/vllm` is imported directly from source and has no generated
`vllm/_version.py`, UT commands set `VLLM_VERSION` manually. For the
main-verified vLLM commit, use a valid non-`0.23.0` value such as `0.24.0` so
vLLM-Ascend takes the main-compatible branch. Setting `VLLM_VERSION=0.23.0`
selects the release compatibility path and is not compatible with this vLLM
checkout.

Before running UTs, generate vLLM-Ascend build metadata:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
cd /root/vllm-ascend
VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend \
  python setup.py build_py
```

The following new UTs pass in the Ascend runtime:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
cd /root/vllm-ascend

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend \
  python -m pytest tests/ut/quantization/test_utils.py::TestPrefillQueryQuantization -q
# 3 passed

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend \
  python -m pytest \
  tests/ut/attention/a2/test_attention_v1.py::TestAscendAttentionBackendImpl::test_forward_prefill_query_quantization_prefill_no_cache \
  tests/ut/attention/a2/test_attention_v1.py::TestAscendAttentionBackendImpl::test_forward_prefill_query_quantization_fallback \
  -q
# 2 passed

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend \
  python -m pytest \
  tests/ut/attention/a2/test_mla_v1.py::TestAscendMLAImpl::test_forward_prefill_query_quantization_fallback \
  -q
# 1 passed
```

Basic NPU runtime validation also passes:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python - <<'PY'
import torch, torch_npu
print(torch.__version__, torch_npu.__version__, torch.version.cann)
print(torch_npu.npu.get_device_name(0), torch_npu.npu.get_soc_version())
for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
    print(dtype, torch.zeros((2, 3), dtype=dtype, device="npu"))
    print(dtype, torch.ones((2, 3), dtype=dtype, device="npu"))
PY
```

Related broader validation:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
cd /root/vllm-ascend

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend \
  python -m pytest \
  tests/ut/quantization/test_utils.py \
  tests/ut/attention/a2/test_attention_v1.py \
  tests/ut/attention/a2/test_mla_v1.py \
  -q
# 121 passed

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend \
  python -m pytest tests/ut/quantization -q
# 247 passed, 3 skipped, 6 failed
```

The 6 `tests/ut/quantization` failures are existing NPU operator/runtime
failures in this host, not failures in the new prefill query quantization tests.
They fail in operators such as `Cast`, `Transpose`, `Tile`, and
`WeightQuantBatchMatmul` with CANN dynamic kernel/binary lookup errors.

## Model Smoke Status

For model-level smoke tests, install the plugin entry points without compiling
custom kernels:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
cd /root/vllm-ascend
COMPILE_CUSTOM_KERNELS=0 VLLM_VERSION=0.24.0 \
  PYTHONPATH=/root/vllm:/root/vllm-ascend:$PYTHONPATH \
  python -m pip install -e . --no-deps --no-build-isolation
```

Keep the CANN Python path when running model tests:

```bash
PYTHONPATH=/root/vllm:/root/vllm-ascend:$PYTHONPATH
```

Do not overwrite it with only `/root/vllm:/root/vllm-ascend`, otherwise
`acl.so` from `/usr/local/Ascend/cann-9.0.0/python/site-packages` will be hidden.

The current host completes model smoke tests with `/mnt/moark-models/Qwen3-0.6B`.

Default path:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/mnt/moark-models/Qwen3-0.6B",
    trust_remote_code=True,
    max_model_len=128,
    max_num_seqs=1,
    gpu_memory_utilization=0.3,
    enforce_eager=True,
)
out = llm.generate(["Hello, my name is"],
                   SamplingParams(max_tokens=8, temperature=0.0))
print(out[0].outputs[0].text)
# Lina. I'm a 2
```

Prefill query quantization enabled:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/mnt/moark-models/Qwen3-0.6B",
    trust_remote_code=True,
    max_model_len=128,
    max_num_seqs=1,
    gpu_memory_utilization=0.3,
    enforce_eager=True,
    attention_config={"use_prefill_query_quantization": True},
)
out = llm.generate(["Hello, my name is"],
                   SamplingParams(max_tokens=8, temperature=0.0))
print(out[0].outputs[0].text)
# Lila. I'm a 2
```

The enabled run confirms that vLLM accepts
`AttentionConfig.use_prefill_query_quantization` and vLLM-Ascend can complete a
real dense-model generation with the parameter enabled.

## Historical Runtime Issue

An earlier host was blocked by a base runtime operator failure before model
weights were loaded:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
ASCEND_LAUNCH_BLOCKING=1 python - <<'PY'
import torch, torch_npu
print(torch.__version__, torch_npu.__version__, torch.version.cann)
print(torch.npu.is_available(), torch.npu.device_count())
torch.zeros((2, 3), dtype=torch.int32, device="npu")
PY
```

Observed failure:

```text
ZerosLikeKernelNpuOpApi.cpp:26 NPU function error: call aclnnInplaceZero failed
Parse dynamic kernel config fail
ZerosLike ADD_TO_LAUNCHER_LIST_AICORE failed
```

This also explains why the wider quantization NPU tests fail. Model smoke and
performance comparison should be resumed after the Ascend runtime can execute
basic NPU ops such as `torch.zeros(..., device="npu")`.

Additional runtime diagnosis on 2026-07-10:

- `npu-smi info` reports one visible `910B3` device with health `OK`.
- `torch_npu.npu.get_device_name(0)` reports `Ascend910B3`.
- `torch_npu.npu.get_soc_version()` reports `223`.
- `torch.empty((2, 3), device="npu")` succeeds, which means device visibility
  and basic allocation work.
- `torch.zeros((2, 3), device="npu")` and `torch.ones((2, 3), device="npu")`
  fail in basic AICore kernels before vLLM/model code is involved.

The installed OPP tree is incomplete for this 910B3 host:

```text
/usr/local/Ascend/cann-9.0.0/.../kernel/config/ascend910   files: 458
/usr/local/Ascend/cann-9.0.0/.../kernel/config/ascend910b  files: 4
/usr/local/Ascend/cann-9.0.0/.../kernel/ascend910          files: 11870
/usr/local/Ascend/cann-9.0.0/.../kernel/ascend910b         files: 18
```

There is no `zeros_like` json or binary under `ascend910b`, while the `ascend910`
tree does contain such files. A temporary experiment that symlinked
`ascend910/ops_legacy`, `ascend910/ops_math`, and `ascend910/ops_nn` into the
`ascend910b` tree changed the failure from missing kernel/config error `561103`
to AICore execution error `507015`. The symlinks were removed afterwards. This
confirms that reusing `ascend910` kernels is not a valid fix for this 910B3
environment.

Recommended environment fix:

1. Switch to a provider image that explicitly supports Ascend 910B3 with CANN
   9.0.0 and torch-npu 2.10.0, preferably an official vLLM-Ascend competition
   image if available.
2. Or ask the machine/image provider to reinstall/repair the full 910B3 CANN
   toolkit/OPP/op-plugin stack. The current installation has only a tiny
   `ascend910b/ops_oam` subset and is not sufficient for PyTorch NPU execution.
3. Before resuming model smoke or performance tests, verify:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python - <<'PY'
import torch, torch_npu
print(torch.__version__, torch_npu.__version__, torch.version.cann)
print(torch_npu.npu.get_device_name(0), torch_npu.npu.get_soc_version())
print(torch.zeros((2, 3), device="npu"))
print(torch.ones((2, 3), device="npu"))
PY
```
