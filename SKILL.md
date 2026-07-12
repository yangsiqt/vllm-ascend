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

## Historical BSND/PFA Prototype Benchmark

A reproducible benchmark helper was added for the competition performance
record. The first benchmark used the earlier BSND/PFA prototype path, which
dynamically quantized Q/K/V and ran without fallback:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
cd /root/vllm-ascend

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend:$PYTHONPATH \
  ASCEND_LAUNCH_BLOCKING=1 \
  python benchmarks/prefill_query_quant_benchmark.py \
  --model /mnt/moark-models/Qwen3-0.6B \
  --output-json benchmarks/results/prefill_query_quant_default_prefill_no_cache.json \
  --prompt-token-lengths 32 512 2048 \
  --warmup-iters 3 \
  --num-iters 10 \
  --max-model-len 4096 \
  --max-tokens 16 \
  --disable-chunked-prefill \
  --disable-prefix-caching

VLLM_VERSION=0.24.0 PYTHONPATH=/root/vllm:/root/vllm-ascend:$PYTHONPATH \
  ASCEND_LAUNCH_BLOCKING=1 \
  python benchmarks/prefill_query_quant_benchmark.py \
  --model /mnt/moark-models/Qwen3-0.6B \
  --output-json benchmarks/results/prefill_query_quant_enabled_prefill_no_cache.json \
  --prompt-token-lengths 32 512 2048 \
  --warmup-iters 3 \
  --num-iters 10 \
  --max-model-len 4096 \
  --max-tokens 16 \
  --disable-chunked-prefill \
  --disable-prefix-caching \
  --enable-prefill-query-quantization
```

Historical benchmark setup:

- Model: `/mnt/moark-models/Qwen3-0.6B`
- Device: `Ascend910B2C`, CANN `9.0.0`, `torch_npu==2.10.0`
- vLLM commit: `1f486d96a17303ce8db8e02be39545b2be338446`
- vLLM-Ascend commit: `8a68dd8cd933e71525770fec4ff87ce3bdff3c8a`
- `max_model_len=4096`, `max_tokens=16`, `max_num_seqs=1`, `block_size=128`
- `enable_chunked_prefill=False` and `enable_prefix_caching=False` to exercise
  dense `PrefillNoCache`.

Results:

| Prompt tokens | Default mean / median / p95 ms | Enabled mean / median / p95 ms | Mean delta | Note |
| --- | ---: | ---: | ---: | --- |
| 32 | 430.56 / 432.60 / 435.65 | 459.42 / 456.42 / 462.57 | +28.86 ms (+6.7%) | PrefillNoCache, no fallback |
| 512 | 440.32 / 440.07 / 444.30 | 462.59 / 463.69 / 468.63 | +22.26 ms (+5.1%) | PrefillNoCache, no fallback |
| 2048 | 462.09 / 460.49 / 469.13 | 477.09 / 477.81 / 484.23 | +15.00 ms (+3.2%) | PrefillNoCache, no fallback |

Historical interpretation:

- The parameter was functionally safe on a real dense model.
- On this float Qwen3-0.6B model, dynamic int8 Q/K/V quantization adds overhead,
  so the enabled path is slower. This is expected for a small non-FA-quant model
  because it pays quantization cost without the intended W8A8/FA-quant runtime
  benefit.
- The default production path was later changed to protected fallback because
  this BSND/PFA prototype is not a positive-performance candidate.

## Suggested PR Description

Summary:

- Add Ascend-side support for vLLM's
  `AttentionConfig.use_prefill_query_quantization` flag.
- Add guarded experimental dense prefill query-quant paths behind environment
  switches:
  `VLLM_ASCEND_PREFILL_Q_QUANT_FORCE_TND=1` and
  `VLLM_ASCEND_PREFILL_Q_QUANT_ALLOW_BSND_PFA=1`.
- Keep the default enabled behavior on protected fallback when CANN/torch_npu
  does not expose a supported dense query-only quant kernel.
- Add reproducible benchmark and operator-probe helpers for default vs enabled
  comparison and FIA/FIA v2 capability exploration.

Tests:

```text
python -m py_compile \
  vllm_ascend/quantization/utils.py \
  vllm_ascend/attention/attention_v1.py \
  vllm_ascend/attention/mla_v1.py \
  tests/ut/quantization/test_utils.py \
  tests/ut/attention/a2/test_attention_v1.py \
  tests/ut/attention/a2/test_mla_v1.py \
  benchmarks/prefill_query_quant_benchmark.py \
  benchmarks/attention_quant_op_probe.py \
  benchmarks/attention_quant_matrix_probe.py

git diff --check

python -m pytest tests/ut/attention/a2/test_attention_v1.py -q
# 30 passed
```

Model validation:

- Qwen3-0.6B default and enabled smoke passed during initial functional
  validation.
- `/root/Qwen3-8B-w8a8` default and enabled smoke passed with
  `quantization="ascend"`.
- 128-token Qwen3-8B-W8A8 default vs enabled benchmark no longer regresses
  because enabled uses protected fallback on this CANN 9.0.0 stack.

Known limitations:

- The enabled Qwen3-8B-W8A8 result is protected fallback, not real query-quant
  acceleration.
- On Ascend910B2C + CANN 9.0.0, TND query-only int8 and the scanned FIA/FIA v2
  quantized dense prefill combinations are not supported or not faster than BF16.
- MLA, C8, chunked prefill, cache-hit, and ordinary dense prefill currently
  fallback unless an explicit experimental environment switch is used.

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

## Qwen3-8B-W8A8 Protected 128-Token Benchmark

Short/mid-term performance work on 2026-07-12:

- Keep the public interface unchanged:
  `attention_config={"use_prefill_query_quantization": True}`.
- Default enabled behavior no longer uses the old BSND/PFA prototype path,
  because that path pads TND to BSND, dynamically quantizes Q/K/V, and was
  slower on Qwen3-8B-W8A8.
- Add a guarded experimental TND query-quant path behind
  `VLLM_ASCEND_PREFILL_Q_QUANT_FORCE_TND=1`.
- Keep the legacy BSND/PFA prototype available only behind
  `VLLM_ASCEND_PREFILL_Q_QUANT_ALLOW_BSND_PFA=1`.
- On Ascend910B2C with CANN 9.0.0, `npu_fused_infer_attention_score_v2`
  rejects TND query quantization for `query=int8, key/value=bf16`, and the
  operator documentation states TND does not support pseudo/full quantization.
  Therefore the safe default is warning + fallback to dense attention.

Validation:

```text
tests/ut/attention/a2/test_attention_v1.py
# 30 passed

/root/Qwen3-8B-w8a8 smoke with quantization="ascend" and
attention_config={"use_prefill_query_quantization": True}
# SMOKE_ENABLED_OK
```

128-token dense PrefillNoCache benchmark, Qwen3-8B-W8A8, warmup=5,
iters=30, max_tokens=16, chunked prefill and prefix caching disabled:

```text
default off: mean=315.790 ms, median=314.260 ms, p95=325.027 ms
enabled:     mean=309.111 ms, median=308.371 ms, p95=313.198 ms
delta:       mean=-2.11%, median=-1.87%, p95=-3.64%
```

Interpretation:

- The enabled result is protected fallback, not a real query-quant speedup.
- The short-term acceptance goal is met: enabling the parameter no longer causes
  the 128-token benchmark to regress.
- A real speedup on this hardware likely needs a non-TND quantized attention
  route or CANN/torch_npu kernel support for dense prefill query quantization.

## FIA/FIA v2 Quant Matrix Probe

Added:

```bash
benchmarks/attention_quant_matrix_probe.py
```

Fast exploration command:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
cd /root/vllm-ascend
PYTHONPATH=/root/vllm:/root/vllm-ascend:$PYTHONPATH \
  python benchmarks/attention_quant_matrix_probe.py \
  --seq-lens 128 512 \
  --warmup-iters 1 \
  --num-iters 3 \
  --output-json benchmarks/results/attention-quant-matrix-128-512-fast.json
```

Result on Ascend910B2C + CANN 9.0.0:

```text
seq=128: cases=82, ok=8, failed=74, candidates=0
best bf16: fia_BNSD_bf16 mean=0.094686 ms
best quant: fia_BNSD_all_i8_token mean=0.122425 ms, +29.30%

seq=512: cases=82, ok=8, failed=74, candidates=0
best bf16: fia_BNSD_bf16 mean=0.145669 ms
best quant: fia_BNSD_all_i8_token mean=0.156392 ms, +7.36%
```

No quantized FIA/FIA v2 candidate was at least 10% faster than the best BF16
baseline. Query-only int8 and C8/KV-int8 routes are rejected by the current
CANN/torch_npu operator constraints for dense prefill sequence lengths 128/512,
so no matrix candidate should be connected to the production path yet.
