# GPU lab results: DGX Spark (GB10), 2026-12-02

Raw output of the lab on one machine. The post discusses these numbers in Section 5, Steps 6-8.

## python lab.py report

```text
{
  "gpu": "NVIDIA GB10",
  "torch": "2.14.0+cu130",
  "cuda": "13.0",
  "vllm": "0.34.0",
  "revisions": {
    "w4a16": "4da05a8edb55c6046cce958586c33b61da07bb79",
    "bf16": "b968826d9c46dd6066d109eabc6255188de91218",
    "w8a8": "220b46e3b2180893580a4454f21f22d3ebb187d3",
    "w4a4": "312e3de703471d60194c6a5cd513e06f4316ee28"
  }
} 


## Weight precision (baseline: bf16)

| config | weights GiB | c1 TPOT ms | c32 out tok/s | 8K TTFT ms | prefill tok/s |
|---|---|---|---|---|---|
| bf16 | 15.27 | 66.5 | 377 | 2,105 | 3,891 |
| w4a16 | 5.71 | 22.5 | 710 | 2,414 | 3,393 |
| w8a8 | 8.85 | 44.9 | 613 | 1,382 | 5,929 |
| w4a4 | 5.98 | 28.3 | 862 | 967 | 8,471 |
| w4a16-gptq | 5.68 | 22.5 | 701 | 2,395 | 3,420 | 

| config | GSM8K % | GSM8K Δ pp [95% CI] (+won/-lost) | retrieval % | retrieval Δ pp [95% CI] (+won/-lost) |
|---|---|---|---|---|
| bf16 | 93.0 | baseline | 96.7 | baseline |
| w4a16 | 92.8 | -0.2 [-2.4, +2.0] (+14/-15) | 93.3 | -3.3 [-8.3, +0.0] (+0/-2) |
| w8a8 | 92.6 | -0.4 [-2.2, +1.4] (+9/-11) | 91.7 | -5.0 [-11.7, +0.0] (+0/-3) |
| w4a4 | 92.0 | -1.0 [-3.0, +1.0] (+11/-16) | 76.7 | -20.0 [-30.0, -10.0] (+0/-12) |
| w4a16-gptq | 93.6 | +0.6 [-1.2, +2.4] (+12/-9) | 93.3 | -3.3 [-10.0, +3.3] (+1/-3) |

## KV-cache precision (baseline: kv-bf16)

| config | KV dtype | attention | KV tokens | 8.3K requests that fit | long-c16 out tok/s | long-c16 median TTFT s | 8K TTFT ms | c1 TPOT ms |
|---|---|---|---|---|---|---|---|---|
| kv-bf16 | bfloat16 | TRITON_ATTN | 21,824 | 2 | 17.8 | 103.0 | 2,537 | 67.6 |
| kv-fp8 | fp8_per_token_head | TRITON_ATTN | 42,304 | 5 | 22.6 | 62.6 | 3,545 | 67.8 |
| kv-int4 | int4_per_token_head | TRITON_ATTN | 82,240 | 9 | 26.1 | 40.3 | 3,691 | 69.7 |
| kv-nvfp4 | nvfp4 | FLASHINFER | 77,632 | 9 | 39.6 | 26.5 | 2,152 | 68.1 |
| kv-tq4 | turboquant_4bit_nc | FLASH_ATTN+TURBOQUANT | 63,488 | 7 | 28.7 | 39.5 | 2,240 | 69.1 | 

| config | GSM8K % | GSM8K Δ pp [95% CI] (+won/-lost) | retrieval % | retrieval Δ pp [95% CI] (+won/-lost) |
|---|---|---|---|---|
| kv-bf16 | 94.2 | baseline | 96.7 | baseline |
| kv-fp8 | 93.0 | -1.2 [-2.8, +0.4] (+5/-11) | 93.3 | -3.3 [-8.3, +0.0] (+0/-2) |
| kv-int4 | 92.6 | -1.6 [-3.6, +0.2] (+8/-16) | 93.3 | -3.3 [-8.3, +0.0] (+0/-2) |
| kv-nvfp4 | 93.4 | -0.8 [-2.6, +1.0] (+9/-13) | 50.0 | -46.7 [-60.0, -33.3] (+1/-29) |
| kv-tq4 | 92.8 | -1.4 [-3.2, +0.4] (+8/-15) | 91.7 | -5.0 [-13.3, +1.7] (+1/-4) |

## Weights and KV combined (baseline: w4a16+kv-bf16)

| config | KV dtype | attention | KV tokens | 8.3K requests that fit | long-c16 out tok/s | long-c16 median TTFT s | 8K TTFT ms | c1 TPOT ms |
|---|---|---|---|---|---|---|---|---|
| w4a16+kv-bf16 | bfloat16 | TRITON_ATTN | 21,824 | 2 | 27.2 | 68.7 | 2,791 | 22.4 |
| w4a16+kv-fp8 | fp8_per_token_head | TRITON_ATTN | 42,304 | 5 | 26.8 | 55.3 | 3,763 | 22.5 | 

| config | GSM8K % | GSM8K Δ pp [95% CI] (+won/-lost) | retrieval % | retrieval Δ pp [95% CI] (+won/-lost) |
|---|---|---|---|---|
| w4a16+kv-bf16 | 92.6 | baseline | 93.3 | baseline |
| w4a16+kv-fp8 | 93.6 | +1.0 [-0.8, +3.0] (+14/-9) | 90.0 | -3.3 [-8.3, +0.0] (+0/-2) |

Noise floor, kv-bf16 vs bf16 (same precision, different attention kernel): GSM8K +1.2 [+0.4, +2.2] (+6/-0), retrieval +0.0 [+0.0, +0.0] (+0/-0)
```

## python lab.py profile bf16 w4a16 w8a8 w4a4

```text
bf16: 68.4 ms per token end to end, 67.8 ms of GPU kernels (99%)
  ms/token  share  kernel
     50.87    75%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bflo
     10.21    15%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bflo
      4.88     7%  kernel_cutlass_kernel_vllmmodel_executorkernelslinearcute_dsl_skinny_gemmCuteSkinnyGemm_object_at__tensorptrbf
      0.49     1%  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(cutlass_80_wmma_te
      0.46     1%  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8>(cutlass_80_wmma_te
      0.23     0%  void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::bfloat16_
      0.18     0%  void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::b
      0.11     0%  void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(__nv_bflo
      0.07     0%  triton_red_fused_fused_add_rms_norm_2
      0.06     0%  triton_red_fused_fused_add_rms_norm_0
      0.06     0%  triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4
      0.06     0%  triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3
w4a16: 23.0 ms per token end to end, 22.4 ms of GPU kernels (98%)
  ms/token  share  kernel
     14.76    66%  void marlin::Marlin<1125899906909960l, 1125899906843648l, 1125899906909960l, 1125899906909960l, 256, 1, 8, 8, 
      6.76    30%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bflo
      0.23     1%  void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::bfloat16_
      0.18     1%  void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::b
      0.12     1%  triton_red_fused_fused_add_rms_norm_marlin_gemm_0
      0.08     0%  void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(__nv_bflo
      0.07     0%  triton_red_fused_fused_add_rms_norm_marlin_gemm_2
      0.07     0%  triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4
      0.06     0%  triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3
      0.03     0%  triton_poi_fused_marlin_gemm_mul_silu_slice_1
      0.03     0%  memcpy32_post
      0.01     0%  void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::native::index_kernel_impl<a
w8a8: 44.2 ms per token end to end, 43.6 ms of GPU kernels (99%)
  ms/token  share  kernel
     25.80    59%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 1u, 4096u, 128u, 128u, 1u, 128u, 16u, 64u, 64u, 64u, 0u, 10u,
      9.41    22%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 1u, 12288u, 128u, 128u, 1u, 128u, 16u, 64u, 64u, 64u, 0u, 10u
      6.71    15%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bflo
      0.40     1%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 8u, 4096u, 128u, 128u, 1u, 128u, 16u, 64u, 64u, 64u, 0u, 10u,
      0.23     1%  void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::bfloat16_
      0.21     0%  void per_token_group_quant_8bit_packed_register_kernel<c10::BFloat16, c10::Float8_e4m3fn, 128, 16, 1>(c10::BFl
      0.18     0%  void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::b
      0.16     0%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 8u, 12288u, 128u, 128u, 1u, 128u, 16u, 64u, 64u, 64u, 0u, 10u
      0.11     0%  void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(__nv_bflo
      0.07     0%  triton_red_fused_fused_add_rms_norm_per_token_group_fp8_quant_packed_2
      0.07     0%  triton_red_fused_fused_add_rms_norm_per_token_group_fp8_quant_packed_0
      0.07     0%  triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4
w4a4: 28.8 ms per token end to end, 28.2 ms of GPU kernels (98%)
  ms/token  share  kernel
      8.74    31%  _ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10collective13CollectiveMma
      6.85    24%  _ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10collective13CollectiveMma
      6.69    24%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bflo
      4.50    16%  _ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10collective13CollectiveMma
      0.24     1%  void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::bfloat16_
      0.20     1%  void vllm::cvt_fp16_to_fp4<__nv_bfloat16, false, false>(int, int, int, int, __nv_bfloat16 const*, float const*
      0.18     1%  void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::b
      0.16     1%  void vllm::silu_mul_cvt_fp16_to_fp4<__nv_bfloat16, false>(int, int, int, int, int, __nv_bfloat16 const*, float
      0.12     0%  triton_red_fused_fused_add_rms_norm_scaled_fp4_quant_0
      0.08     0%  void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(__nv_bflo
      0.07     0%  _ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5tupleIJiiiiEEENS1_10collective13CollectiveMma
      0.07     0%  triton_red_fused_fused_add_rms_norm_scaled_fp4_quant_1
```

## python calibrate.py (log tail)

```text
calibrate exit 0 after 1031 s
```

## Extra numbers quoted in the post

Run from the lab directory with the vLLM environment, after `lab.py run`. "Prose instead of codes"
means the reply contains a word, i.e. the model ignored "Reply with only the two codes" and ran out
of its 32-token budget before giving them.

```python
import json, re
from pathlib import Path
from transformers import AutoTokenizer
import quality

tok = AutoTokenizer.from_pretrained("models/bf16")
CONFIGS = ["bf16", "w4a16", "w8a8", "w4a4", "w4a16-gptq", "kv-bf16", "kv-fp8", "kv-int4",
           "kv-nvfp4", "kv-tq4", "w4a16+kv-bf16", "w4a16+kv-fp8"]

def misses(name, task):
    rows = [json.loads(line) for line in open(f"results/{name}/{task}.jsonl")]
    return [r for r in rows if not quality.is_correct(task, r["reply"], r["answer"])]

print("config         c32 out tok/s  long-c16 TPOT ms  GSM8K misses (cut off at 512 tokens)"
      "  retrieval misses (wrong code / prose instead of codes)")
for name in CONFIGS:
    bench = json.loads(Path(f"results/{name}/summary.json").read_text())["bench"]
    gsm, ret = misses(name, "gsm8k"), misses(name, "retrieval")
    cut = sum(len(tok(r["reply"], add_special_tokens=False)["input_ids"]) >= 512 for r in gsm)
    prose = sum(bool(re.search(r"[A-Za-z]{3}", r["reply"])) for r in ret)
    print(f"{name:14s} {bench['decode-c32']['output_throughput']:13.0f}  "
          f"{bench['long-c16']['median_tpot_ms']:16.1f}  {len(gsm):12d} ({cut:2d})"
          f"{len(ret):34d} ({len(ret) - prose} / {prose})")
```

```text
config         c32 out tok/s  long-c16 TPOT ms  GSM8K misses (cut off at 512 tokens)  retrieval misses (wrong code / prose instead of codes)
bf16                     377              87.2            35 (14)                                 2 (2 / 0)
w4a16                    710              48.5            36 (13)                                 4 (4 / 0)
w8a8                     613              60.3            37 (10)                                 5 (5 / 0)
w4a4                     862              42.6            40 (15)                                14 (9 / 5)
w4a16-gptq               701              49.0            32 ( 9)                                 4 (4 / 0)
kv-bf16                  367              91.9            29 ( 8)                                 2 (2 / 0)
kv-fp8                   368             177.4            35 (13)                                 4 (4 / 0)
kv-int4                  346             291.9            37 ( 6)                                 4 (4 / 0)
kv-nvfp4                 378             192.4            33 (11)                                30 (11 / 19)
kv-tq4                   337             207.0            36 (11)                                 5 (4 / 1)
w4a16+kv-bf16            708              51.9            37 ( 9)                                 4 (4 / 0)
w4a16+kv-fp8             726             145.2            32 (10)                                 6 (6 / 0)
```
