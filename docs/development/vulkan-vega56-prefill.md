# Windows Vulkan prefill slowdown on Vega 56

## Symptom

On Radeon Vega 56 with the proprietary AMD Vulkan driver on Windows, long prompt prefill can become extremely slow when Flash Attention is enabled. The same model and GPU do not show the slowdown on Linux, and disabling Flash Attention avoids it.

## Evidence

The target Windows logs identify the scalar Flash Attention path as the main performance regression. With `llama-bench -p 8192`, FA on measured 389.63 t/s and FA off measured 1689.20 t/s. Vulkan timings show full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as the KV length approaches 8192. The device reports no matrix cores and no integer dot product. FA uses a scalar kernel, while non-FA attention uses separate tiled matmul and softmax kernels.

Pipeline statistics reported 256 VGPRs and 672 to 1920 bytes of scratch for some variants, consistent with register spilling. Build `79fb5c1` combined a 4x32 tile with custom split-K and measured 217.65 t/s with FA on versus 1707.43 t/s with FA off at 16384 tokens. Since both scheduling changes were combined, that result did not isolate either change.

Gemma 4 shares KV across layers and prunes non-output tokens before the shared layers. During long-prompt evaluation this can leave those layers with only a few query rows while scanning a long KV history. The scalar FA path caps tiles on Windows with AMD's proprietary GCN driver at 8 rows for head dimensions above 128 and 4 rows above 256. For KV lengths of at least 4096, it also forces the existing split-K reduction path so each workgroup scans no more than about 2048 KV entries, bounding long-running GPU work on Windows GCN.

For 512-wide heads, the fix extends the AMD Windows F16 u2 K/V load path (previously 256-only) and sets the GCN prefill tuning (`n_rows > 8`) to `d_split=16`, `block_rows=4`, `block_cols=16`, shared-memory K/V staging and 256 threads when the shader shared-memory check passes. For 256-wide heads (Qwen3.5 4B full-attention layers and Gemma 4 E2B sliding-window layers), prefill uses `d_split=16`, `block_rows=16`, `block_cols=32`, `row_split=8`, shared-memory K/V staging and 512 threads when the shared-memory and workgroup-limit checks pass. The same 16-row staged tile is extended to 128-wide heads (for example k2-Horizon 4B and nanbeige4.3 3B) with the same checks and fallback. The taller tile with staging halves repeated global K/V reads per token at long KV; 512-wide heads keep the 4-row tile because the 16-row tile exceeds Vega's shared-memory budget. A GQA prefill head-fold experiment was benchmarked and dropped: it reduced K/V reads but lost parallelism on Vega 56 and was slower at every measured prompt length.

Mask-block skip has additional shape constraints and may remain off for the pruned shared-layer workload. The exact Windows-versus-Linux driver/compiler difference is still unproven.

## Scope of the fix

The fix keeps `GGML_OP_FLASH_ATTN_EXT` on Vulkan and changes the Windows F16 vector-load workaround, scalar tile sizing, bounded split-K scheduling, and quantized matmul large-tile selection for Windows with AMD's proprietary GCN driver. It does not fall back to CPU. GCN 512-wide heads use the 4-row staging tuning, and 256-wide and 128-wide heads use the 16-row / 8-subgroup staging tuning only when shared memory and workgroup limits fit; otherwise the previous tuning is kept. Other architectures and drivers keep their existing behavior. Temporary environment overrides and debug switches from the experiments were removed.

## Quantized matmul large-tile follow-up

After the FA fix made FA on/off performance close, Qwen3.5 4B prefill was still dominated by quantized GEMM. On Windows AMD proprietary GCN, `ggml_vk_amd_large_tile_supported()` previously enabled large tiles only for GCN under RADV; Windows therefore used only the medium 64x64 tile for Q4_K/Q5_K/Q6_K/Q8_0. The final configuration enables the large tile for those types on Windows AMD proprietary GCN with:

```text
l_warptile_mmq = { 512, 128, 128, 32, 64, 32, 2, 2, 8, 1, 64 }
l_mmq_wg_denoms = { 128, 128, 1 }
```

This is a 128x128x32 tile with 512 threads, `WM=64`, `WN=32`, `WMITER=2`, `TM=2`, `TN=8`. Tested alternatives included 128x128 tiles with 128/256/512/1024 threads, rectangular 128x64/64x128/128x256/256x128 tiles, and WM/WN/TM/TN variants; the 512-thread TM2 layout was fastest and did not need the `-ub 2048` adjustment (Qwen3.5 4B Q6_K pp8192: `805.16 t/s` at ub1024 vs `806.95 t/s` at ub2048).

| Model / test | Before | After | Gain |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q6_K pp2048 | 553.69 | 928.33 | +67.7% |
| Qwen3.5 4B Q6_K pp4096 | 538.57 | 879.68 | +63.3% |
| Qwen3.5 4B Q6_K pp8192 | 511.42 | 805.16 | +57.4% |
| Qwen3.5 4B Q4_K_XL pp8192 | 516.76 | 820.72 | +58.8% |
| Gemma 4 E2B Q4_K_XL pp4096 | 2498.57 | 3870.18 | +54.9% |
| Qwen3.5 0.8B Q8_0 pp4096 | 3109.55 | 3928.38 | +26.3% |
| k2-Horizon 4B Q4_K_M pp4096 | 404.35 | 609.39 | +50.7% |
| nanbeige4.3 3B Q4_K_M pp4096 | 236.69 | 346.41 | +46.4% |

Perplexity on the same local README corpus matched baseline within 0.001% relative difference. The final code contains no environment-variable experiment switches.

## Additional profiling and FA follow-up

Built-in `GGML_VK_PERF_LOGGER=1` profiling of Qwen3.5 4B Q6_K pp8192 after the matmul tile change showed roughly `MUL_MAT 75%`, `FLASH_ATTN_EXT 17.6%`, `GATED_DELTA_NET 3.4%`, and under 4% for norm/GLU/elementwise; in the last KV chunk FA was about 29%. Therefore the next iteration targeted FA rather than GDN.

Changes kept:

- Enable `mask_opt` on Windows GCN for 256/128-wide heads (remove the GCN architecture guard), skipping mask loads/barriers on fully visible causal blocks.
- Restrict the forced scalar FA split-K bound to `KV > 16384` instead of `KV >= 4096`; natural split-K works better up to 16K, while the bound remains for very long-context driver safety.
- Enable the F16 matmul large tile on Windows GCN proprietary with `l_warptile = { 256, 128, 128, 16, 64, 64, 2, 4, 4, 1, 64 }`.

Experiments that did not help and were reverted: FA tile variants (8/16 rows, 8/16/32 columns, d_split 8/16/32, 256/512 threads, `q_in_regs`); f16x2 packed QK dot via `ACC_F16` + `dot_product_v2`; f32 accumulation; quantized matmul `BK=16/64`.

Final combined Vega 56 results: Qwen3.5 4B Q6_K pp2048 `923.5 -> 936.3 t/s`, pp4096 `872.9 -> 894.7 t/s`, pp8192 `799.0 -> 820.3-828.6 t/s`, pp16384 `688.8 -> 705.5 t/s`; k2-Horizon 4B pp4096 `599.0 -> 647.0 t/s`; nanbeige4.3 3B pp4096 `341.3 -> 367.0 t/s`; Qwen3.5 0.8B pp4096 `3877.9 -> 3954.2 t/s`; Gemma 4 E2B within noise. PPL matched baseline exactly (Qwen3.5 4B 5.7729, Gemma 4 E2B 11.3278, nanbeige4.3 3B 8.9008).

## Decode optimization

Decode profiling of Qwen3.5 4B Q4_K_XL showed `MUL_MAT_VEC` at ~83%, norm ~6.6%, elementwise/copy ~4.7%, GDN/SSM ~3.4%, and FA ~1.3% at short context. On `llama-server`, decode was ~51 t/s at 2K, ~46 t/s at 8K, and ~44 t/s at 20K context; at 8K FA was ~6.5% (1.53 ms) per token.

Kept changes:

- GCN `rm_iq = rm_kq` (4 rows per workgroup instead of 8) for IQ-quantized decode matvec.
- Hoist activation B loads out of the row loop in `mul_mat_vec_q4_k.comp`, `mul_mat_vec_q5_k.comp`, `mul_mat_vec_q6_k.comp`, and `mul_mat_vec_iq4_xs.comp`.
- Remove the Q6_K per-row shared-memory scale cache and `barrier()`; load scales directly.

Rejected: large workgroups, other row counts, quantized q8_0 KV cache (slower at 20K), model-side lm_head re-quantization, norm/CPY/GLU fusion.

Qwen3.5 4B Q4_K_XL `tg128/tg256`: `55.7-56.2 -> 57.7-57.8 t/s` (+2.7~3.7%). Other models: Gemma 4 E2B `72.6 -> 72.9`, Qwen3.5 0.8B `126.9 -> 128.0`, k2-Horizon `59.2 -> 61.3`, nanbeige4.3 `42.8 -> 43.0 t/s`. Batch-1 PPL matched baseline (`5.0951`).

## Validation status

Validated on a Radeon RX Vega with the AMD proprietary Vulkan driver. Gemma 4 E2B Q4_K, `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`:

| KV cache | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | --- | --- | --- |
| f16 | `311a3ae` (before) | 1947.18 | 1513.35 | 1041.47 |
| f16 | `e8f1937` (after) | 2698.02 | 2589.57 | 2270.83 |
| q8_0 | `311a3ae` (before) | 1963.91 | 1505.83 | 1044.22 |
| q8_0 | `e8f1937` (after) | 2677.46 | 2563.16 | 2274.09 |

FA-disabled f16 prefill measured 2377.66 t/s at 8192 tokens in an earlier run.

Qwen3.5 4B Q4_K, `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -ctk q8_0 -ctv q8_0` before and after the 256-wide tuning, with an FA-disabled f16 reference:

| KV cache | Build | pp2048 | pp4096 | pp8192 | pp12288 | pp16384 | pp20272 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q8_0 | `ac3ea34` (before) | 557.03 | 525.70 | 479.83 | 440.52 | 407.50 | 380.27 |
| q8_0 | `e8f1937` (after) | 569.75 | 549.66 | 518.99 | 495.29 | 471.98 | 449.73 |
| f16 | FA off reference | 561.37 | 549.60 | 527.57 | 510.93 | 487.82 | 468.85 |

128-wide head A/B, `llama-bench -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`:

| Model | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| k2-Horizon 4B Q4_K_M | `0de2896` (before) | 416.56 | 312.81 | 226.79 |
| k2-Horizon 4B Q4_K_M | `ba2f625` (after) | 469.53 | 406.04 | 319.72 |
| nanbeige4.3 3B Q4_K_M | `0de2896` (before) | 243.40 | 191.14 | 128.62 |
| nanbeige4.3 3B Q4_K_M | `ba2f625` (after) | 277.46 | 235.72 | 184.11 |

Q8_0 KV at 8192 tokens measured 319.06 t/s for k2-Horizon 4B and 183.61 t/s for nanbeige4.3 3B on `ba2f625`. Regression checks stayed within noise: Gemma 4 E2B f16 FA-on pp8192 2259.73 t/s (previously 2273.37), Qwen3.5 4B q8_0 pp8192/pp16384 518.97/470.46 t/s (previously 518.99/471.98).

Perplexity with FA on matched FA off closely on the 512-token 4-chunk local corpus: Gemma 4 E2B 74.2610 vs 74.4031, Qwen3.5 4B 6.2984 vs 6.2821.

## Reproducing the cache and prefill comparison

Run the same Vulkan build and model for both commands, with other GPU workloads closed. Adjust the prompt lengths to fit the model's context:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-f16.log
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-q8.log
```

`llama-bench` expects a number or numeric range for `-ngl`; it does not accept `all`. A high numeric value such as `99` requests offload of all available layers.

Compare prompt-processing tokens per second and the reported KV-cache size and K/V breakdown in each log. Record peak dedicated GPU memory from Task Manager or AMD metrics while each run is active. The Q8 cache may reduce memory use, but on Vega 56 it is not guaranteed to improve prefill speed.

## Validation limits

The results above are from the target Windows Vega 56 system with the AMD proprietary Vulkan driver. A Linux Vulkan build cannot validate Windows proprietary-driver behavior or shader compilation results.
