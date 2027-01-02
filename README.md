# llama.cpp Vega 56 Windows Vulkan Fix

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>A focused fix for Windows Vega 56 Vulkan Flash Attention prefill stalls</b>

[简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this fork

This repository is a focused fix derived from the official [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). It targets severe long-prompt prefill slowdowns on Windows with a Radeon RX Vega 56, AMD's proprietary Vulkan driver, and Flash Attention enabled. It is not a new inference engine and it is not the official llama.cpp repository; apart from the changes listed below, it continues to use upstream llama.cpp.

The repository keeps three branches:

- `master` — upstream-aligned reference branch tracking `ggml-org/llama.cpp`. Currently synced to upstream master `38004c66c115636ed1c281e4f0d941f1da4bd963` (2027-01-02).
- `fix/vulkan-gcn-fa-prefill` — default branch, based directly on `master`, containing the general Windows AMD proprietary Vulkan GCN fix and Vega 56 prefill/decode tuning for 128-, 256-, and 512-wide heads.
- `prism/vulkan-gcn-fa-prefill` — Prism fork maintenance branch. Upstream source is `PrismML-Eng/llama.cpp` branch `prism` (currently synced to `052d48e208a21802e818d84de66bf20f2f1f4860`, 2026-12-30); the same Vega 56 fixes and optimizations are ported on top. See `README.md` on that branch for its upstream attribution and porting notes.

The guiding rule for `fix/vulkan-gcn-fa-prefill` is **minimal diff against `master`**: all non-Vulkan-GCN code stays aligned with upstream. The only code differences against `master` are Windows AMD proprietary Vulkan GCN prefill/decode tuning in:

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp`

README files, the Windows build workflows, and the investigation note are the only other differences. Future agents/developers: see [Syncing upstream and porting](#syncing-upstream-and-porting-to-all-branches) for the complete update/port procedure and current verification checklist.

## Why this fix exists

### Original symptoms

On Windows with a Radeon RX Vega 56 using AMD's proprietary Vulkan driver, enabling Flash Attention (`-fa on`) could make long-prompt prefill stall or become extremely slow. Throughput fell abnormally as the prompt grew, and some long dispatches could hit Windows GPU timeouts or cause the UI to stutter. The same machine did not show the problem on Linux, and turning Flash Attention off avoided the stalls.

The issue is specific to the Vulkan **scalar** Flash Attention path for large K/V head dimensions. It is not model parameter overflow, KV cache value overflow, or a general lack of GPU memory.

### Technical cause

The Vega 56 reports `matrix cores: none` and `int dot: 0`. Because it has no matrix cores and no integer dot product, Vulkan cannot use the cooperative-matrix Flash Attention paths; it falls back to the scalar shader (`FA_SCALAR`). The non-FA path, by contrast, uses separate tiled matmul and softmax kernels.

The scalar shader had several problems on Windows GCN:

1. **Repeated global K/V reads.** A workgroup processes a tile of query rows, but without shared-memory staging every row group reads the same K/V blocks from global memory again. At long KV lengths this dominates memory traffic.
2. **Small/unsuitable tiles.** Large head dimensions (256 or 512) used tiles that made the workload slow and could spill registers. Pipeline statistics showed 256 VGPRs and non-zero scratch memory for some variants, consistent with register spilling.
3. **Long-running workgroups.** For large heads and KV lengths at least 4096, a single workgroup could scan a very long KV range serially, causing uneven GPU work and long dispatch times.
4. **AMD Windows F16 vector load issue.** AMD's proprietary Windows Vulkan driver splits an `f16vec4` SSBO read into four separate 16-bit loads. That makes F16 K/V loading slower than necessary.
5. **Shared-memory limit.** Vega reports only 32 KiB of compute shared memory. A 16-row shared-memory-staged tile that works for 256-wide heads does not fit for 512-wide heads. Trying to use the 16-row configuration for 512-wide heads caused a regression, so 512-wide heads must keep a 4-row configuration.

Model architectures amplify these problems in different ways:

- Gemma 4 E2B has 512-wide and 256-wide heads, shared KV across layers, and prunes non-output tokens before shared layers. That can produce a long-KV dispatch with very few query rows.
- Qwen3.5 4B has 256-wide heads in its full-attention layers.
- k2-Horizon 4B and nanbeige4.3 3B use 128-wide GQA heads, with many query heads and full attention layers. nanbeige also uses `num_loops=2`, so its 22 physical layers become 44 logical attention layers in the KV cache and graph.
- Spark and ternary-Bonsai use 256-wide heads and already benefit from the 256-wide rule.
- Long-context prefill on full-attention models still gets slower with context because attention work grows quadratically; the fix target is kernel inefficiency, not eliminating the mathematical `O(N^2)` cost.

## Solution overview

The fix is **shape-based and capability-based, not model-name-based**. The code never checks for a model architecture name. It selects a scalar prefill configuration from head dimensions, subgroup size, shared-memory budget, and workgroup limits, and falls back to the previous configuration if any check fails.

All changes are guarded to Windows (`_WIN32`), AMD's proprietary Vulkan driver, and `AMD_GCN`. Linux, other GPU vendors, other AMD architectures (RDNA), non-scalar paths, and non-F16 cache types keep their existing behavior. Attention remains on the Vulkan GPU; nothing falls back to CPU.

### 1. Windows GCN scalar FA row caps

For Windows AMD proprietary GCN scalar FA:

- Head dimension above 256: cap tile rows at 4.
- Head dimension above 128: cap tile rows at 8.
- Smaller heads: keep the existing row count.

This limits register pressure and prevents the slowest large-row variants.

### 2. Shape-based prefill tile and shared-memory staging

During prefill (`n_rows > 8`) on subgroup size 64 devices:

| Head width | Tile configuration | Workgroup | Guard |
| --- | --- | --- | --- |
| 128 to 256 | `d_split=16`, `block_rows=16`, `block_cols=32`, `row_split=8`, shared-memory K/V staging | `subgroup_size * 8` (512 threads) | head dims multiple of 64, workgroup limits, shared-memory check |
| Above 256 (512-wide) | `d_split=16`, `block_rows=4`, `block_cols=16`, `row_split=4` (unchanged), shared-memory K/V staging | `subgroup_size * 4` (256 threads) | head dims multiple of 64, shared-memory check |

The 128-wide and 256-wide rules share the same 16-row / 8-subgroup / 32-column / staged configuration. This is why models such as k2-Horizon 4B and nanbeige4.3 3B improved after a small generic extension instead of dedicated per-model code.

The 16-row tile with staging reduces repeated global K/V reads across row groups. For 512-wide heads the 16-row tile does not fit in Vega's 32 KiB shared-memory budget, so the fix deliberately keeps the 4-row configuration. Do not change the 512-wide path to 16 rows: it regresses performance.

If a tuning configuration fails its guards, the previous tuning is restored. This makes the change safe on unexpected shapes and drivers.

### 3. Bounded split-K and staggered scratch allocation

For Windows AMD proprietary GCN scalar FA with head dimension above 128 and KV length at least 4096:

- Raise `split_k` so each workgroup scans at most about 2048 KV entries.
- Round the split-K scratch buffer up in 16 MiB steps when it fits in the device buffer range, avoiding repeated buffer rebuilds at every KV threshold.

This bounds long-running GPU work and removes allocation/synchronization stutter without changing attention math.

### 4. AMD Windows F16 `uvec2` K/V load workaround

For scalar F16 attention with exactly 256-wide or 512-wide heads on Windows AMD GCN:

- `ggml-vulkan.cpp` adds pipeline flag `FA_FLAG_AMD_WINDOWS_F16_U2` (bit 32768) for `amd_windows_scalar_f16`.
- `flash_attn_base.glsl` exposes it as `AMD_WINDOWS_F16_U2`.
- `flash_attn.comp` adds `uvec2` views of the K/V buffers (`KU2`, `VU2`) and unpacks them with `unpackFloat2x16`/`unpackHalf2x16` through `fa_load_k4()` and `fa_load_v4()` instead of reading `f16vec4`.

The 128-wide path does not use this U2 variant; its gain comes from the 16-row staged tile and split-K scheduling.

### 5. Windows GCN quantized matmul large tile

After the Flash Attention fix made FA on/off performance close, the remaining Qwen3.5 4B prefill bottleneck was quantized matmul. On Windows AMD proprietary GCN, `ggml_vk_amd_large_tile_supported()` previously allowed large tiles only for GCN under RADV, so Windows used only the medium 64x64 tile for Q4_K/Q5_K/Q6_K/Q8_0 prefill GEMMs.

The fix enables the large quantized matmul tile for these types on Windows AMD proprietary GCN and selects:

```text
l_warptile_mmq = { 512, 128, 128, 32, 64, 32, 2, 2, 8, 1, 64 }
l_mmq_wg_denoms = { 128, 128, 1 }
```

This is a 128x128x32 tile with 512 threads (8 wave64 warps), `WM=64`, `WN=32`, `WMITER=2`, `TM=2`, `TN=8`. It keeps the existing quantized matmul shader (no integer dot or cooperative matrices on Vega 56), but uses lower per-thread accumulator pressure and higher wave occupancy. A/B sweeps over 128x128 tiles with 128/256/512/1024 threads, 128x64/64x128/128x256/256x128 tiles, and WM/WN/TM/TN layouts found the 512-thread TM2 layout fastest on Qwen3.5 4B. This optimization is separate from the scalar FA tuning above and keeps working with both `-fa on` and `-fa off`.

### 6. Follow-up tuning: FA mask-opt, split-K bound, and F16 large tile

Built-in `GGML_VK_PERF_LOGGER=1` profiling on Qwen3.5 4B Q6_K pp8192 after the matmul change showed approximately: `MUL_MAT 75%`, `FLASH_ATTN_EXT 17.6%`, `GATED_DELTA_NET 3.4%`, and norm/GLU/elementwise under 4% (with FA reaching ~29% in the final KV chunk). Follow-up A/B tests produced three additional general Windows GCN improvements:

- **Enable `mask_opt` for 256/128-wide GCN heads**: the previous GCN guard restricted mask block skipping to >256-wide heads; removing that guard avoids mask loads and barriers on fully visible causal blocks.
- **Relax forced split-K**: the Windows GCN scalar FA split-K bound now applies only when `KV > 16384` instead of `KV >= 4096`, avoiding split-K resolve overhead up to 16K context while still bounding very long scans for driver safety.
- **F16 large matmul tile**: `l_warptile = { 256, 128, 128, 16, 64, 64, 2, 4, 4, 1, 64 }` is enabled for F16 weights on Windows AMD proprietary GCN alongside the quantized 512-thread tile.

FA tile variants (8/16 rows, 8/16/32 columns, d_split 8/16/32, 256/512 threads, `q_in_regs`), packed f16x2 QK dot (`ACC_F16` + `dot_product_v2`) and f32 accumulation were tested and did not improve speed; quantized matmul `BK=16/64` regressed (`BK=32` remains best). Combined results on the Vega 56:

| Model / test | Before | After | Change |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q6_K pp2048 | 923.5 t/s | **936.3 t/s** | **+1.4%** |
| Qwen3.5 4B Q6_K pp4096 | 872.9 t/s | **894.7 t/s** | **+2.5%** |
| Qwen3.5 4B Q6_K pp8192 | 799.0 t/s | **820.3-828.6 t/s** | **+2.7-3.7%** |
| Qwen3.5 4B Q6_K pp16384 | 688.8 t/s | **705.5 t/s** | **+2.4%** |
| k2-Horizon 4B Q4_K_M pp4096 | 599.0 t/s | **647.0 t/s** | **+8.0%** |
| nanbeige4.3 3B Q4_K_M pp4096 | 341.3 t/s | **367.0 t/s** | **+7.5%** |
| Qwen3.5 0.8B Q8_0 pp4096 | 3877.9 t/s | **3954.2 t/s** | **+2.0%** |
| Gemma 4 E2B Q4_K_XL pp4096 | within noise | within noise | no regression |

Perplexity after the follow-up matched baseline exactly on the local corpus: Qwen3.5 4B `5.7729`, Gemma 4 E2B `11.3278`, nanbeige4.3 3B `8.9008`.

### 7. Decode optimization and long-context profiling

Qwen3.5 4B Q4_K_XL decode profiling (`GGML_VK_PERF_LOGGER=1`) showed `MUL_MAT_VEC` at ~83% of per-token time, norm at ~6.6%, elementwise/copy at ~4.7%, GDN/SSM at ~3.4%, and FA at ~1.3% for short context. At 8K context FA grows to ~6.5% (1.53 ms) of decode time. A `llama-server` sweep showed decode slowdown with context length on Vega 56: ~51 t/s at 2K, ~46 t/s at 8K, and ~44 t/s at 20K (empty-context `tg128` ~55-56 t/s).

Kept changes:

- GCN IQ matvec rows per workgroup changed from 8 to 4 (`rm_iq = rm_kq`), improving IQ4_XS decode.
- Activation B loads hoisted out of the row loop in the Q4_K, Q5_K, Q6_K, and IQ4_XS decode matvec shaders.
- Q6_K decode matvec per-row shared-memory scale cache and `barrier()` removed; scales are loaded directly.

Rejected after A/B tests: large workgroups (all-matrix and small-matrix selection), K-quant rows 1/2/8, standard-quant rows 1/4, and quantized KV cache (q8_0 KV was slower at 20K: ~40.2 vs ~44.3 t/s). Model-side `lm_head` quantization and norm/CPY/GLU fusion were left out of scope.

Decode results on the Vega 56:

| Model / test | Before | After | Change |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q4_K_XL tg128/tg256 | 55.7-56.2 t/s | **57.7-57.8 t/s** | **+2.7~3.7%** |
| Gemma 4 E2B Q4_K_XL tg128 | 72.6 t/s | 72.9 t/s | neutral |
| Qwen3.5 0.8B Q8_0 tg128 | 126.9 t/s | 128.0 t/s | +0.9% |
| k2-Horizon 4B Q4_K_M tg128 | 59.2 t/s | 61.3 t/s | +3.5% |
| nanbeige4.3 3B Q4_K_M tg128 | 42.8 t/s | 43.0 t/s | neutral |

Decode correctness was verified with batch-1 perplexity (`-b 1`): Qwen3.5 4B Q4_K_XL matched baseline exactly at `5.0951`.

### 8. What was intentionally left unchanged

- Mask-block skip retains upstream shape checks; on GCN it remains disabled for heads up to 256.
- No model-specific branches, no fallback to CPU, no changes to Linux/other-GPU dispatch, and no debug logging added to the default build.
- The final code diff against `master` contains only the prefill-performance logic in the three Vulkan files listed above.

## Validation results

All validation was done on the target Windows Radeon RX Vega 56 with AMD's proprietary Vulkan driver. `-r 1` was used for quick A/B checks; differences within a few percent are noise. `llama-bench` was run with `-ngl 99` and prefill-only tests (`-n 0`).

### Gemma 4 E2B (512-wide and 256-wide heads)

Model: `gemma-4-E2B-it-UD-Q4_K_XL.gguf`. Command: `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`.

| KV cache | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| f16 | `311a3ae` (before fix) | 1947.18 | 1513.35 | 1041.47 |
| f16 | `e8f1937` (after 512/256 tuning) | 2698.02 | 2589.57 | 2270.83 |
| q8_0 | `311a3ae` (before fix) | 1963.91 | 1505.83 | 1044.22 |
| q8_0 | `e8f1937` (after 512/256 tuning) | 2677.46 | 2563.16 | 2274.09 |

Latest recheck on `0de2896` with the same f16 FA-on settings measured `2677.13 / 2567.83 / 2273.37 t/s`; FA off measured `2571.69 / 2538.89 / 2381.49 t/s`. At 8192, FA on is about 4.5% slower than FA off, which is normal and shows no regression versus the earlier fix. An earlier FA-off reference at 8192 measured `2377.66 t/s`.

### Qwen3.5 4B (256-wide heads)

Model: `qwen3.5-4B-UD-Q4_K_XL.gguf`. Command: `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -ctk q8_0 -ctv q8_0`.

| KV cache | Build | pp2048 | pp4096 | pp8192 | pp12288 | pp16384 | pp20272 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q8_0 | `ac3ea34` (before 256 tuning) | 557.03 | 525.70 | 479.83 | 440.52 | 407.50 | 380.27 |
| q8_0 | `e8f1937` (after 256 tuning) | 569.75 | 549.66 | 518.99 | 495.29 | 471.98 | 449.73 |
| f16 | FA off reference | 561.37 | 549.60 | 527.57 | 510.93 | 487.82 | 468.85 |

Long-context Qwen3.5 4B prefill improved by about 18% at 20K tokens and is close to the FA-off reference. Latest recheck on `ba2f625` measured pp8192/pp16384 `518.97 / 470.46 t/s`, matching the earlier results.

### 128-wide head A/B (k2-Horizon and nanbeige)

Models: `k2-Horizon-4B-Q4_K_M.gguf` and `nanbeige4.3-3B-Q4_K_M.gguf`. Command: `llama-bench -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`.

| Model | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| k2-Horizon 4B Q4_K_M | `0de2896` (before 128 tuning) | 416.56 | 312.81 | 226.79 |
| k2-Horizon 4B Q4_K_M | `ba2f625` (after 128 tuning) | 469.53 | 406.04 | 319.72 |
| nanbeige4.3 3B Q4_K_M | `0de2896` (before 128 tuning) | 243.40 | 191.14 | 128.62 |
| nanbeige4.3 3B Q4_K_M | `ba2f625` (after 128 tuning) | 277.46 | 235.72 | 184.11 |

The 128-wide fix improves 8192-token prefill by roughly 41% and 43% respectively. Further checks on `ba2f625`:

- k2-Horizon 4B: q8_0 pp8192 `319.06 t/s`; f16 pp16384 `220.85 t/s`.
- nanbeige4.3 3B: q8_0 pp8192 `183.61 t/s`; f16 pp16384 `125.31 t/s`.
- FA off at pp8192: k2 `348.70 t/s`, nanbeige `202.48 t/s`. FA on is now within about 8-9% of FA off.

### Regression checks on other models

- Gemma 4 E2B f16 FA-on pp8192 on `ba2f625`: `2259.73 t/s` (previously `2273.37`).
- Qwen3.5 4B q8_0 pp8192/pp16384 on `ba2f625`: `518.97 / 470.46 t/s` (previously `518.99 / 471.98`).

### Quantized matmul large-tile A/B

Measured on the same Vega 56 with `-fa on -ub 1024`; before means the medium-tile fallback disabled, after is the 512-thread TM2 large tile:

| Model / test | Before | After | Gain |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q6_K pp2048 | 553.69 t/s | **928.33 t/s** | **+67.7%** |
| Qwen3.5 4B Q6_K pp4096 | 538.57 t/s | **879.68 t/s** | **+63.3%** |
| Qwen3.5 4B Q6_K pp8192 | 511.42 t/s | **805.16 t/s** | **+57.4%** |
| Qwen3.5 4B Q4_K_XL pp8192 | 516.76 t/s | **820.72 t/s** | **+58.8%** |
| Gemma 4 E2B Q4_K_XL pp4096 | 2498.57 t/s | **3870.18 t/s** | **+54.9%** |
| Qwen3.5 0.8B Q8_0 pp4096 | 3109.55 t/s | **3928.38 t/s** | **+26.3%** |
| k2-Horizon 4B Q4_K_M pp4096 | 404.35 t/s | **609.39 t/s** | **+50.7%** |
| nanbeige4.3 3B Q4_K_M pp4096 | 236.69 t/s | **346.41 t/s** | **+46.4%** |

Using `-ub 2048` gave no additional gain over `-ub 1024` once the 512-thread tile was active (`806.95` vs `805.16 t/s` on Qwen3.5 4B Q6_K pp8192). Perplexity checks against the baseline remained effectively identical (relative difference under 0.001%).

### Quality / perplexity

Perplexity with FA on matched FA off closely on the 512-token 4-chunk local corpus:

| Model | FA on | FA off |
| --- | ---: | ---: |
| Gemma 4 E2B | 74.2610 | 74.4031 |
| Qwen3.5 4B | 6.2984 | 6.2821 |

### Long-context behavior on full-attention models

On k2-Horizon and nanbeige, cumulative prefill throughput still decreases as the prompt grows:

- k2-Horizon 4B: `469.53 -> 406.04 -> 319.72 -> 220.85 t/s` for 2K/4K/8K/16K.
- nanbeige4.3 3B: `277.46 -> 235.72 -> 184.11 -> 125.31 t/s` for 2K/4K/8K/16K.

This is expected, not a regression in the fix. Both models use full attention at every logical layer with many query heads (nanbeige has 44 logical layers and 48 query heads; k2-Horizon has 36 layers and 32 query heads), so attention FLOPs grow quadratically with context. For comparison, Qwen3.5 4B is a hybrid model with only a small subset of full-attention layers, so its long-context curve is flatter. `llama-server` logs `prompt processing` as a cumulative average (`n_tokens / total_time`); converting each 2048-token chunk of a nanbeige log into incremental throughput gives roughly `548, 237, 184, 150, 127, 109, 95, 85, 77 t/s`. FA on at 8K is close to FA off, so the remaining drop is dominated by the model's intrinsic attention cost.

## Known limitations and troubleshooting

### Turning Flash Attention off on long prompts

With `-fa off`, the non-FA Vulkan graph materializes large KQ/softmax intermediate tensors whose size grows with `n_kv * n_ubatch * n_query_heads`. On an 8 GB Vega 56 with models such as nanbeige4.3 3B (44 logical layers, 48 query heads), the default `llama-server` fit can run out of device memory while allocating the KV cache or compute buffers. Reproduced failure with default settings:

```text
ggml_vulkan: Device memory allocation of size 2063597568 failed.
ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory
```

The same model with `-fa off -c 4096` starts normally. If you must disable Flash Attention, reduce the context size (`-c`) and/or batch sizes (`-b`, `-ub`). Keeping `-fa on` is normally faster and uses much less attention workspace on the target GPU. The 960 MiB KV allocation failure reported in one server log is the same class of issue: preceding allocations consumed the remaining device memory, so the KV buffer allocation was the one that finally failed.

### Shared-memory constraint on 512-wide heads

The 512-wide head configuration must remain the 4-row staged tile. The 16-row staged tile exceeds the Vega shared-memory limit and causes a major regression on Gemma. If you change tuning code, keep the 512-wide branch separate from the 128/256-wide branch and keep the shared-memory and workgroup guards.

### Head dimensions above 256 with non-F16 caches

The U2 F16 load workaround applies only to scalar F16 K/V with exactly 256 or 512 wide heads. Other head dimensions and other cache types use the existing shader paths or their valid fallbacks; they are not part of this fix's tuning target.

### Platform scope

This branch only changes Windows AMD proprietary Vulkan GCN behavior. Linux Vulkan, RDNA GPUs, NVIDIA, Intel, and other backends intentionally retain upstream behavior. Benchmark numbers in this README are from the target Windows Vega 56 system and should not be generalized to other hardware or drivers.

### Quick benchmark interpretation

- `pp4096`/`pp8192` measure prompt prefill throughput, not generation speed.
- `llama-bench` accepts a numeric `-ngl` (for example `-ngl 99`); it does not accept `-ngl all`.
- `-n 0` disables generation so the result is pure prefill.
- `llama-server` prints cumulative prompt-processing throughput, not the speed of each chunk.
- Use `-r 3` or more when making final tuning decisions; the tables above used `-r 1` for fast A/B checks and consistent comparisons.

## Windows Vulkan build

### GitHub Actions build workflows

There are two manual (`workflow_dispatch`) workflows:

- `.github/workflows/build-win-vulkan-gcn-fa-prefill.yml` — builds `fix/vulkan-gcn-fa-prefill`, uploads artifact `llama-win-vulkan-fa-fix`, creates archive `llama-win-vulkan-fa-fix-<sha>.zip`, and creates a GitHub release with tag `build-<UTC timestamp>-vulkan-gcn-fa-prefill-<sha>-run<run>-attempt<attempt>`.
- `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml` — builds `prism/vulkan-gcn-fa-prefill`, uploads artifact `llama-win-vulkan-fa-prism`, creates archive `llama-win-vulkan-fa-prism-<sha>.zip`, and creates a GitHub release with tag `build-<UTC timestamp>-prism-vulkan-gcn-fa-prefill-<sha>-run<run>-attempt<attempt>`.

Tags start with the UTC build timestamp (`yyyyMMdd-HHmmss`) so the newest release is lexicographically largest and appears first in the GitHub Releases UI; release notes include branch, commit, UTC time, and run link. Both workflows always build their fixed branch and do not accept a ref input.

Each workflow runs on `windows-2022`, installs Vulkan SDK `1.4.357.0`, and configures a universal x64 Vulkan Release build:

```text
-DGGML_VULKAN=ON
-DGGML_NATIVE=OFF
-DGGML_BACKEND_DL=ON
-DGGML_CPU_ALL_VARIANTS=ON
-DLLAMA_BUILD_BORINGSSL=ON
-DCMAKE_BUILD_TYPE=Release
-DLLAMA_BUILD_EXAMPLES=OFF
-DLLAMA_BUILD_TESTS=OFF
-DLLAMA_BUILD_TOOLS=ON
-DLLAMA_BUILD_SERVER=ON
```

It archives `build/bin/Release/*` (executables, DLLs, and shaders) into the zip above, uploads the same files and archive as workflow artifacts, and creates a `--latest` GitHub release. Build outputs are intended for Windows x64 with a Vulkan-capable GPU; the fix/tuning only activates on the targeted Windows AMD proprietary GCN driver.

Release retention policy: after building and validating both branches, keep only the latest fix release and latest prism release (two releases total) and delete all older/experimental releases and tags.

Temporary downloads, extraction directories, and profiling logs must stay under the repository-root temp directory on the target machine (`E:\My_Files\Download\llamacpp\tmp`), never in `C:\Users\...\AppData\Local\Temp`. Remove old experimental builds after verifying the latest two; keep the latest extracted build for local benchmarking.

### Local build

Follow the [build guide](docs/build.md) to configure the Vulkan backend, then build and test on the target Windows Vega 56 system. For a targeted local build the same CMake options above reproduce the GitHub Actions configuration.

## Benchmark commands

Run from the directory containing `llama-bench.exe`. Adjust model paths to your machine.

Compare long-prompt prefill with F16 and Q8_0 KV:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -p 2048,4096,8192 -n 0 -r 1
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 -p 2048,4096,8192 -n 0 -r 1
```

Compare Flash Attention on and off while keeping all other settings identical:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on,off -ctk f16 -ctv f16 -b 2048 -ub 1024 -p 2048,4096,8192,16384 -n 0 -r 1
```

Test generation separately with a context depth (`-d`) and a positive generation length (`-n`); a short generation length does not represent decode at long context:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -d 4096 -n 128 -r 1
```

Also record GPU core/HBM clocks, power, temperature, and peak dedicated memory while testing. Do not judge whether the shader fully uses the hardware from theoretical FLOPS alone or from a single Task Manager utilization percentage.

## Repository layout and maintenance policy

- `master`: upstream-aligned reference branch, synced from `ggml-org/llama.cpp` `master`. Currently `38004c66c115636ed1c281e4f0d941f1da4bd963` (2027-01-02).
- `fix/vulkan-gcn-fa-prefill`: default working branch; direct child of `master` plus the Vega 56 Vulkan GCN fix/tuning.
- `prism/vulkan-gcn-fa-prefill`: Prism fork branch; based on `PrismML-Eng/llama.cpp` `prism` (currently `052d48e208a21802e818d84de66bf20f2f1f4860`) plus the ported Vega 56 Vulkan GCN fix/tuning.
- Code changes on fix versus master are limited to the seven Vulkan files listed in [About this fork](#about-this-fork); lower-level details and rejected experiments are recorded in `docs/development/vulkan-vega56-prefill.md`.
- Documentation files and the two Windows build workflows are allowed to differ; they must describe the actual fix and workflow defaults, not introduce code behavior.
- Do not change the 512-wide 4-row staged configuration to 16 rows; the shared-memory guard exists for a reason.
- The optimization requirements documented in this README take priority over upstream changes. Keep all upstream changes that do not conflict with them; if upstream replaces the relevant logic so an optimization cannot be preserved, stop and report the conflict rather than silently dropping the optimization.
- Do not re-add temporary environment knobs (`GGML_VK_GCN_FA_*`, `GGML_VK_GCN_MMV_*`), debug-only logging, or unrelated formatting churn. Keep code comments concise and keep unrelated upstream code untouched.
- User machine conventions: builds require GitHub Actions (local machine has no cmake/cl/ninja); proxy is `http://127.0.0.1:26561`; all downloads/temp scripts/logs go under `E:\My_Files\Download\llamacpp\tmp`; build takes ~15 minutes and artifact is ~40 MB; GitHub artifact downloads through the proxy can be slow and should use resumable `curl -C -`.
- Current final validation baseline (Windows Vega 56, AMD proprietary Vulkan, 32 KiB shared memory):
  - Qwen3.5 4B Q6_K prefill: pp2048 `936.3`, pp4096 `894.7`, pp8192 `820.3-828.6`, pp16384 `705.5 t/s`.
  - Qwen3.5 4B Q4_K_XL decode: `tg128/tg256` `57.7-57.8 t/s` (was `55.7-56.2`, +2.7~3.7%); PPL with `-b 1` = `5.0951`.
  - Other models prefill: k2-Horizon 4B pp4096 `647.0`, nanbeige4.3 3B pp4096 `367.0`, Qwen3.5 0.8B pp4096 `3954.2 t/s`; Gemma 4 E2B within run-to-run noise.
  - Other models decode `tg128`: Gemma 4 E2B `72.9`, k2-Horizon `61.3`, Qwen3.5 0.8B `128.0`, nanbeige4.3 `43.0 t/s`.
  - Long-context server decode on Qwen3.5 4B Q4_K_XL: ~51 t/s @2K, ~50 @4K, ~46 @8K, ~47.5 @12K, ~46.4 @16K, ~44.3 @20K; FA is ~6.5% of decode at 8K.

## Syncing upstream and porting to all branches

### 1. Sync `master` with `ggml-org/llama.cpp`

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git   # only if missing; check git remote -v
git fetch upstream master
git switch master
git merge --ff-only upstream/master
```

If fast-forward fails, inspect local `master` first; it should only track upstream. Record the new upstream master SHA in this README.

### 2. Update `fix/vulkan-gcn-fa-prefill` from `master`

```sh
git switch fix/vulkan-gcn-fa-prefill
git merge master
```

Resolve conflicts in the Vulkan files by preserving the optimization requirements documented in this README. Keep unrelated upstream changes. If an upstream rewrite prevents a documented optimization from being preserved, stop and report it instead of silently changing the optimization. Then review/verify:

- `ggml_vk_amd_large_tile_supported()`: Windows AMD proprietary GCN returns true for `GGML_TYPE_COUNT`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`; integer path remains false; RADV GCN keeps its own type table.
- `ggml_vk_load_shaders()` chip tuning: Windows GCN proprietary overrides `l_warptile_mmq = {512,128,128,32,64,32,2,2,8,1,64}`, `l_mmq_wg_denoms = {128,128,1}`, `l_warptile = {256,128,128,16,64,64,2,4,4,1,64}` after generic chip tuning; `rm_iq = rm_kq` for GCN decode matvec.
- `get_fa_tuning_params_scalar()` Windows GCN branches: 512-wide uses `block_rows=4, block_cols=16, d_split=16, row_split=4` (unchanged), `shmem_staging=1`, `workgroup_size=4*subgroup_size`; 256/128-wide use `block_rows=16, block_cols=32, d_split=16, row_split=8, shmem_staging=1, workgroup_size=8*subgroup_size` with shared-memory/workgroup validity guards. Do NOT apply the 16-row config to 512-wide heads.
- `get_fa_pipeline_state()`: `FA_FLAG_AMD_WINDOWS_F16_U2` flag for Windows GCN scalar F16 K/V with 256/512 head dims.
- `ggml_vk_flash_attn()`: `use_mask_opt` has no GCN architecture exclusion; `amd_gcn_split_k_limit` applies only when `KV > 16384` (forced split `CEIL_DIV(KV, 2048)`), split-K scratch grows in 16 MiB steps.
- Decode shaders contain B-load hoisting for `mul_mat_vec_q4_k/q5_k/q6_k/iq4_xs.comp`; `q6_K` has no per-row shared-memory scale cache/barrier. Keep the upstream fixed-`NUM_ROWS` loop with tail iterations reusing the last valid row; these loop bounds are not a Vega-specific optimization.
- No `GGML_VK_GCN_*` experiment environment variables remain.

### 3. Update `prism/vulkan-gcn-fa-prefill` from `PrismML-Eng/llama.cpp`

Prism upstream remote is `prism` (`https://github.com/PrismML-Eng/llama.cpp.git`), branch `prism`.

```sh
git fetch prism prism
git switch prism/vulkan-gcn-fa-prefill
git merge prism/prism
```

Prism has fork-specific code in `ggml-vulkan.cpp` and custom `PQ2_0M` quantum handling in `flash_attn.comp`/`flash_attn_base.glsl` (and other files). Never copy the entire fix branch's Vulkan files over Prism files; port only the Vega 56 GCN hunks and preserve Prism-specific branches.

### 4. Port fix changes to `prism/vulkan-gcn-fa-prefill`

Useful diff commands:

```sh
git diff prism/vulkan-gcn-fa-prefill fix/vulkan-gcn-fa-prefill -- \
  ggml/src/ggml-vulkan/ggml-vulkan.cpp \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl \
  ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp
```

For `flash_attn.comp`/`flash_attn_base.glsl`, the only expected difference between branches is Prism's `PQ2_0M` handling; keep Prism's version and confirm the GCN mask/tuning/U2 hunks are present. For the four `mul_mat_vec_*` decode shaders there is no Prism divergence except an upstream cast fix in `iq4_xs`, so those hunks can be copied/applied. For `ggml-vulkan.cpp`, port the checklist in step 2 manually into the Prism file (search for each function/marker above), since Prism's line numbers/adjacent code differ. Keep the two workflows and README files branch-specific (`build-win-prism-vulkan-gcn-fa-prefill.yml`, Prism artifact/release names).

### 5. Build, validate, and clean releases

1. Commit and push both branches to `origin`.
2. Trigger both workflows (GitHub UI or REST `workflow_dispatch`), foreground-block until both runs complete, and download both artifacts into `E:\My_Files\Download\llamacpp\tmp`.
3. Regressions to run:
   - Prefill: Qwen3.5 4B Q6_K `pp2048/4096/8192/16384`, Gemma 4 E2B (512-wide guard), k2-Horizon/nanbeige (128-wide).
   - Decode: Qwen3.5 4B Q4_K_XL `tg128/tg256` and other models; batch-1 PPL (`-b 1 -c 128`) must match baseline; prefill PPL on README corpus should match.
   - Prism branch additionally verify a ternary-Bonsai/PQ2_0M model still loads and runs (Prism-specific path unaffected).
4. Keep only the latest fix release and latest prism release; delete older releases and tags. Keep only the latest extracted build per branch under `E:\My_Files\Download\llamacpp\tmp`; clean old experiment directories/zips.

### Rejected experiments / do not repeat

Prefill: `-ub 2048` (VRAM leaves little context), further GDN/norm/GLU/elementwise work (GDN ~3.4%, norm+elementwise ~3-4%, low ROI), FA tile variants, packed f16x2 QK dot (`ACC_F16`+`dot_product_v2`), f32 accumulation, quantized matmul `BK=16/64`. Decode: large workgroup (`DMMV_WG_SIZE_LARGE`), other K-quant/standard-quant rows, small-matrix large workgroup, quantized `q8_0` KV cache, model-side `lm_head` re-quantization, NORM/CPY/GLU fusion (kept off mainline to ease syncing). Details and measurements are in README sections 5-7 and `docs/development/vulkan-vega56-prefill.md`.

## Upstream llama.cpp

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b> running Qwen 3.6</i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
