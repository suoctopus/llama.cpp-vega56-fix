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

The fix keeps `GGML_OP_FLASH_ATTN_EXT` on Vulkan and changes the Windows F16 vector-load workaround and scalar tile sizing for Windows with AMD's proprietary GCN driver and large head dimensions. It does not fall back to CPU. GCN 512-wide heads use the 4-row staging tuning, and 256-wide and 128-wide heads use the 16-row / 8-subgroup staging tuning only when shared memory and workgroup limits fit; otherwise the previous tuning is kept. Other architectures and drivers keep their existing behavior. Temporary environment overrides and debug switches from the experiments were removed.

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
