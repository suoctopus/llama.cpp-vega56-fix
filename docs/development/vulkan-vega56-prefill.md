# Windows Vulkan prefill slowdown on Vega 56

## Symptom

On Radeon Vega 56 with the proprietary AMD Vulkan driver on Windows, long prompt prefill can become extremely slow when Flash Attention is enabled. The same model and GPU do not show the slowdown on Linux, and disabling Flash Attention avoids it.

## Evidence

The target Windows logs identify the scalar Flash Attention path as the main performance regression. With `llama-bench -p 8192`, FA on measured 389.63 t/s and FA off measured 1689.20 t/s. Vulkan timings show full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as the KV length approaches 8192. The device reports no matrix cores and no integer dot product. FA uses a scalar kernel, while non-FA attention uses separate tiled matmul and softmax kernels.

Pipeline statistics reported 256 VGPRs and 672 to 1920 bytes of scratch for some variants, consistent with register spilling. Build `79fb5c1` combined a 4x32 tile with custom split-K and measured 217.65 t/s with FA on versus 1707.43 t/s with FA off at 16384 tokens. Since both scheduling changes were combined, that result did not isolate either change.

Gemma 4 shares KV across layers and prunes non-output tokens before the shared layers. During long-prompt evaluation this can leave those layers with only a few query rows while scanning a long KV history. The scalar FA path caps tiles on Windows with AMD's proprietary GCN driver at 8 rows for head dimensions above 128 and 4 rows above 256. For KV lengths of at least 4096, it also forces the existing split-K reduction path so each workgroup scans no more than about 2048 KV entries, bounding long-running GPU work on Windows GCN.

For 512-wide heads, the final fix extends the AMD Windows F16 u2 K/V load path (previously 256-only) and sets the GCN prefill tuning (`n_rows > 8`) to `d_split=16`, `block_rows=4`, `block_cols=16`, shared-memory K/V staging and 256 threads when the shader shared-memory check passes. A GQA prefill head-fold experiment was benchmarked and dropped: it reduced K/V reads but lost parallelism on Vega 56 and was slower at every measured prompt length.

Mask-block skip has additional shape constraints and may remain off for the pruned shared-layer workload. The exact Windows-versus-Linux driver/compiler difference is still unproven; the backend logs driver version and actual FA dispatch dimensions to support diagnosis.

## Scope of the candidate

The fix keeps `GGML_OP_FLASH_ATTN_EXT` on Vulkan and changes the Windows F16 vector-load workaround and scalar tile sizing for Windows with AMD's proprietary GCN driver and large head dimensions. It does not fall back to CPU. GCN 512-head models use the new prefill tuning only when shared memory fits; otherwise the previous tuning is kept. Other architectures and drivers keep their existing behavior. Temporary environment overrides and debug switches from the experiments were removed.

## Validation status

Validated on a Radeon RX Vega with the AMD proprietary Vulkan driver, Gemma 4 E2B Q4_K, `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`:

| KV cache | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | --- | --- | --- |
| f16 | `311a3ae` (before) | 1947.18 | 1513.35 | 1041.47 |
| f16 | `ac3ea34` (after) | 2640.75 | 2508.35 | 2229.87 |
| q8_0 | `311a3ae` (before) | 1963.91 | 1505.83 | 1044.22 |
| q8_0 | `ac3ea34` (after) | 2529.72 | 2461.17 | 2200.20 |

FA-disabled f16 prefill measured 2377.66 t/s at 8192 tokens in an earlier run. Perplexity with FA on matched FA off closely (54.5561 vs 54.6760 over four 512-token chunks; a 4096-token run with split-K active gave 57.8604 with f16 KV and 56.7369 with q8_0 KV). Qwen3.5 4B (`476.78` vs `480.21` t/s at pp8192 with q8_0) and Qwen3.5 0.8B (`2374.96` vs `2388.71` t/s) were within run noise, as expected for 256-wide heads.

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
