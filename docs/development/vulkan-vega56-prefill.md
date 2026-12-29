# Windows Vulkan prefill slowdown on Vega 56

## Symptom

On Radeon Vega 56 with the proprietary AMD Vulkan driver on Windows, long prompt prefill can become extremely slow when Flash Attention is enabled. The same model and GPU do not show the slowdown on Linux, and disabling Flash Attention avoids it.

## Evidence

The target Windows logs identify the scalar Flash Attention path as the main performance regression. With `llama-bench -p 8192`, FA on measured 389.63 t/s and FA off measured 1689.20 t/s. Vulkan timings show full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as the KV length approaches 8192. The device reports no matrix cores and no integer dot product. FA uses a scalar kernel, while non-FA attention uses separate tiled matmul and softmax kernels.

Pipeline statistics reported 256 VGPRs and 672 to 1920 bytes of scratch for some variants, consistent with register spilling. Build `79fb5c1` combined a 4x32 tile with custom split-K and measured 217.65 t/s with FA on versus 1707.43 t/s with FA off at 16384 tokens. Since both scheduling changes were combined, that result did not isolate either change.

Gemma 4 shares KV across layers and prunes non-output tokens before the shared layers. During long-prompt evaluation this can leave those layers with only a few query rows while scanning a long KV history. The current candidate caps scalar FA tiles on Windows with AMD's proprietary GCN driver: at 8 rows for head dimensions above 128 and 4 rows above 256. For KV lengths of at least 4096, it also forces the existing split-K reduction path so each workgroup scans no more than about 2048 KV entries and grows its split-K scratch in 16 MiB steps to avoid repeated buffer rebuilding and synchronization at KV thresholds. This smaller split-K is an experiment to shorten long-running workgroups; its effect on stutter and overall throughput is not yet measured. Separate GCN reports show that a 16-row, 256-dimensional tile spills registers and that 8 rows can still spill above 256. The candidate removes the unisolated Windows-only 16-column tile and Q-register cache, while retaining the Windows F16 vector-load workaround.

Mask-block skip has additional shape constraints and may remain off for the pruned shared-layer workload. The exact Windows-versus-Linux driver/compiler difference is still unproven; the backend logs driver version and actual FA dispatch dimensions to support diagnosis.

## Scope of the candidate

The candidate keeps `GGML_OP_FLASH_ATTN_EXT` on Vulkan and changes scalar tile sizing and split-K selection for Windows with AMD's proprietary GCN driver and large head dimensions. It does not fall back to CPU. Other architectures and drivers keep their existing behavior.

## Validation status

The diagnostic run used a Radeon RX Vega with the AMD proprietary Vulkan driver and Gemma 4 E2B Q4_K. Build `79fb5c1` measured 217.65 t/s with FA on and 1707.43 t/s with FA off at 16384 tokens. The user reports that row caps and split-K improved prompt throughput and reduced severe stalls to mild stutters, but did not remove them. With FA enabled, reported cumulative prompt throughput fell from about 1408 t/s at 6152 tokens to 561 t/s at 19212 tokens, while the corresponding FA-disabled run stayed near 1810-2030 t/s. The user also observed higher GPU busy utilization with FA enabled. Utilization alone does not measure useful arithmetic throughput; the scalar FA shader can keep the GPU busy while delivering less work than the tiled matmul/softmax path, especially on Vega 56 with no matrix cores. The 2048-entry split-K cap is the next experiment, not yet tested on the target Windows system. A Linux Vulkan build cannot validate Windows proprietary-driver scheduling or generated VGPR/scratch statistics.

## Reproducing the cache and prefill comparison

Run the same Vulkan build and model for both commands, with other GPU workloads closed. Adjust the prompt lengths to fit the model's context:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-f16.log
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-q8.log
```

`llama-bench` expects a number or numeric range for `-ngl`; it does not accept `all`. A high numeric value such as `99` requests offload of all available layers.

Compare prompt-processing tokens per second and the reported KV-cache size and K/V breakdown in each log. Record peak dedicated GPU memory from Task Manager or AMD metrics while each run is active. The Q8 cache may reduce memory use, but on Vega 56 it is not guaranteed to improve prefill speed.

## Validation limits

The backend builds on Linux, but this does not validate the Windows proprietary driver path. Final performance and shader spill checks require testing on the target Windows Vega 56 system. No single shader change has yet been measured in isolation on that hardware.
