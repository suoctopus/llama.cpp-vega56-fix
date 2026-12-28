# Windows Vulkan prefill slowdown on Vega 56

## Symptom

On Radeon Vega 56 with the proprietary AMD Vulkan driver on Windows, long prompt prefill can become extremely slow when Flash Attention is enabled. The same model and GPU do not show the slowdown on Linux, and disabling Flash Attention avoids it.

## Evidence

The target Windows logs identify the scalar Flash Attention path as the main performance regression. With `llama-bench -p 8192`, FA on measured 389.63 t/s and FA off measured 1689.20 t/s. Vulkan timings show full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as the KV length approaches 8192.

Pipeline statistics for the 8x32 tile reported 256 VGPRs and 672 to 1920 bytes of scratch for some variants. This indicates register spilling, so the 8x32 follow-up did not remove the register-pressure problem. The Windows shader also has a packed `uvec2` F16 load workaround, but the available logs do not isolate its performance contribution.

The existing split-K heuristic normally splits only when the workgroup grid is too small to fill the GPU. Long prefill batches already create many query workgroups, so a workgroup may still scan the full KV range in one dispatch. That matches the long per-op durations in the capture. The Linux driver and compiler path differ, but no matching Linux pipeline data is available to establish which difference explains the platform gap.

## Scope of the workaround

The tuning remains limited to Windows with the proprietary AMD driver, GCN, K/V shader data in F16, K and V head dimensions of at least 256, and scalar FP32 accumulation. Cache types that Vulkan dequantizes to F16 can also use this path. The candidate selects 4 rows, 32 columns, a 256-thread workgroup, `row_split=4`, and shared-memory staging, subject to the existing shared-memory support check. For prefill batches with at least 64 query rows, it targets 64 KV blocks per split, subject to a 64 MiB limit on the extra partial-output buffer. Decode and other platforms keep the existing split heuristic.

Packed F16 loads are enabled for that Windows GCN scalar F16 path. The Q-register cache remains limited to the exact 8x16 tile configuration. Other platforms, drivers, smaller head sizes, cache types, and Flash Attention paths keep their existing behavior.

## Validation status

The diagnostic run above used a Radeon RX Vega with the AMD proprietary Vulkan driver and Gemma 4 E2B Q4_K. Pipeline and performance logging were enabled, so its throughput is for comparison only. The 4x32 tile and bounded split-K change has not yet been built and tested on the target Windows system. A Linux Vulkan build cannot validate Windows driver scheduling or generated VGPR/scratch statistics.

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
