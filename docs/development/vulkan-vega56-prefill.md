# Windows Vulkan prefill slowdown on Vega 56

## Symptom

On Radeon Vega 56 with the proprietary AMD Vulkan driver on Windows, long prompt prefill can become extremely slow when Flash Attention is enabled. The same model and GPU do not show the slowdown on Linux, and disabling Flash Attention avoids it.

## Evidence

The target Windows logs identify the scalar Flash Attention path as the main performance regression. With `llama-bench -p 8192`, FA on measured 389.63 t/s and FA off measured 1689.20 t/s. Vulkan timings show full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as the KV length approaches 8192.

Pipeline statistics for the 8x32 tile reported 256 VGPRs and 672 to 1920 bytes of scratch for some variants. This indicates register spilling, so the 8x32 follow-up did not remove the register-pressure problem. The 16384-token A/B on build `79fb5c1` then measured 217.65 t/s with FA on and 1707.43 t/s with FA off, disproving tile tuning as a complete fix.

The existing split-K heuristic normally splits only when the workgroup grid is too small to fill the GPU. Long prefill batches already create many query workgroups, so a workgroup may still scan the full KV range in one dispatch. That matches the long per-op durations in the capture. The Linux driver and compiler path differ, but no matching Linux pipeline data is available to establish which difference explains the platform gap.

## Scope of the workaround

The fallback is limited to Windows with the proprietary AMD driver and GCN architecture. It rejects `GGML_OP_FLASH_ATTN_EXT` in Vulkan's `supports_op`, so the graph scheduler uses the existing CPU attention implementation instead of the broken Vulkan scalar shader. Linux, RDNA, other vendors, and other AMD Windows Vulkan drivers keep their existing behavior.

Set `GGML_VK_FORCE_FA=1` to bypass this fallback for controlled driver diagnosis. It does not make FA the default on the affected device.

## Validation status

The diagnostic run used a Radeon RX Vega with the AMD proprietary Vulkan driver and Gemma 4 E2B Q4_K. Build `79fb5c1` measured 217.65 t/s with FA on and 1707.43 t/s with FA off at 16384 tokens. The tile and split-K candidate did not fix the problem. A Linux Vulkan build cannot validate Windows driver scheduling or generated VGPR/scratch statistics.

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
