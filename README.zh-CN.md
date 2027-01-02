# llama.cpp Vega 56 Windows Vulkan 修复

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>针对 Windows Vega 56 Vulkan Flash Attention 预填充卡顿的定向修复</b>

[English](README.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [维护者 PR](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [开发统计](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## 本项目是什么

本仓库是从官方 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 派生的定向修复，重点解决 Windows 平台 Radeon RX Vega 56 使用 AMD 专有 Vulkan 驱动、开启 Flash Attention 后，长提示预填充异常变慢或卡住的问题。它不是新的推理引擎，也不是 llama.cpp 官方仓库；除下文列出的修改外，其余功能继续沿用上游 llama.cpp。

仓库保留三个分支：

- `master`：与上游对齐的参考分支，跟踪 `ggml-org/llama.cpp`。当前已同步到上游 master `38004c66c115636ed1c281e4f0d941f1da4bd963`（2027-01-02）。
- `fix/vulkan-gcn-fa-prefill`：默认分支，直接从 `master` 派生，包含 Windows AMD 专有 Vulkan GCN 的通用修复及 Vega 56 预填充/解码优化，覆盖 128、256、512 宽 head。
- `prism/vulkan-gcn-fa-prefill`：Prism fork 维护分支。上游来源为 `PrismML-Eng/llama.cpp` 的 `prism` 分支（当前同步到 `052d48e208a21802e818d84de66bf20f2f1f4860`，2026-12-30），并在其上移植同样的 Vega 56 修复和优化。上游来源与移植说明见该分支的 `README.md`。

`fix/vulkan-gcn-fa-prefill` 遵循**相对 `master` 最小化差异**的原则：所有与 Windows Vulkan GCN 无关的代码保持与上游一致。相对 `master` 的代码差异仅限以下七个文件中的 Windows AMD 专有 Vulkan GCN 预填充/解码调优：

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp`

除此之外，仅 README 文件、Windows 构建 workflow 和排查记录文档与上游不同。后续接手者/开发者请阅读 [同步上游与分支移植](#同步上游与分支移植) 获取完整更新、移植流程和验证清单。

## 这个修复解决什么问题

### 原始现象

Windows 下使用 Radeon RX Vega 56 和 AMD 专有 Vulkan 驱动时，开启 Flash Attention（`-fa on`）后，长提示预填充会严重变慢，甚至卡住。吞吐随提示变长而异常下降，某些长 dispatch 可能触发 Windows GPU 超时或造成界面卡顿。同一台机器在 Linux 下没有该现象，关闭 Flash Attention 也可以绕开。

问题集中在 head 维度较大的 Vulkan **scalar** Flash Attention 路径，不是模型参数溢出、KV cache 数值溢出，也不是简单的显存不足。

### 技术原因

Vega 56 在 Vulkan 中报告 `matrix cores: none` 和 `int dot: 0`。因为没有矩阵核心和整数点积，Vulkan 无法走 cooperative-matrix Flash Attention 路径，只能走 scalar shader（`FA_SCALAR`）。相比之下，关闭 FA 时走独立的 tiled matmul 和 softmax kernel。

Windows GCN 上 scalar shader 存在以下问题：

1. **重复读取全局 K/V。** 一个 workgroup 处理一个 query 行 tile，但如果没有共享内存 staging，每组行都会重新从全局内存读取相同的 K/V 块。在长 KV 下，这会成为主要内存流量。
2. **tile 尺寸不适合。** 大 head 维度（256 或 512）使用原有配置时速度很慢，并可能出现寄存器 spill。Pipeline 统计显示部分 variant 使用 256 VGPR 和非零 scratch，与寄存器 spill 现象一致。
3. **workgroup 工作时间过长。** 对 head 维度大于 128 且 KV 长度至少 4096 的情况，单个 workgroup 可能串行扫描很长的 KV 区间，导致 GPU 负载不均和单次 dispatch 时间过长。
4. **AMD Windows 的 F16 向量加载问题。** AMD Windows 专有驱动会把一次 `f16vec4` SSBO 读取拆成 4 次 16-bit 加载，使 F16 K/V 加载效率降低。
5. **共享内存上限。** Vega 只有 32 KiB 计算共享内存。适合 256 宽 head 的 16 行共享内存 staging 配置放不进 512 宽 head 的共享内存预算；曾误将 512 宽 head 切换到 16 行配置导致 Gemma 性能回归，因此 512 宽 head 必须保留 4 行配置。

不同模型架构会以不同方式放大这些问题：

- Gemma 4 E2B 包含 512 宽和 256 宽 head，跨层共享 KV，并在共享层前裁掉非输出 token，因此长提示下可能出现 query 行很少、KV 很长的 FA dispatch。
- Qwen3.5 4B 的完整 attention 层使用 256 宽 head。
- k2-Horizon 4B 和 nanbeige4.3 3B 使用 128 宽 GQA head，query head 很多，而且所有层都是完整 attention。nanbeige 还有 `num_loops=2`，22 个物理层会展开为 KV cache 和图计算中的 44 个逻辑 attention 层。
- Spark 和 ternary-Bonsai 使用 256 宽 head，可以受益于 256 宽规则。
- 对完整 attention 模型，长上下文预填充仍会随上下文增长而变慢，因为 attention 计算量按上下文长度平方增长；本修复要解决的是 kernel 效率问题，而不是消除数学上的 `O(N^2)` 成本。

## 解决方案总览

本修复采用**基于形状和能力的规则，而不是按模型名硬编码**。代码中没有任何模型架构名称判断：根据 head 维度、subgroup size、共享内存预算和 workgroup 上限选择 scalar 预填充配置；任一检查不通过时回退到原有配置。

所有改动均限定在 Windows（`_WIN32`）、AMD 专有 Vulkan 驱动和 `AMD_GCN` 架构范围内。Linux、其他 GPU 厂商、其他 AMD 架构（RDNA）、非 scalar 路径和非 F16 cache 类型都保持原有行为；attention 仍在 Vulkan GPU 上执行，不会回退到 CPU。

### 1. Windows GCN scalar FA 行数上限

针对 Windows AMD 专有 GCN scalar FA：

- head 维度大于 256：tile 行数上限为 4。
- head 维度大于 128：tile 行数上限为 8。
- 更小的 head 维度：保持原有行数。

这样可以限制寄存器压力，避免最慢的大行数 variant。

### 2. 基于形状的预填充 tile 与共享内存 staging

在 subgroup size 为 64 的设备上，预填充阶段（`n_rows > 8`）使用：

| Head 宽度 | tile 配置 | workgroup | 检查条件 |
| --- | --- | --- | --- |
| 128 到 256 | `d_split=16`、`block_rows=16`、`block_cols=32`、`row_split=8`、开启共享内存 K/V staging | `subgroup_size * 8`（512 线程） | head 维度为 64 的倍数、workgroup 上限、共享内存检查 |
| 大于 256（512 宽） | `d_split=16`、`block_rows=4`、`block_cols=16`、`row_split=4`（保持不变）、开启共享内存 K/V staging | `subgroup_size * 4`（256 线程） | head 维度为 64 的倍数、共享内存检查 |

128 宽和 256 宽共用同一套 16 行 / 8 subgroup / 32 列 / staging 配置，这正是 k2-Horizon 4B 和 nanbeige4.3 3B 可以通过通用扩展获得提升，而不需要写模型专用代码的原因。

带 staging 的 16 行 tile 可以减少跨行组重复读取全局 K/V。对 512 宽 head，16 行 tile 超出 Vega 的 32 KiB 共享内存上限，因此刻意保留 4 行配置。不要将 512 宽路径改成 16 行，否则会导致性能回归。

如果某项配置未通过检查，代码会恢复原有调优参数，从而在意外形状和驱动上保持安全。

### 3. 限制 split-K 并与分档分配 scratch

针对 Windows AMD 专有 GCN scalar FA 中 head 维度大于 128 且 KV 长度至少 4096 的情况：

- 提高 `split_k`，使每个 workgroup 最多扫描约 2048 个 KV 条目。
- 当 buffer 大小在设备限制内时，将 split-K scratch 按 16 MiB 阶梯向上取整，避免跨 KV 阈值时反复重建 buffer。

这样既限制了长时间运行的 GPU 工作，也去掉了分配和同步造成的卡顿，不改变 attention 的数学逻辑。

### 4. AMD Windows F16 `uvec2` K/V 加载兼容

针对 Windows AMD GCN 上 head 维度恰好为 256 或 512 的 scalar F16 attention：

- `ggml-vulkan.cpp` 为 `amd_windows_scalar_f16` 增加 pipeline flag `FA_FLAG_AMD_WINDOWS_F16_U2`（bit 32768）。
- `flash_attn_base.glsl` 暴露 `AMD_WINDOWS_F16_U2`。
- `flash_attn.comp` 增加 K/V buffer 的 `uvec2` 视图（`KU2`、`VU2`），在 `fa_load_k4()` 和 `fa_load_v4()` 中通过 `unpackFloat2x16`/`unpackHalf2x16` 解包，替代直接读取 `f16vec4`。

128 宽路径不使用这个 U2 variant；它的提升来自 16 行 staging tile 和 split-K 调度。

### 5. Windows GCN 量化 matmul 大 tile

FA 修复使 FA on/off 速度接近之后，Qwen3.5 4B 预填充的剩余瓶颈在量化矩阵乘法。此前 Windows AMD 专有 GCN 下，`ggml_vk_amd_large_tile_supported()` 只对 GCN 的 RADV 驱动开启大 tile，导致 Windows 上 Q4_K/Q5_K/Q6_K/Q8_0 预填充 GEMM 只能使用 64x64 中等 tile。

本修复在 Windows AMD 专有 GCN 上为这些量化类型开启大 tile，并采用：

```text
l_warptile_mmq = { 512, 128, 128, 32, 64, 32, 2, 2, 8, 1, 64 }
l_mmq_wg_denoms = { 128, 128, 1 }
```

即 128x128x32 tile、512 线程（8 个 wave64 warp）、`WM=64`、`WN=32`、`WMITER=2`、`TM=2`、`TN=8`。该配置沿用现有量化 matmul shader（Vega 56 没有整数点积或 cooperative matrix），但降低了每线程累加器压力和寄存器占用，提高了 wave 占用率。我们对 128x128 tile 的 128/256/512/1024 线程、128x64/64x128/128x256/256x128，以及多种 WM/WN/TM/TN 组合做了 A/B，512 线程 TM2 在 Qwen3.5 4B 上最快。该优化独立于上面的 scalar FA 调优，并且 `-fa on`、`-fa off` 都生效。

### 6. 后续调优：FA mask-opt、split-K 限制与 F16 大 tile

在 matmul 优化后，使用内置 `GGML_VK_PERF_LOGGER=1` 对 Qwen3.5 4B Q6_K pp8192 做 profiling，耗时占比约为：`MUL_MAT 75%`、`FLASH_ATTN_EXT 17.6%`、`GATED_DELTA_NET 3.4%`，norm/GLU/elementwise 合计小于 4%（最后一个 KV chunk 中 FA 占比约 29%）。后续 A/B 得到三项通用 Windows GCN 改进：

- **256/128 宽 GCN head 启用 `mask_opt`**：此前 GCN 条件把 mask 块跳过限制在宽度 >256 的 head；移除该条件后，完全可见的 causal block 不再加载 mask 和执行额外 barrier。
- **放宽强制 split-K**：Windows GCN scalar FA 的 split-K 限制从 `KV >= 4096` 调整为 `KV > 16384`，16K 以内避免无谓的 split-K 合并开销，超长上下文仍保留扫描时间限制以保护驱动。
- **F16 大 tile**：Windows AMD 专有 GCN 上为 F16 权重启用 `l_warptile = { 256, 128, 128, 16, 64, 64, 2, 4, 4, 1, 64 }`，与量化 512 线程 tile 并存。

测试过的 FA tile 变体（8/16 行、8/16/32 列、d_split 8/16/32、256/512 线程、`q_in_regs`）、打包 f16x2 QK 点积（`ACC_F16` + `dot_product_v2`）以及 f32 累加均未带来提升；量化 matmul 的 `BK=16/64` 均变慢（保持 `BK=32`）。组合后的 Vega 56 实测：

| 模型 / 测试 | Before | After | 变化 |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q6_K pp2048 | 923.5 t/s | **936.3 t/s** | **+1.4%** |
| Qwen3.5 4B Q6_K pp4096 | 872.9 t/s | **894.7 t/s** | **+2.5%** |
| Qwen3.5 4B Q6_K pp8192 | 799.0 t/s | **820.3-828.6 t/s** | **+2.7-3.7%** |
| Qwen3.5 4B Q6_K pp16384 | 688.8 t/s | **705.5 t/s** | **+2.4%** |
| k2-Horizon 4B Q4_K_M pp4096 | 599.0 t/s | **647.0 t/s** | **+8.0%** |
| nanbeige4.3 3B Q4_K_M pp4096 | 341.3 t/s | **367.0 t/s** | **+7.5%** |
| Qwen3.5 0.8B Q8_0 pp4096 | 3877.9 t/s | **3954.2 t/s** | **+2.0%** |
| Gemma 4 E2B Q4_K_XL pp4096 | 波动范围内 | 波动范围内 | 无回归 |

在本地语料上，后续优化的 PPL 与基线完全一致：Qwen3.5 4B `5.7729`，Gemma 4 E2B `11.3278`，nanbeige4.3 3B `8.9008`。

### 7. 解码优化与长上下文 profiling

对 Qwen3.5 4B Q4_K_XL 做解码 profiling（`GGML_VK_PERF_LOGGER=1`）：短上下文下 `MUL_MAT_VEC` 约占每 token 时间的 83%，norm 约 6.6%，elementwise/copy 约 4.7%，GDN/SSM 约 3.4%，FA 约 1.3%；8K 上下文时 FA 上升到约 6.5%（1.53 ms）。用 `llama-server` 实测 Vega 56 解码随上下文长度下降：2K 约 51 t/s，8K 约 46 t/s，20K 约 44 t/s（空上下文 `tg128` 约 55-56 t/s）。

保留的改动：

- GCN IQ 量化 matvec 每 workgroup 行数从 8 调整为 4（`rm_iq = rm_kq`），提升 IQ4_XS 解码；
- Q4_K/Q5_K/Q6_K/IQ4_XS 解码 matvec shader 将 activation B 向量加载提升到行循环外；
- Q6_K 解码 matvec 移除每行 shared memory scale cache 与 `barrier()`，改为直接读取 scales。

经 A/B 测试放弃：large workgroup（全矩阵与仅小矩阵均无稳定收益）、K-quant 行数 1/2/8、标准量化行数 1/4、量化 KV cache（q8_0 KV 在 20K 反而变慢：约 40.2 vs 44.3 t/s）。模型侧 `lm_head` 量化与 norm/CPY/GLU 融合不在范围内。

Vega 56 解码实测：

| 模型 / 测试 | Before | After | 变化 |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q4_K_XL tg128/tg256 | 55.7-56.2 t/s | **57.7-57.8 t/s** | **+2.7~3.7%** |
| Gemma 4 E2B Q4_K_XL tg128 | 72.6 t/s | 72.9 t/s | 基本持平 |
| Qwen3.5 0.8B Q8_0 tg128 | 126.9 t/s | 128.0 t/s | +0.9% |
| k2-Horizon 4B Q4_K_M tg128 | 59.2 t/s | 61.3 t/s | +3.5% |
| nanbeige4.3 3B Q4_K_M tg128 | 42.8 t/s | 43.0 t/s | 基本持平 |

解码正确性用 batch=1 perplexity（`-b 1`）验证，Qwen3.5 4B Q4_K_XL 与基线完全一致：`5.0951`。

### 8. 刻意保持不变的部分

- mask-block skip 保持上游的 shape 条件；在 GCN 上 head 不大于 256 时仍不启用。
- 不增加按模型名分支、不回退 CPU、不改变 Linux/其他 GPU dispatch，也不在默认构建中加入调试日志。
- 相对 `master` 的最终代码差异只有上述三个 Vulkan 文件中的预填充性能逻辑。

## 验证结果

所有验证都在目标 Windows Radeon RX Vega 56 和 AMD 专有 Vulkan 驱动上完成。快速 A/B 使用 `-r 1`，几个百分点以内的差异属于噪声。`llama-bench` 使用 `-ngl 99`，预填充测试使用 `-n 0`。

### Gemma 4 E2B（512 宽和 256 宽 head）

模型：`gemma-4-E2B-it-UD-Q4_K_XL.gguf`。命令：`llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`。

| KV cache | 构建 | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| f16 | `311a3ae`（修复前） | 1947.18 | 1513.35 | 1041.47 |
| f16 | `e8f1937`（512/256 调优后） | 2698.02 | 2589.57 | 2270.83 |
| q8_0 | `311a3ae`（修复前） | 1963.91 | 1505.83 | 1044.22 |
| q8_0 | `e8f1937`（512/256 调优后） | 2677.46 | 2563.16 | 2274.09 |

在 `0de2896` 上用相同 f16 FA on 设置复测为 `2677.13 / 2567.83 / 2273.37 t/s`；FA off 为 `2571.69 / 2538.89 / 2381.49 t/s`。8192 时 FA on 比 FA off 慢约 4.5%，属于正常差距，相比之前的修复没有回归。更早的 FA off 8192 参考值为 `2377.66 t/s`。

### Qwen3.5 4B（256 宽 head）

模型：`qwen3.5-4B-UD-Q4_K_XL.gguf`。命令：`llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -ctk q8_0 -ctv q8_0`。

| KV cache | 构建 | pp2048 | pp4096 | pp8192 | pp12288 | pp16384 | pp20272 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q8_0 | `ac3ea34`（256 调优前） | 557.03 | 525.70 | 479.83 | 440.52 | 407.50 | 380.27 |
| q8_0 | `e8f1937`（256 调优后） | 569.75 | 549.66 | 518.99 | 495.29 | 471.98 | 449.73 |
| f16 | FA off 参考 | 561.37 | 549.60 | 527.57 | 510.93 | 487.82 | 468.85 |

Qwen3.5 4B 在 20K token 的长上下文预填充提升约 18%，并接近 FA off 参考速度。在 `ba2f625` 上复测 pp8192/pp16384 为 `518.97 / 470.46 t/s`，与之前结果一致。

### 128 宽 head A/B（k2-Horizon 和 nanbeige）

模型：`k2-Horizon-4B-Q4_K_M.gguf` 和 `nanbeige4.3-3B-Q4_K_M.gguf`。命令：`llama-bench -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`。

| 模型 | 构建 | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| k2-Horizon 4B Q4_K_M | `0de2896`（128 调优前） | 416.56 | 312.81 | 226.79 |
| k2-Horizon 4B Q4_K_M | `ba2f625`（128 调优后） | 469.53 | 406.04 | 319.72 |
| nanbeige4.3 3B Q4_K_M | `0de2896`（128 调优前） | 243.40 | 191.14 | 128.62 |
| nanbeige4.3 3B Q4_K_M | `ba2f625`（128 调优后） | 277.46 | 235.72 | 184.11 |

128 宽修复使 8192 token 预填充分别提升约 41% 和 43%。在 `ba2f625` 上的进一步测试：

- k2-Horizon 4B：q8_0 pp8192 为 `319.06 t/s`；f16 pp16384 为 `220.85 t/s`。
- nanbeige4.3 3B：q8_0 pp8192 为 `183.61 t/s`；f16 pp16384 为 `125.31 t/s`。
- pp8192 FA off：k2 `348.70 t/s`，nanbeige `202.48 t/s`；此时 FA on 与 FA off 差距约 8-9%。

### 其他模型回归检查

- Gemma 4 E2B f16 FA-on pp8192 在 `ba2f625` 上为 `2259.73 t/s`（之前 `2273.37`）。
- Qwen3.5 4B q8_0 pp8192/pp16384 在 `ba2f625` 上为 `518.97 / 470.46 t/s`（之前 `518.99 / 471.98`）。

### 量化 matmul 大 tile A/B

同一 Vega 56 上使用 `-fa on -ub 1024` 测得；Before 表示关闭大 tile 的中等 tile 基线，After 为 512 线程 TM2 大 tile：

| 模型 / 测试 | Before | After | 提升 |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B Q6_K pp2048 | 553.69 t/s | **928.33 t/s** | **+67.7%** |
| Qwen3.5 4B Q6_K pp4096 | 538.57 t/s | **879.68 t/s** | **+63.3%** |
| Qwen3.5 4B Q6_K pp8192 | 511.42 t/s | **805.16 t/s** | **+57.4%** |
| Qwen3.5 4B Q4_K_XL pp8192 | 516.76 t/s | **820.72 t/s** | **+58.8%** |
| Gemma 4 E2B Q4_K_XL pp4096 | 2498.57 t/s | **3870.18 t/s** | **+54.9%** |
| Qwen3.5 0.8B Q8_0 pp4096 | 3109.55 t/s | **3928.38 t/s** | **+26.3%** |
| k2-Horizon 4B Q4_K_M pp4096 | 404.35 t/s | **609.39 t/s** | **+50.7%** |
| nanbeige4.3 3B Q4_K_M pp4096 | 236.69 t/s | **346.41 t/s** | **+46.4%** |

启用 512 线程 tile 后，`-ub 2048` 相比 `-ub 1024` 没有额外提升（Qwen3.5 4B Q6_K pp8192 为 `806.95` 对 `805.16 t/s`）。相对基线的 PPL 检查结果基本一致（相对差异小于 0.001%）。

### 质量 / 困惑度（PPL）

在 512 token、4 分块的本地语料上，开启 FA 的 PPL 与关闭 FA 高度接近：

| 模型 | FA on | FA off |
| --- | ---: | ---: |
| Gemma 4 E2B | 74.2610 | 74.4031 |
| Qwen3.5 4B | 6.2984 | 6.2821 |

### 完整 attention 模型的长上下文行为

k2-Horizon 和 nanbeige 的累计预填充吞吐仍会随提示增长而下降：

- k2-Horizon 4B：2K/4K/8K/16K 分别为 `469.53 -> 406.04 -> 319.72 -> 220.85 t/s`。
- nanbeige4.3 3B：2K/4K/8K/16K 分别为 `277.46 -> 235.72 -> 184.11 -> 125.31 t/s`。

这是正常现象，不是修复引入的回归。两个模型所有逻辑层都是完整 attention，且 query head 很多（nanbeige 有 44 个逻辑层和 48 个 query head；k2-Horizon 有 36 层和 32 个 query head），attention 计算量按上下文长度平方增长。作为对比，Qwen3.5 4B 是混合模型，只有少量完整 attention 层，所以长上下文曲线平缓得多。`llama-server` 日志中的 `prompt processing` 是累计平均吞吐（`n_tokens / total_time`）；将 nanbeige 日志中每 2048-token 分块换算成增量速度约为 `548, 237, 184, 150, 127, 109, 95, 85, 77 t/s`。8K 时 FA on 已接近 FA off，因此剩余掉速主要由模型本身的 attention 计算量决定。

## 已知限制与排查

### 长提示关闭 Flash Attention 时的显存问题

使用 `-fa off` 时，非 FA Vulkan 图需要物化较大的 KQ/softmax 中间张量，大小随 `n_kv * n_ubatch * n_query_heads` 增长。在 8 GB Vega 56 上运行 nanbeige4.3 3B（44 个逻辑层、48 个 query head）这类模型时，默认 `llama-server` 的 fit 可能在分配 KV cache 或 compute buffer 时耗尽显存。已复现的默认设置失败日志：

```text
ggml_vulkan: Device memory allocation of size 2063597568 failed.
ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory
```

同一模型加 `-fa off -c 4096` 可以正常启动。如果确实要关闭 Flash Attention，请减小上下文长度（`-c`）和/或 batch 大小（`-b`、`-ub`）。在目标 GPU 上保持 `-fa on` 通常更快，且 attention workspace 小得多。之前的 server 日志中 960 MiB KV 分配失败也属于同类问题：前面的分配已经占掉剩余显存，KV buffer 只是最后失败的分配。

### 512 宽 head 的共享内存限制

512 宽 head 必须保持 4 行 staging 配置。16 行 staging tile 会超出 Vega 共享内存上限，并导致 Gemma 严重回归。修改调优代码时，必须保持 512 宽分支与 128/256 宽分支分离，并保留共享内存和 workgroup 检查。

### 大于 256 宽 head 与非 F16 cache

U2 F16 加载兼容只适用于 head 维度恰好为 256 或 512 的 scalar F16 K/V。其他 head 维度和 cache 类型继续使用原有 shader 路径或有效的回退配置，不属于本次调优目标。

### 平台范围

本分支只改变 Windows AMD 专有 Vulkan GCN 行为。Linux Vulkan、RDNA GPU、NVIDIA、Intel 和其他后端刻意保持上游行为。README 中的数字来自目标 Windows Vega 56 系统，不应直接推广到其他硬件或驱动。

### 快速理解基准数据

- `pp4096`/`pp8192` 测的是提示预填充吞吐，不是生成速度。
- `llama-bench` 的 `-ngl` 接受数字（例如 `-ngl 99`），不接受 `-ngl all`。
- `-n 0` 关闭生成，只测预填充。
- `llama-server` 打印的是累计 prompt-processing 吞吐，不是每个分块的瞬时速度。
- 最终调优决策建议使用 `-r 3` 或更多；上表为快速 A/B 对比使用 `-r 1`。

## Windows Vulkan 构建

### GitHub Actions 构建 workflow

仓库有两个手动触发（`workflow_dispatch`）的 workflow：

- `.github/workflows/build-win-vulkan-gcn-fa-prefill.yml`：构建 `fix/vulkan-gcn-fa-prefill`，上传 artifact `llama-win-vulkan-fa-fix`，生成压缩包 `llama-win-vulkan-fa-fix-<sha>.zip`，并创建 tag 为 `build-<UTC 时间戳>-vulkan-gcn-fa-prefill-<sha>-run<run>-attempt<attempt>` 的 GitHub Release。
- `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml`：构建 `prism/vulkan-gcn-fa-prefill`，上传 artifact `llama-win-vulkan-fa-prism`，生成压缩包 `llama-win-vulkan-fa-prism-<sha>.zip`，并创建 tag 为 `build-<UTC 时间戳>-prism-vulkan-gcn-fa-prefill-<sha>-run<run>-attempt<attempt>` 的 GitHub Release。

tag 以 UTC 编译时间戳（`yyyyMMdd-HHmmss`）开头，最新构建的 tag 字典序最大，因此始终排在最上方；release 正文写入分支、commit、UTC 时间和 run 链接。两个 workflow 都固定构建对应分支，不接受 ref 输入。

Workflow 运行在 `windows-2022`，安装 Vulkan SDK `1.4.357.0`，并配置通用 x64 Vulkan Release 构建：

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

构建完成后将 `build/bin/Release/*`（可执行文件、DLL 与 shader）打包为上述 zip，上传可执行文件、DLL 与压缩包作为 workflow artifact，并创建 `--latest` GitHub Release。产物面向 Windows x64 和支持 Vulkan 的 GPU；修复与调优只会在目标 Windows AMD 专有 GCN 驱动上生效。

Release 保留策略：两个分支都构建验证完成后，只保留最新的 fix Release 和最新的 prism Release（共两个），其余旧版本和实验版本 Release/tag 全部删除。

目标机器上的临时下载、解压目录和 profiling 日志必须放在仓库根目录下的 `E:\My_Files\Download\llamacpp\tmp`，不要放到 `C:\Users\...\AppData\Local\Temp`。验证最新两个构建后清理旧实验目录/压缩包，仅保留每个分支最新的解压构建用于本地测试。

### 本地构建

请按 [构建文档](docs/build.md) 配置 Vulkan 后端，并在目标 Windows Vega 56 机器上编译和测试。若要在本地复现 GitHub Actions 的构建，直接使用上面的 CMake 参数即可。

## 基准测试命令

在包含 `llama-bench.exe` 的目录下运行，模型路径按本机情况调整。

比较 F16 与 Q8_0 KV 的长提示预填充：

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -p 2048,4096,8192 -n 0 -r 1
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 -p 2048,4096,8192 -n 0 -r 1
```

在保持其他设置相同的前提下比较 Flash Attention 开关：

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on,off -ctk f16 -ctv f16 -b 2048 -ub 1024 -p 2048,4096,8192,16384 -n 0 -r 1
```

生成速度要单独测试，并指定上下文深度（`-d`）和正数生成长度（`-n`）；短生成长度不能代表长上下文 decode：

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -d 4096 -n 128 -r 1
```

测试时同时记录 GPU 核心/HBM 频率、功耗、温度和专用显存峰值。不要只根据理论 FLOPS 或任务管理器中的单一利用率百分比判断 shader 是否已充分利用硬件。

## 仓库结构与维护约定

- `master`：与上游对齐的参考分支，跟踪 `ggml-org/llama.cpp` 的 `master`，当前为 `38004c66c115636ed1c281e4f0d941f1da4bd963`（2027-01-02）。
- `fix/vulkan-gcn-fa-prefill`：默认开发分支，直接基于 `master` 加 Vega 56 Vulkan GCN 修复/调优。
- `prism/vulkan-gcn-fa-prefill`：Prism fork 分支，基于 `PrismML-Eng/llama.cpp` 的 `prism`（当前 `052d48e208a21802e818d84de66bf20f2f1f4860`）并移植同样的 Vega 56 Vulkan GCN 修复/调优。
- fix 相对 master 的代码修改仅限 [本项目是什么](#本项目是什么) 中列出的七个 Vulkan 文件；底层细节和被否决实验见 `docs/development/vulkan-vega56-prefill.md`。
- 文档和两个 Windows 构建 workflow 允许存在差异，但必须准确描述实际修复和 workflow 默认行为，不能引入代码行为变化。
- 不要把 512 宽的 4 行 staging 配置改成 16 行；共享内存检查是有原因的。
- 本 README 记录的优化要求优先于上游改动。与这些要求不冲突的上游更新都应保留；如果上游重写了相关逻辑，导致某项优化无法保留，应暂停并报告冲突，不要静默删除该优化。
- 不要在默认分支恢复临时环境变量开关（`GGML_VK_GCN_FA_*`、`GGML_VK_GCN_MMV_*`）、仅调试用日志或无关格式化改动。代码注释保持简洁，无关上游代码保持不动。
- 本机工作约定：本地没有 cmake/cl/ninja，必须通过 GitHub Actions 构建；代理为 `http://127.0.0.1:26561`；所有下载/临时脚本/日志放在 `E:\My_Files\Download\llamacpp\tmp`；单次构建约 15 分钟、产物约 40 MB；通过代理下载 artifact 可能超时，使用可续传 `curl -C -`。
- 当前最终验证基线（Windows Vega 56，AMD 专有 Vulkan，32 KiB 共享内存）：
  - Qwen3.5 4B Q6_K 预填充：pp2048 `936.3`、pp4096 `894.7`、pp8192 `820.3-828.6`、pp16384 `705.5 t/s`。
  - Qwen3.5 4B Q4_K_XL 解码：`tg128/tg256` `57.7-57.8 t/s`（原 `55.7-56.2`，+2.7~3.7%）；`-b 1` PPL = `5.0951`。
  - 其他模型预填充：k2-Horizon 4B pp4096 `647.0`、nanbeige4.3 3B pp4096 `367.0`、Qwen3.5 0.8B pp4096 `3954.2 t/s`；Gemma 4 E2B 在波动范围内。
  - 其他模型解码 `tg128`：Gemma 4 E2B `72.9`、k2-Horizon `61.3`、Qwen3.5 0.8B `128.0`、nanbeige4.3 `43.0 t/s`。
  - Qwen3.5 4B Q4_K_XL 长上下文 server 解码：2K 约 51 t/s、4K 约 50、8K 约 46、12K 约 47.5、16K 约 46.4、20K 约 44.3 t/s；8K 时 FA 约占 decode 的 6.5%。

## 同步上游与分支移植

### 1. 将 `master` 同步到 `ggml-org/llama.cpp`

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git   # 只有缺失时添加，先用 git remote -v 确认
git fetch upstream master
git switch master
git merge --ff-only upstream/master
```

如果 fast-forward 失败，先检查本地 `master`；它应只跟踪上游。同步后更新本 README 中的上游 master SHA。

### 2. 用 `master` 更新 `fix/vulkan-gcn-fa-prefill`

```sh
git switch fix/vulkan-gcn-fa-prefill
git merge master
```

解决 Vulkan 文件冲突时，按本 README 记录的优化要求保留专项优化，同时接纳不冲突的上游改动。如果上游重写导致某项已记录优化无法保留，应暂停并报告，不要静默改变优化。然后重点检查/确认：

- `ggml_vk_amd_large_tile_supported()`：Windows AMD 专有 GCN 对 `GGML_TYPE_COUNT`、`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`F16` 返回 true；整数路径保持 false；RADV GCN 保留自己的类型表。
- `ggml_vk_load_shaders()` 芯片调优：Windows GCN 专有驱动在通用芯片调优之后覆盖 `l_warptile_mmq = {512,128,128,32,64,32,2,2,8,1,64}`、`l_mmq_wg_denoms = {128,128,1}`、`l_warptile = {256,128,128,16,64,64,2,4,4,1,64}`；GCN 解码 matvec 设置 `rm_iq = rm_kq`。
- `get_fa_tuning_params_scalar()` Windows GCN 分支：512 宽使用 `block_rows=4, block_cols=16, d_split=16, row_split=4`（不变）、`shmem_staging=1`、`workgroup_size=4*subgroup_size`；256/128 宽使用 `block_rows=16, block_cols=32, d_split=16, row_split=8, shmem_staging=1, workgroup_size=8*subgroup_size`，并保留共享内存/workgroup 有效性检查。不要把 16 行配置用于 512 宽 head。
- `get_fa_pipeline_state()`：Windows GCN scalar F16 K/V 且 head 为 256/512 时启用 `FA_FLAG_AMD_WINDOWS_F16_U2`。
- `ggml_vk_flash_attn()`：`use_mask_opt` 不再排除 GCN；`amd_gcn_split_k_limit` 仅在 `KV > 16384` 生效（强制 split `CEIL_DIV(KV, 2048)`），split-K scratch 按 16 MiB 阶梯增长。
- 解码 shader 中 `mul_mat_vec_q4_k/q5_k/q6_k/iq4_xs.comp` 保留 B 向量加载提升；`q6_K` 不包含每行 shared memory scale cache/barrier。行循环采用上游固定 `NUM_ROWS`，尾部迭代复用最后一个有效行；循环边界不是 Vega 专项优化。
- 代码中不得残留 `GGML_VK_GCN_*` 实验环境变量。

### 3. 从 `PrismML-Eng/llama.cpp` 更新 `prism/vulkan-gcn-fa-prefill`

Prism 上游 remote 为 `prism`（`https://github.com/PrismML-Eng/llama.cpp.git`），分支 `prism`。

```sh
git fetch prism prism
git switch prism/vulkan-gcn-fa-prefill
git merge prism/prism
```

Prism 在 `ggml-vulkan.cpp` 有 fork 自定义代码，并在 `flash_attn.comp`/`flash_attn_base.glsl` 中有自定义 `PQ2_0M` 量化处理（以及其他文件）。禁止用 fix 分支的整个 Vulkan 文件覆盖 Prism 文件；只移植 Vega 56 GCN hunk，保留 Prism 特有条目。

### 4. 将 fix 的改动移植到 `prism/vulkan-gcn-fa-prefill`

可用的比对命令：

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

`flash_attn.comp`/`flash_attn_base.glsl` 两分支的预期差异只有 Prism 的 `PQ2_0M` 处理；保留 Prism 版本并确认 GCN mask/调优/U2 hunk 都在。四个 `mul_mat_vec_*` 解码 shader 除 `iq4_xs` 一个上游 cast 修复外没有 Prism 定制差异，可直接应用这些 hunk。`ggml-vulkan.cpp` 需按第 2 步清单逐项手动移植到 Prism 文件（函数/标记位置不同，行号不同）。两个 workflow 与 README 保持分支专用（`build-win-prism-vulkan-gcn-fa-prefill.yml`、Prism artifact/release 名称）。

### 5. 构建、验证并清理 Release

1. 将两个分支提交并推送到 `origin`。
2. 触发两个 workflow（GitHub UI 或 REST `workflow_dispatch`），前台阻塞等待完成，并将两个产物下载到 `E:\My_Files\Download\llamacpp\tmp`。
3. 回归验证：
   - 预填充：Qwen3.5 4B Q6_K `pp2048/4096/8192/16384`、Gemma 4 E2B（512 宽保护）、k2-Horizon/nanbeige（128 宽）。
   - 解码：Qwen3.5 4B Q4_K_XL `tg128/tg256` 及其他模型；batch=1 PPL（`-b 1 -c 128`）必须与基线一致；预填充 PPL 与基线一致。
   - Prism 分支额外确认 ternary-Bonsai/PQ2_0M 模型仍能正常加载运行（Prism 特有条目未受影响）。
4. 只保留最新 fix Release 和最新 prism Release，其余 Release/tag 全部删除；`tmp` 下每个分支仅保留最新解压构建，清理旧实验目录/压缩包。

### 已否决实验 / 不要重复

预填充：`-ub 2048`（显存导致上下文太小）、GDN/norm/GLU/elementwise 进一步优化（GDN 约 3.4%，norm+elementwise 约 3-4%，收益低）、FA tile 变体、打包 f16x2 QK 点积（`ACC_F16`+`dot_product_v2`）、f32 累加、量化 matmul `BK=16/64`。解码：large workgroup（`DMMV_WG_SIZE_LARGE`）、其他 K-quant/标准量化行数、小矩阵 large workgroup、量化 `q8_0` KV cache、模型侧 `lm_head` 再量化、NORM/CPY/GLU 融合（为便于跟主线而放弃）。详细数据见 README 第 5-7 节和 `docs/development/vulkan-vega56-prefill.md`。

## 官方 llama.cpp

`llama.cpp` 项目的主要目标是以最少的配置，在本地和云端的广泛硬件上实现大语言模型（LLM）和多模态大语言模型（MLLM）的推理，并提供先进的性能。

`llama.cpp` 项目基于 [ggml](https://github.com/ggml-org/ggml) 库构建。

## 快速开始

安装 `llama.cpp` 的几种方式：

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- 访问 https://llama.app 并按说明操作
- 使用 Docker 运行 - 参见 [Docker 文档](docs/docker.md)
- 从 [releases 页面](https://github.com/ggml-org/llama.cpp/releases)下载预编译二进制文件
- 克隆本仓库并从源码构建 - 参见[构建指南](docs/build.md)

安装后：

```sh
# 直接从 Hugging Face 下载并运行模型
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# 启动兼容 OpenAI API 的服务器
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="使用 `llama cli` 运行 VLM" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>使用 <b>llama cli</b> 运行 VLM</i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat 内置聊天应用，连接运行 Qwen 3.6 的 `llama serve`" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat，内置聊天应用，连接运行 Qwen 3.6 的 <b>llama serve</b></i>
        </td>
    </tr>
<table>

## 文档

#### 工具

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [文本转语音（TTS）模型](docs/multimodal/tts.md)
- [GBNF 语法](grammars/README.md)

#### 开发

- [如何构建](docs/build.md)
- [在 Docker 上运行](docs/docker.md)
- [在 Android 上构建](docs/android.md)
- [多 GPU 使用](docs/multi-gpu.md)
- [性能问题排查](docs/development/token_generation_performance_tips.md)
- [GGML 技巧](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [补全](docs/completions.md)
- [模型](docs/models.md)
- [发布流程](docs/release.md)

## 贡献

- 欢迎贡献者提交 PR
- 将根据贡献邀请协作者
- 维护者可以向 `llama.cpp` 仓库的分支推送，并将 PR 合并到 `master` 分支
- 欢迎帮助管理 issues、PR 和项目！
- 更多信息请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)

## 致谢

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - 单头文件 HTTP 服务器和客户端库，用于 `llama-server`、`llama-cli` 和模型下载 - MIT License
- [google/wuffs](https://github.com/google/wuffs) - 单文件图像格式解码器，用于多模态子系统 - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - 单头文件 JSON 库，用于多个工具和示例 - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - 单头文件音频格式解码器，用于多模态子系统 - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - 单头文件进程启动方案，用于 C 和 C++，用于 `llama-server`、`llama service` 和多模态子系统 - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - 快速的非加密哈希算法，用于 `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - C 语言 SHA-1 实现，用于 `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 实现，用于 `llama-server`、多模态子系统和 `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - 单头文件位旋转辅助函数，由 `sha256.c` 使用 - MIT License
- [google/shaderc](https://github.com/google/shaderc) - 着色器编译库，由 Vulkan backend 使用 - Apache 2.0 License
