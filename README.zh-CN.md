# llama.cpp Vega 56 Windows Vulkan 修复 — Prism Fork 分支

本分支在 **PrismML 的 llama.cpp fork** 之上，加入了 Windows AMD 专有 Vulkan 驱动下 **Radeon RX Vega 56（GCN）** 的 Flash Attention 修复以及预填充/解码优化。

本仓库**不是**官方 llama.cpp 仓库，也**不是** PrismML 官方仓库。上游来源见下文。

## 上游来源

本分支来自两个上游项目：

1. **基础项目**：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 的 `master` 分支。本仓库的 `master` 参考分支当前同步到上游 commit `6f307ed553de21f8b0164268d3d32fafea76cef9`（2026-12-30）。
2. **Prism fork**：[PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) 的 `prism` 分支（内部开发名 `prism-v7`）。Prism fork 是 [Bonsai](https://huggingface.co/collections/prism-ml/bonsai) 模型系列对应的 llama.cpp 主线，新增了低比特格式和运行时特性（例如 `PQ2_0`/`Q2_0_g64` ternary 格式、dspark 推测解码、`kv-mean-center` 等 Prism 定制内容）。本分支当前同步到 Prism `prism` commit `052d48e208a21802e818d84de66bf20f2f1f4860`（2026-12-30）。

Prism 上游的模型/二进制兼容说明（ternary 模型文件选择、dspark 使用方式等）请参考 Prism 上游 `README.md` 和 `Bonsai-demo`。本分支的 Vega 56 修改不改变 Prism 的低比特格式或模型加载逻辑。

本仓库：`suoctopus/llama.cpp-vega56-fix`，分支 `prism/vulkan-gcn-fa-prefill`。

## 分支与当前同步状态

| 分支 | 基线 | 用途 |
| --- | --- | --- |
| `master` | `ggml-org/llama.cpp` `master` | 与上游对齐的参考分支，当前 `6f307ed553de21f8b0164268d3d32fafea76cef9`。 |
| `fix/vulkan-gcn-fa-prefill` | `master` | 默认分支，在上游 llama.cpp 上保留 Vega 56 Vulkan GCN 修复/优化。 |
| `prism/vulkan-gcn-fa-prefill` | `PrismML-Eng/llama.cpp` `prism` @ `052d48e208a21802e818d84de66bf20f2f1f4860` | 在 Prism 分支上移植同样的 Vega 56 Vulkan GCN 修复/优化。 |

当前分支内容已包含 Prism 上游 `052d48e208a21802e818d84de66bf20f2f1f4860`、完整的 Vega 56 移植和详细 README。后续同步必须保持跟踪 Prism 上游，同时保留下面列出的 Vega 56 移植改动；如果本分支由快照提交创建，下一次 `git merge prism/prism` 会补齐上游祖先关系，已应用的上游文件通常会自动保持相同内容。

## 已移植的 Vega 56 改动（需与 fix 分支同步）

所有改动仅作用于 Windows + AMD 专有 Vulkan 驱动 + GCN 架构（Vega 56/64；wave64、无 matrix cores、无 integer dot、32 KiB 共享内存）。其他平台必须保持上游行为。

1. **Windows GCN scalar Flash Attention 预填充修复**
   - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
     - `get_fa_tuning_params_scalar()`：Windows GCN scalar FA 形状调优：
       - 512 宽 head：`block_rows=4, block_cols=16, d_split=16, row_split=4`、`shmem_staging=1`、`workgroup_size=4*subgroup_size`。
       - 256/128 宽 head：`block_rows=16, block_cols=32, d_split=16, row_split=8`、`shmem_staging=1`、`workgroup_size=8*subgroup_size`，保留共享内存/workgroup 有效性检查。
       - 行数上限：512 宽最多 4 行，256 宽最多 8 行。
     - `get_fa_pipeline_state()`：256/512 宽 scalar F16 K/V 使用 `FA_FLAG_AMD_WINDOWS_F16_U2`。
     - `ggml_vk_flash_attn()`：`amd_gcn_split_k_limit` 仅当 `HSK > 128 || HSV > 128` 且 `KV > 16384` 时生效；强制 split `CEIL_DIV(KV, 2048)`；split-K scratch 按 16 MiB 阶梯增长。
   - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`
     - Prism 在这两个文件中包含自定义 `PQ2_0M` dequant 逻辑；我们的 GCN 改动已与 Prism 特有条目共存。禁止用 fix 分支的整个文件覆盖 Prism 版本。

2. **Windows GCN matmul 大 tile**
   - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
     - `ggml_vk_amd_large_tile_supported()`：Windows AMD 专有 GCN 对 `GGML_TYPE_COUNT`、`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`F16` 返回 true；整数路径保持 false；RADV GCN 保留自己的类型表。
     - `ggml_vk_load_shaders()` 芯片调优（在通用调优之后覆盖）：
       - `l_warptile_mmq = { 512, 128, 128, 32, 64, 32, 2, 2, 8, 1, 64 }`
       - `l_mmq_wg_denoms = { 128, 128, 1 }`
       - `l_warptile = { 256, 128, 128, 16, 64, 64, 2, 4, 4, 1, 64 }`
     - GCN 解码 matvec：`rm_iq = rm_kq`（每 workgroup 4 行而非 8 行）。

3. **FA mask-opt 与 split-K 后续调优**
   - `ggml_vk_flash_attn()`：`use_mask_opt` 不再排除 AMD GCN（此前仅 >256 宽 head 启用）；128/256 宽 head 也可跳过全可见 causal block 的 mask 加载/barrier。
   - `amd_gcn_split_k_limit` 阈值从 `KV >= 4096` 放宽为 `KV > 16384`；split-K scratch 按 16 MiB 阶梯增长以适配超长上下文。

4. **解码 GEMV shader 优化**
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp`
     - 将 activation B 向量加载提升到行循环外；Q6_K 移除每行 shared memory scale cache 与 `barrier()`，改为直接读取 scales。
     - 这四个文件与 fix 分支一致（IQ4_XS 同时包含上游 `scales_l` cast 修复）。

5. **CI / Release / 文档**
   - `.github/workflows/build-win-vulkan-gcn-fa-prefill.yml`（构建 `fix/vulkan-gcn-fa-prefill`）
   - `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml`（构建 `prism/vulkan-gcn-fa-prefill`）
   - Release tag 使用 UTC 时间戳前缀（`build-<yyyyMMdd-HHmmss>-...`），最新构建字典序最大，始终排在 GitHub Releases 最上方；两个 workflow 均创建带 `--latest` 的 Release，正文包含分支、commit、UTC 时间、run 链接。
   - 详细调查记录和完整基准历史见 `fix/vulkan-gcn-fa-prefill` 分支的 `README.md`、`README.zh-CN.md` 和 `docs/development/vulkan-vega56-prefill.md`。移植时同步更新两个 README。

## 验证基线与 Prism 专项检查

目标机器：Windows x64、Radeon RX Vega 56、AMD 专有 Vulkan 驱动、8 GB 显存、32 KiB 共享内存、无 matrix cores/integer dot。本地开发机没有 cmake/cl/ninja，构建通过 GitHub Actions 完成。

fix 分支当前实测基线（Prism 非定制模型应保持一致）：

- Qwen3.5 4B Q6_K 预填充 `-ub 1024`：pp2048 `936.3`、pp4096 `894.7`、pp8192 `820.3-828.6`、pp16384 `705.5 t/s`。
- Qwen3.5 4B Q4_K_XL 解码：`tg128/tg256` `57.7-57.8 t/s`（原 `55.7-56.2`，+2.7~3.7%）；batch=1 PPL（`-b 1 -c 128`）= `5.0951`。
- 其他模型预填充 pp4096：k2-Horizon 4B `647.0`、nanbeige4.3 3B `367.0`、Qwen3.5 0.8B `3954.2 t/s`；Gemma 4 E2B（512 宽保护）在波动范围内。
- 其他模型解码 `tg128`：Gemma 4 E2B `72.9`、k2-Horizon `61.3`、Qwen3.5 0.8B `128.0`、nanbeige4.3 `43.0 t/s`。
- Qwen3.5 4B Q4_K_XL 长上下文 `llama-server` 解码：2K 约 51 t/s、4K 约 50、8K 约 46、12K 约 47.5、16K 约 46.4、20K 约 44.3 t/s；8K 时 FA 约占 decode 的 6.5%。
- 预填充 PPL 与基线一致：Qwen3.5 4B Q6_K `5.7729`、Gemma 4 E2B `11.3278`、nanbeige4.3 3B `8.9008`。

**Prism 专项回归**：每次同步 Prism 上游或修改 `ggml-vulkan.cpp`/shader 后，必须确认 Prism ternary/PQ2_0M 模型（Bonsai）仍能正常加载并生成 token；确认 `PQ2_0M` 加载以及 `dspark` 等 Prism 特性未被影响。预填充/解码速度与 PPL 对照上面的基线；Gemma 4 E2B（512 宽保护）不得回归。

## 构建 workflow 与 Release 策略

两个 workflow 均手动触发（`workflow_dispatch`），运行在 `windows-2022`，安装 Vulkan SDK `1.4.357.0`，配置通用 x64 Release Vulkan 构建：

```text
-DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON
-DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_BORINGSSL=ON
-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_EXAMPLES=OFF
-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON
-DLLAMA_BUILD_SERVER=ON
```

- Prism 分支 workflow：`.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml`
  - artifact：`llama-win-vulkan-fa-prism`
  - 压缩包：`llama-win-vulkan-fa-prism-<sha>.zip`
  - tag：`build-<UTC 时间戳>-prism-vulkan-gcn-fa-prefill-<sha>-run<run>-attempt<attempt>`
- fix workflow（`build-win-vulkan-gcn-fa-prefill.yml`）也在仓库中，用于构建 fix 分支；请只触发与目标分支/产物对应的 workflow。
- 不要把 tag 时间戳格式改回 sha 前缀；Release 时间排序依赖该前缀。
- 最终 Release 保留策略：只保留最新 fix Release 和最新 prism Release（共两个），删除其余所有 Release/tag。`E:\My_Files\Download\llamacpp\tmp` 下每个分支只保留最新解压构建，清理旧实验目录/压缩包。
- 临时文件/下载统一放在 `E:\My_Files\Download\llamacpp\tmp`，不要放 `C:\Users\...\AppData\Local\Temp`。需要代理时使用 `http://127.0.0.1:26561`；artifact 下载可能超时，使用可续传 `curl -C -`。等待构建时前台阻塞保持可见，不要高频轮询。

## 更新与移植流程

### A. 从 Prism 上游更新 prism 分支

```sh
git remote add prism https://github.com/PrismML-Eng/llama.cpp.git   # 只有缺失时添加，先用 git remote -v 确认
git fetch prism prism
git switch prism/vulkan-gcn-fa-prefill
git merge prism/prism
```

解决冲突时保留 Prism 特有条目（`PQ2_0M`/ternary 格式、dspark、kv-mean-center、自定义 Vulkan 修改等）。更新本 README 中的 Prism 上游 SHA。禁止直接用 fix 分支的 `ggml-vulkan.cpp`、`flash_attn.comp`、`flash_attn_base.glsl` 整文件覆盖。

### B. 更新 `master` 与 `fix/vulkan-gcn-fa-prefill`

```sh
git fetch upstream master
git switch master
git merge --ff-only upstream/master
git switch fix/vulkan-gcn-fa-prefill
git merge master
```

解决冲突、构建验证 fix 分支后，更新两个 README 中的上游 master SHA。此步骤产生的新上游代码通常需要随着 Prism 上游同步一并进入 prism 分支（Prism 可能单独合并主线）。

### C. 将 fix 改动移植到 prism 分支

比对命令：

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

移植检查清单：

- `ggml-vulkan.cpp` 按 [已移植的 Vega 56 改动](#已移植的-vega-56-改动需与-fix-分支同步) 逐项搜索/移植：
  - `ggml_vk_amd_large_tile_supported()` 专有 GCN 类型表
  - `ggml_vk_load_shaders()` tile 覆盖（`512` mmq tile、`128` F16 tile、`rm_iq = rm_kq`）
  - `get_fa_tuning_params_scalar()` Windows GCN 512/256/128 分支和 guard
  - `get_fa_pipeline_state()` `FA_FLAG_AMD_WINDOWS_F16_U2`
  - `ggml_vk_flash_attn()` `use_mask_opt` 条件、`amd_gcn_split_k_limit`（`KV > 16384`）与 16 MiB scratch 阶梯
- 检查 `flash_attn.comp`/`flash_attn_base.glsl`：Prism 保留 `PQ2_0M` 分支，我们的 GCN 改动必须仍在。
- 四个 `mul_mat_vec_*` 解码 shader 预期没有 Prism 分歧；只应用 B 加载提升/barrier 移除 hunk（保留 `scales_l` cast 修复）。
- workflow 必须保持分支专用，禁止把 Prism workflow 改成构建 fix 分支（反之亦然）。
- 实验结束后移除所有临时 `GGML_VK_GCN_*` 环境变量。

### D. 构建、验证与清理

1. 提交并推送两个分支（如需推送 `master`、`fix/vulkan-gcn-fa-prefill`、`prism/vulkan-gcn-fa-prefill`）。
2. 触发两个 workflow，前台阻塞等待完成，将产物下载到 `E:\My_Files\Download\llamacpp\tmp`。
3. 执行 [验证基线与 Prism 专项检查](#验证基线与-prism-专项检查) 中的回归，包括 Prism 的 ternary-Bonsai/PQ2_0M 模型。
4. 只保留最新 fix 和 prism 两个 Release，删除其余 Release/tag；每个分支只保留最新解压构建，清理旧实验目录和压缩包。

## 约束与被否决实验

- **512 宽 head 禁止使用 16 行 tile/shared-memory staging**：会超出 Vega 共享内存并导致 Gemma 严重回归。必须保持 512 宽 4 行 staging 分支与 128/256 宽 16 行分支分离，并保留有效性 guard。
- 所有调优必须保持 `_WIN32` + AMD 专有驱动 + `AMD_GCN` 门控，不得影响 Linux Vulkan、RDNA、NVIDIA、Intel 或其他后端。
- 最终分支不得保留调试日志、实验环境变量开关或无关格式化改动。
- 已否决预填充实验：`-ub 2048`（显存不足、上下文太小）、GDN/norm/GLU/elementwise 进一步优化（收益低）、FA tile 变体、打包 f16x2 QK 点积（`ACC_F16`+`dot_product_v2`）、f32 累加、量化 matmul `BK=16/64`。
- 已否决解码实验：large workgroup（`DMMV_WG_SIZE_LARGE`）、其他 K-quant/标准量化行数、小矩阵 large workgroup、量化 `q8_0` KV cache、模型侧 `lm_head` 再量化（不动模型）、NORM/CPY/GLU 融合（为紧跟主线放弃）。
- 不得为了性能修改模型文件或 Prism 低比特格式代码。

## 文件地图

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`：GCN FA 调优、U2 标志、split-K 限制/scratch、matmul 大 tile、解码 `rm_iq`。
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` / `flash_attn_base.glsl`：GCN mask/split/U2 shader（保留 Prism `PQ2_0M`）。
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp`、`_q5_k`、`_q6_k`、`_iq4_xs`：解码 GEMV B 加载提升 / Q6_K barrier 移除。
- `.github/workflows/build-win-vulkan-gcn-fa-prefill.yml`：fix 分支 Actions 构建/Release。
- `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml`：prism 分支 Actions 构建/Release。
- `README.md`、`README.zh-CN.md`：本文档及英文版。
- `fix/vulkan-gcn-fa-prefill:docs/development/vulkan-vega56-prefill.md`：fix 分支完整调查历史。

## 上游链接与许可证

- 主线：https://github.com/ggml-org/llama.cpp （MIT）
- Prism 上游：https://github.com/PrismML-Eng/llama.cpp （分支 `prism`）
- Bonsai 模型/demo：https://huggingface.co/collections/prism-ml/bonsai 、https://github.com/PrismML-Eng/Bonsai-demo
- 本 fork：`suoctopus/llama.cpp-vega56-fix`，分支 `prism/vulkan-gcn-fa-prefill`

继承 llama.cpp 的 MIT 许可证；Prism 特有新增内容遵循其上游许可证/条款。
