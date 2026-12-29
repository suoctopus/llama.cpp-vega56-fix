# llama.cpp Vega 56 Windows Vulkan 修复

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>针对 Windows Vega 56 Vulkan Flash Attention 预填充卡顿的定向修复</b>

[English](README.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [维护者 PR](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [开发统计](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## 本项目是什么

本仓库是从官方 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 派生的定向修复，重点解决 Windows 平台 Radeon RX Vega 56 使用 AMD 专有 Vulkan 驱动、开启 Flash Attention 后，长提示预填充异常变慢的问题。它不是新的推理引擎，也不是 llama.cpp 官方仓库；除下文列出的修复外，其余功能继续沿用上游 llama.cpp。

默认分支和主要维护分支为 `fix/vulkan-gcn-fa-512-prefill`，后续开发都在该分支内进行。与 `master` 的代码差异刻意保持最小：只有 `ggml/src/ggml-vulkan/ggml-vulkan.cpp`、`ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` 和 `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl` 中涉及 Windows Vulkan GCN Flash Attention 预填充性能的部分与上游不同，其余代码均与上游保持一致。除这些代码外，仅构建 workflow 和文档存在差异。

修复刻意限制在 Windows AMD 专有 Vulkan 驱动的 GCN scalar Flash Attention 路径，避免改变 Linux、其他显卡或其他缓存类型的默认行为。

## 问题现象

- Windows 下使用 Radeon RX Vega 56 和 AMD 专有 Vulkan 驱动时，开启 `-fa on` 后，提示较长时预填充会明显卡顿，吞吐随上下文增长而异常下降。
- 同一显卡在 Debian/Linux Vulkan 环境下没有观察到同样现象；关闭 Flash Attention 也可绕过问题。
- 问题集中在 K/V attention head 较大（维度不小于 256）且 shader 按 F16 处理 K/V 的 Vulkan scalar Flash Attention 路径。Vulkan 先将某些缓存类型反量化为 F16 时也可能走此路径。它不是模型参数溢出或 KV cache 数值溢出。

## 根因与证据

现有日志确认瓶颈在 Vulkan scalar Flash Attention 路径，但还不能确定 Windows 与 Linux 的精确差异。Vega 56 报告 `matrix cores: none` 和 `int dot: 0`；FA 使用 scalar kernel，非 FA attention 则使用独立的 tiled matmul 和 softmax kernel。Gemma 4 还会跨层共享 KV，并在这些层前裁掉非输出 token，因此长提示处理可能变成 query 行数很少、KV 很长的 FA dispatch，这与 Qwen3.5 不同。

- 目标 Radeon RX Vega 上运行 `llama-bench -p 8192`，FA 开为 389.63 t/s，FA 关为 1689.20 t/s。Vulkan timings 显示，KV 长度增至 8192 时，full-attention 的 `FLASH_ATTN_EXT` 单次调用已达数百毫秒。
- Pipeline 统计中部分 variant 使用 256 VGPR，并产生 672 到 1920 字节 scratch，与寄存器 spill 的现象一致。
- 构建 `79fb5c1` 在 16384 token 的 A/B 测得 FA 开 217.65 t/s、FA 关 1707.43 t/s。该构建同时使用 4x32 tile 和自定义 split-K，无法区分单项调度变化的影响。
- 上游 RDNA2 报告也观察到没有矩阵核心时 scalar FA 会随上下文长度显著变慢。其 4-row 结果可作为测试小 tile 的依据，但不能证明 Vega 56 已被修复。

## 修复内容

所有改动均限定在 Windows（`_WIN32`）、AMD 专有 Vulkan 驱动、`AMD_GCN` 架构环境下，不会把 attention 转移到 CPU。

### Windows GCN scalar FA 调度

- Windows AMD 专有 GCN 下限制 scalar FA tile 行数：head 维度超过 128 时最多 8 行，超过 256 时最多 4 行，以减轻寄存器 spill。
- 对 head 维度大于 128 且 KV 长度至少为 4096 的 scalar FA，提高 `split_k`，使每个 workgroup 最多扫描约 2048 个 KV 条目。split-K scratch 按 16 MiB 阶梯向上取整，避免跨 KV 阈值时反复重建 buffer。
- 保留原有 mask-block skip 的 shape 条件；在 GCN 上 256 宽 head 仍不启用该优化。

### AMD Windows F16 K/V 加载兼容

AMD Windows 驱动会把 `f16vec4` SSBO 读取拆成 4 次 16-bit 加载。shader 现在以 `uvec2` 读取 F16 K/V，并通过 `fa_load_k4()`、`fa_load_v4()` 使用 `unpackFloat2x16`/`unpackHalf2x16` 解包。新增的 `FA_FLAG_AMD_WINDOWS_F16_U2` pipeline flag（bit 8192）仅在 Windows AMD GCN、256 或 512 宽 head 的 scalar F16 attention 上启用。

### 512 宽 head 预填充调优

在 subgroup size 为 64 的设备上，512 宽 head 预填充（`n_rows > 8`）使用：

- `d_split = 16`
- `block_rows = 4`
- `block_cols = 16`
- 开启共享内存 K/V staging
- workgroup size = `subgroup_size * 4`（256 线程）

仅当 head 维度为 64 的倍数且共享内存检查通过时应用；否则保留原有配置。512 宽 head 路径必须保留 4 行 staging 配置，因为 16 行 tile 会超出 Vega 设备的共享内存上限。

### 256 宽 head 预填充调优

在 subgroup size 为 64 的设备上，256 宽 head 预填充（`n_rows > 8`）使用：

- `d_split = 16`
- `block_rows = 16`
- `block_cols = 32`
- `row_split = 8`
- 开启共享内存 K/V staging
- workgroup size = `subgroup_size * 8`（512 线程）

更高的 tile 配合共享内存 K/V staging 可将长 KV 下每个 token 重复读取全局 K/V 的量降低约一半。仅当 head 维度为 64 的倍数、workgroup 限制满足且共享内存检查通过时应用；否则保留原有配置。

### 128 宽 head 预填充调优

同一套基于形状的规则也扩展到 subgroup size 为 64 设备的 128 宽 head 预填充（`n_rows > 8`）：

- `d_split = 16`
- `block_rows = 16`
- `block_cols = 32`
- `row_split = 8`
- 开启共享内存 K/V staging
- workgroup size = `subgroup_size * 8`（512 线程）

它复用与 256 宽配置相同的对齐、workgroup 上限和共享内存检查，任一检查不通过时回退到原有配置。这样无需模型专用代码即可覆盖 k2-Horizon 4B、nanbeige4.3 3B 等 128 宽 GQA head 的模型。

## 验证结果

在 Windows 平台的 Radeon RX Vega 56 和 AMD 专有 Vulkan 驱动上验证。

Gemma 4 E2B Q4_K，`llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`：

| KV cache | 构建 | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| f16 | `311a3ae`（修复前） | 1947.18 | 1513.35 | 1041.47 |
| f16 | `e8f1937`（修复后） | 2698.02 | 2589.57 | 2270.83 |
| q8_0 | `311a3ae`（修复前） | 1963.91 | 1505.83 | 1044.22 |
| q8_0 | `e8f1937`（修复后） | 2677.46 | 2563.16 | 2274.09 |

较早的运行中，关闭 FA 的 f16 预填充在 8192 token 测得 2377.66 t/s。开启 FA 的长上下文预填充现在接近 FA off 参考速度，不再随上下文增长而大幅下降。

Qwen3.5 4B Q4_K，`llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -ctk q8_0 -ctv q8_0`，256 宽 head 调优前后对比以及关闭 FA 的 f16 参考：

| KV cache | 构建 | pp2048 | pp4096 | pp8192 | pp12288 | pp16384 | pp20272 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q8_0 | `ac3ea34`（修复前） | 557.03 | 525.70 | 479.83 | 440.52 | 407.50 | 380.27 |
| q8_0 | `e8f1937`（修复后） | 569.75 | 549.66 | 518.99 | 495.29 | 471.98 | 449.73 |
| f16 | FA off 参考 | 561.37 | 549.60 | 527.57 | 510.93 | 487.82 | 468.85 |

256 宽 head 修复使 Qwen3.5 4B 在 20K token 的长上下文预填充提升约 18%，并接近 FA off 参考速度。

128 宽 head A/B，`llama-bench -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`：

| 模型 | 构建 | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| k2-Horizon 4B Q4_K_M | `0de2896`（修复前） | 416.56 | 312.81 | 226.79 |
| k2-Horizon 4B Q4_K_M | `ba2f625`（修复后） | 469.53 | 406.04 | 319.72 |
| nanbeige4.3 3B Q4_K_M | `0de2896`（修复前） | 243.40 | 191.14 | 128.62 |
| nanbeige4.3 3B Q4_K_M | `ba2f625`（修复后） | 277.46 | 235.72 | 184.11 |

128 宽修复使 k2-Horizon 4B 和 nanbeige4.3 3B 在 8192 token 下的预填充提升约 41% 到 43%。8192 token 的 Q8_0 KV 也分别提升到 319.06 t/s 和 183.61 t/s。新构建在旧模型上的回归检查在误差范围内：Gemma 4 E2B f16 FA on pp8192 为 2259.73 t/s（之前 2273.37），Qwen3.5 4B q8_0 pp8192/pp16384 为 518.97/470.46 t/s（之前 518.99/471.98）。

在 512 token、4 分块的本地语料上，开启 FA 的 PPL 与关闭 FA 高度接近：

| 模型 | FA on | FA off |
| --- | ---: | ---: |
| Gemma 4 E2B | 74.2610 | 74.4031 |
| Qwen3.5 4B | 6.2984 | 6.2821 |

详细排查记录和复现说明见 [Windows Vulkan prefill slowdown on Vega 56](docs/development/vulkan-vega56-prefill.md)。

## Windows Vulkan 构建

### GitHub Actions workflow

`.github/workflows/build-win.yml` 在手动 `workflow_dispatch` 时默认构建 `fix/vulkan-gcn-fa-512-prefill` 分支。`ref` 输入默认值为 `fix/vulkan-gcn-fa-512-prefill`；仅在明确需要测试其他 ref 时才传入其他分支、tag 或 commit。

Workflow 运行在 `windows-2022`，安装 Vulkan SDK 1.4.357.0，并使用以下参数配置通用 x64 Vulkan Release 构建：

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

构建完成后打包为 `llama-win-vulkan-fa-fix-<sha>.zip`，上传可执行文件和 DLL 作为 workflow artifact，并创建 tag 为 `vulkan-fix-<sha>-run<run>-attempt<attempt>` 的 GitHub prerelease。

### 本地构建

请按 [构建文档](docs/build.md) 配置 Vulkan 后端，并在目标 Windows Vega 56 机器上编译和测试。

## 基准测试

下面的 `-ngl 99` 表示请求 offload 到 GPU 的层数上限；`llama-bench` 的 `-ngl` 接受数字或数字范围，不接受 `all`。

比较 F16 与 Q8 KV 的长提示预填充：

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-f16.log
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-q8.log
```

比较 Flash Attention 开关时保持模型、KV 类型和 batch 设置相同：

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on,off -ctk f16 -ctv f16 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-fa.log
```

生成速度测试应另测，并指定 `-d` 上下文深度和正数 `-n` 生成长度；否则短生成长度不能代表长上下文 decode。例如用 `-d 4096 -n 128` 测量 4K 上下文后的生成速度。测试时同时记录 GPU 核心/HBM 频率、功耗、温度和专用显存峰值。不要只根据理论 FLOPS 或任务管理器中的单一利用率百分比判断 shader 是否已充分利用硬件。

## 适用范围与维护约定

- 修复只改变 Windows AMD 专有 Vulkan GCN scalar Flash Attention 在 128、256、512 宽 head 下的预填充行为。
- Linux、其他 GPU 厂商、其他 AMD 架构、非 scalar 路径和其他 KV cache 类型保持原有 dispatch 行为。
- 512 宽 head 使用 4 行 tile 加共享内存 K/V staging；不要改为 16 行 tile，否则会超出 Vega 共享内存上限并导致性能回归。
- 除文档和 Windows 构建 workflow 外，与 `master` 的所有差异仅限上述三个 Vulkan 文件中的预填充性能代码。后续修改继续遵循最小化差异原则，其他部分与上游保持一致。

## 与官方 llama.cpp 同步

Windows Vulkan 构建 workflow 会 checkout 本仓库，默认构建 `fix/vulkan-gcn-fa-512-prefill`，不会直接构建上游 `master`。上游 `master` 仅作为更新来源：将其合并到本分支，解决 Vulkan 相关冲突后，再从本分支构建并在 Windows Vega 56 上回归测试。

本仓库保留上游的完整代码历史。首次添加上游 remote 后，可按以下方式同步：

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream
git switch fix/vulkan-gcn-fa-512-prefill
git merge upstream/master
```

如果 `upstream` remote 已存在，不要重复添加；先运行 `git remote -v` 确认。同步后重点检查 `ggml/src/ggml-vulkan/ggml-vulkan.cpp`、`ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` 和 `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`，确认调优仍只作用于 Windows AMD 专有 GCN scalar Flash Attention 路径，且 512 宽、256 宽和 128 宽 head 配置未被意外改变。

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
