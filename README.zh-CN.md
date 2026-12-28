# llama.cpp Vega 56 Windows Vulkan 修复

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>针对 Windows Vega 56 Vulkan Flash Attention 预填充卡顿的定向修复</b>

[English](README.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [维护者 PR](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [开发统计](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## 本项目是什么

本仓库是从官方 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 派生的定向修复分支，重点解决 Windows 平台 Radeon RX Vega 56 使用 AMD 专有 Vulkan 驱动、开启 Flash Attention 后，长提示预填充异常变慢的问题。它不是新的推理引擎，也不是 llama.cpp 官方仓库；除下文列出的修复外，其余功能继续沿用上游 llama.cpp。

主要维护分支为 `fix/vulkan-gcn-sparse-prefill`。修复刻意限制在特定 Windows Vulkan GCN Flash Attention 路径，避免改变 Linux、其他显卡或其他 KV cache 类型的默认行为。

## 问题现象

- Windows 下使用 Radeon RX Vega 56 和 AMD 专有 Vulkan 驱动时，开启 `-fa on` 后，提示较长时预填充会明显卡顿，吞吐随上下文增长而异常下降。
- 同一显卡在 Debian/Linux Vulkan 环境下没有观察到同样现象；关闭 Flash Attention 也可绕过问题。
- 问题集中在 256 维 K/V attention head、F16 K/V cache 的 Vulkan scalar Flash Attention shader。它不是模型参数溢出或 KV cache 数值溢出。

## 根因与证据

目前证据指向 Windows AMD Vulkan 驱动为该 shader 变体生成的代码存在高寄存器压力和低效的 F16 向量读取：

- 一份 Windows pipeline 捕获中，较大的 16-row tile 使用 249 个 VGPR，并产生 736 字节 scratch；改成 8-row tile 后为 125 个 VGPR，且没有 scratch。寄存器不足时，shader 会把临时值 spill 到 scratch memory，再反复写入和读取。Flash Attention 在长提示中会多次访问不断增大的 K/V 数据，因此这类额外访存会放大为明显卡顿。
- 该路径的 `f16vec4` storage-buffer load 在 Windows 驱动生成的代码中表现不佳。修复将同一组四个 half 值按 packed `uvec2` 读取，再显式解包，以避免原来的低效加载形式。
- Linux 的 Vulkan 驱动和 shader compiler 路径不同，因此同一 GCN 硬件不一定出现相同的代码生成问题。

寄存器数据支持 spill 是主要瓶颈之一；此前 8x16 tile、packed load 和 Q-register caching 曾组合验证，但没有在目标 Vega 56 上逐项消融。当前 8x32 tile 是后续调优候选，尚未在目标驱动上跑基准。

详细记录见 [Windows Vulkan prefill slowdown on Vega 56](docs/development/vulkan-vega56-prefill.md)。

## 修复内容与适用范围

调优只在 Windows、AMD proprietary Vulkan driver、GCN、K/V head size 均不小于 256、K/V cache 均为 F16、scalar Flash Attention 路径且 query tile 至少有 4 行时启用。tile 还需通过设备的 shared-memory 支持检查。更小的 query tile 和其他路径保持原有调优。

- 选择 8 rows、32 columns、256-thread workgroup、沿用原有 dimension split、`row_split=4` 和 shared-memory staging，以降低 GCN 大 head attention shader 的寄存器压力，并减少 KV tile 数量。低行数 tile 继续使用原有 occupancy limiter，减少缓存争用。
- 对这个路径使用 packed `uvec2` F16 load 并显式解包。
- 该 tile 使用 packed F16 load；只有精确匹配 Q-register tile 条件时才启用 Q-register caching。
- 已撤销与该故障无关的 sparse MoE tile 修改和面向所有 GCN 的通用 row cap；此调优不改变 RDNA、其他平台、更小 head size 或 Q8 KV 路径的选择。

这是后端 shader 调度和加载策略的定向 workaround，不会修改模型文件或 GGUF 格式。

## 当前验证状态

Vulkan backend 在 Linux 构建通过，但这不能替代 Windows AMD 专有驱动验证。用户提供的目标 Vega 56 Windows 日志使用 `70c6731` 构建，启用 Flash Attention，对 Qwen3.5-4B 测得：

| 提示长度 | F16 KV | Q8_0 KV |
|---:|---:|---:|
| 4,096 | 510.29 t/s | 507.45 t/s |
| 8,192 | 481.98 t/s | 483.40 t/s |
| 16,384 | 434.98 t/s | 435.94 t/s |

这组数据确认了该构建在上述模型和提示长度下可以完成预填充；它不是新旧版本的严格 A/B，也没有测量生成速度、GPU 峰值显存或 shader 硬件计数器。Q8 KV 将日志中的 KV allocation 降低约 47%，但这些预填充测试没有显示可重复的吞吐提升，因此 Q8 应首先视为显存节省选项，而不是速度保证。

## Windows Vulkan 构建和基准测试

请按 [构建文档](docs/build.md) 配置 Vulkan 后端，并在目标 Windows Vega 56 机器上编译和测试。下面的 `-ngl 99` 表示请求 offload 到 GPU 的层数上限；`llama-bench` 的 `-ngl` 接受数字或数字范围，不接受 `all`。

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

## 与官方 llama.cpp 同步

Windows Vulkan 构建 workflow 会 checkout 本仓库，默认构建 `fix/vulkan-gcn-sparse-prefill`；它不会直接构建上游 `master`。上游 `master` 仅作为更新来源：将其合并到修复分支，解决 Vulkan 相关冲突后，再从修复分支构建并在 Windows Vega 56 上回归测试。

本仓库保留上游的完整代码历史。首次添加上游 remote 后，可按以下方式同步：

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream
git switch fix/vulkan-gcn-sparse-prefill
git merge upstream/master
```

如果 `upstream` remote 已存在，不要重复添加；先运行 `git remote -v` 确认。同步后重点检查 `ggml/src/ggml-vulkan/ggml-vulkan.cpp`、`ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` 和 `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`，并确认调优仍被限制在上述 Windows GCN 大 head F16 scalar FA 条件下。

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
            <i>Llama Chat 内置聊天应用，连接运行 Qwen 3.6 的 <b>llama serve</b></i>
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
- [google/wuffs](https://github.com/google/wuffs) - 单文件图像格式解码器，用于多模态子系统 - Apache 2.0 或 MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - 单头文件 JSON 库，用于多个工具和示例 - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - 单头文件音频格式解码器，用于多模态子系统 - Public domain 或 MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - C 和 C++ 单头文件进程启动方案，用于 `llama-server`、`llama service` 和多模态子系统 - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - 快速的非加密哈希算法，用于 `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - C 语言 SHA-1 实现，用于 `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - C 语言 SHA-256 实现，用于 `llama-server`、多模态子系统和 `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - 单头文件位旋转辅助函数，由 `sha256.c` 使用 - MIT License
- [google/shaderc](https://github.com/google/shaderc) - 着色器编译库，由 Vulkan backend 使用 - Apache 2.0 License
