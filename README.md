# llama.cpp Vega 56 Windows Vulkan Fix

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>A focused fix for Windows Vega 56 Vulkan Flash Attention prefill stalls</b>

[简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this fork

This repository is a focused fix derived from the official [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). It targets severe long-prompt prefill slowdowns on Windows with a Radeon RX Vega 56, AMD's proprietary Vulkan driver, and Flash Attention enabled. It is not a new inference engine or the official llama.cpp repository; apart from the fix described below, it continues to use upstream llama.cpp.

The default and maintenance branch is `fix/vulkan-gcn-fa-512-prefill`. All ongoing development happens on this branch. The code difference against `master` is intentionally kept minimal: only the Windows Vulkan GCN Flash Attention prefill changes in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`, and `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl` differ from upstream. Build workflow and documentation files are the only other differences.

The fix is deliberately limited to the Windows AMD proprietary Vulkan GCN scalar Flash Attention path so Linux, other GPUs, and other cache types keep their existing default behavior.

## Symptoms

- On Windows with a Radeon RX Vega 56 and AMD's proprietary Vulkan driver, enabling `-fa on` causes severe prefill stalls on long prompts, with throughput dropping abnormally as the context grows.
- The same behavior is not observed with Vulkan on Debian/Linux. Disabling Flash Attention also avoids the issue.
- The affected path is the Vulkan scalar Flash Attention shader for large K/V attention heads (256 dimensions or larger) when the shader processes K/V as F16. This can include cache types that Vulkan first dequantizes to F16. It is not model parameter overflow or KV cache value overflow.

## Root cause and evidence

The available logs identify the Vulkan scalar Flash Attention path as the bottleneck, but do not establish the exact Windows-versus-Linux cause. The Vega 56 reports `matrix cores: none` and `int dot: 0`; FA uses a scalar kernel while non-FA attention uses separate tiled matmul and softmax kernels. Gemma 4 also shares KV across layers and prunes non-output tokens before those layers, which can turn a long-prompt pass into a low-query-row, long-KV FA dispatch unlike Qwen3.5.

- On the target Radeon RX Vega system, `llama-bench -p 8192` reported 389.63 t/s with FA on and 1689.20 t/s with FA off. Vulkan timings show full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as KV length reaches 8192.
- Pipeline statistics reported 256 VGPRs and 672 to 1920 bytes of scratch for some variants, which is consistent with register spilling.
- The 16384-token A/B on build `79fb5c1` measured 217.65 t/s with FA on and 1707.43 t/s with FA off. That build combined a 4x32 tile with custom split-K, so it did not isolate either scheduling change.
- An upstream report on RDNA2 also measured scalar FA slowing sharply with context length when matrix cores were unavailable. Its 4-row result is useful evidence for testing smaller tiles, but it does not prove a Vega 56 fix.

## Fix summary

All changes are gated to Windows (`_WIN32`) with AMD's proprietary Vulkan driver and `AMD_GCN` architecture. No fallback to CPU is involved.

### Windows GCN scalar FA scheduling

- Cap scalar FA tile rows on Windows AMD proprietary GCN: 8 rows when either head dimension exceeds 128, and 4 rows above 256, to reduce register spill.
- For scalar FA with head dimensions above 128 and KV length of at least 4096, raise `split_k` so each workgroup scans at most about 2048 KV entries. The split-K scratch buffer is rounded up in 16 MiB steps so it is not rebuilt at every KV threshold.
- Keep the existing mask-block skip shape checks; on GCN it stays disabled for 256-wide heads.

### AMD Windows F16 K/V load workaround

The AMD Windows driver splits `f16vec4` SSBO reads into four 16-bit loads. The shader now reads F16 K/V as `uvec2` and unpacks with `unpackFloat2x16`/`unpackHalf2x16` through `fa_load_k4()` and `fa_load_v4()`. The new `FA_FLAG_AMD_WINDOWS_F16_U2` pipeline flag (bit 8192) enables this path only for scalar F16 attention on Windows AMD GCN with 256 or 512 wide heads.

### 512-wide head prefill tuning

For 512-wide heads during prefill (`n_rows > 8`) on subgroup size 64 systems, the fix uses:

- `d_split = 16`
- `block_rows = 4`
- `block_cols = 16`
- shared-memory K/V staging enabled
- workgroup size = `subgroup_size * 4` (256 threads)

The tuning is applied only when head dimensions are multiples of 64 and the shared-memory check passes; otherwise the previous tuning is kept. The 512-wide path deliberately keeps the 4-row staging configuration because the 16-row tile exceeds the Vega shared-memory budget.

### 256-wide head prefill tuning

For 256-wide heads during prefill (`n_rows > 8`) on subgroup size 64 systems, the fix uses:

- `d_split = 16`
- `block_rows = 16`
- `block_cols = 32`
- `row_split = 8`
- shared-memory K/V staging enabled
- workgroup size = `subgroup_size * 8` (512 threads)

The taller tile with shared-memory K/V staging roughly halves repeated global K/V reads per token at long KV. It is applied only when head dimensions are multiples of 64, workgroup limits are satisfied, and the shared-memory check passes; otherwise the previous tuning is kept.

### 128-wide head prefill tuning

The same shape-based rule is extended to 128-wide heads during prefill (`n_rows > 8`) on subgroup size 64 systems:

- `d_split = 16`
- `block_rows = 16`
- `block_cols = 32`
- `row_split = 8`
- shared-memory K/V staging enabled
- workgroup size = `subgroup_size * 8` (512 threads)

It uses the same alignment, workgroup-limit, and shared-memory checks as the 256-wide configuration and falls back to the previous tuning if any check fails. This covers models with 128-wide GQA heads (for example k2-Horizon 4B and nanbeige4.3 3B) without model-specific code.

## Validation results

Validated on a Radeon RX Vega 56 on Windows with AMD's proprietary Vulkan driver.

Gemma 4 E2B Q4_K, `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`:

| KV cache | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| f16 | `311a3ae` (before) | 1947.18 | 1513.35 | 1041.47 |
| f16 | `e8f1937` (after) | 2698.02 | 2589.57 | 2270.83 |
| q8_0 | `311a3ae` (before) | 1963.91 | 1505.83 | 1044.22 |
| q8_0 | `e8f1937` (after) | 2677.46 | 2563.16 | 2274.09 |

FA-disabled f16 prefill measured 2377.66 t/s at 8192 tokens in an earlier run. Long-context prefill with FA on now stays close to the FA-off reference instead of collapsing as KV grows.

Qwen3.5 4B Q4_K, `llama-bench -fa on -b 2048 -ub 1024 -r 1 -n 0 -ctk q8_0 -ctv q8_0`, before and after the 256-wide tuning, with an FA-disabled f16 reference:

| KV cache | Build | pp2048 | pp4096 | pp8192 | pp12288 | pp16384 | pp20272 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q8_0 | `ac3ea34` (before) | 557.03 | 525.70 | 479.83 | 440.52 | 407.50 | 380.27 |
| q8_0 | `e8f1937` (after) | 569.75 | 549.66 | 518.99 | 495.29 | 471.98 | 449.73 |
| f16 | FA off reference | 561.37 | 549.60 | 527.57 | 510.93 | 487.82 | 468.85 |

The 256-wide head fix improves long-context Qwen3.5 4B prefill by about 18% at 20K tokens and brings it close to the FA-off reference.

128-wide head A/B, `llama-bench -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 -r 1 -n 0 -p 2048,4096,8192`:

| Model | Build | pp2048 | pp4096 | pp8192 |
| --- | --- | ---: | ---: | ---: |
| k2-Horizon 4B Q4_K_M | `0de2896` (before) | 416.56 | 312.81 | 226.79 |
| k2-Horizon 4B Q4_K_M | `ba2f625` (after) | 469.53 | 406.04 | 319.72 |
| nanbeige4.3 3B Q4_K_M | `0de2896` (before) | 243.40 | 191.14 | 128.62 |
| nanbeige4.3 3B Q4_K_M | `ba2f625` (after) | 277.46 | 235.72 | 184.11 |

The 128-wide fix raises k2-Horizon 4B and nanbeige4.3 3B prefill by roughly 41% to 43% at 8192 tokens. Q8_0 KV at 8192 tokens also improved to 319.06 t/s and 183.61 t/s respectively. Regression checks on the new build stayed within noise: Gemma 4 E2B f16 FA-on pp8192 measured 2259.73 t/s (previously 2273.37), and Qwen3.5 4B q8_0 pp8192/pp16384 measured 518.97/470.46 t/s (previously 518.99/471.98).

Perplexity with FA on matched FA off closely on the 512-token 4-chunk local corpus:

| Model | FA on | FA off |
| --- | ---: | ---: |
| Gemma 4 E2B | 74.2610 | 74.4031 |
| Qwen3.5 4B | 6.2984 | 6.2821 |

See [Windows Vulkan prefill slowdown on Vega 56](docs/development/vulkan-vega56-prefill.md) for the detailed investigation and reproduction notes.

## Windows Vulkan build

### GitHub Actions workflow

The `.github/workflows/build-win.yml` workflow builds the default branch `fix/vulkan-gcn-fa-512-prefill` when triggered manually with `workflow_dispatch`. The `ref` input defaults to `fix/vulkan-gcn-fa-512-prefill`; pass another branch, tag, or commit only when explicitly testing a different ref.

The workflow runs on `windows-2022`, installs Vulkan SDK 1.4.357.0, and configures a universal x64 Vulkan Release build:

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

It packages `llama-win-vulkan-fa-fix-<sha>.zip`, uploads the executables and DLLs as workflow artifacts, and creates a GitHub prerelease tagged `vulkan-fix-<sha>-run<run>-attempt<attempt>`.

### Local build

Follow the [build guide](docs/build.md) to configure the Vulkan backend, then build and test on the target Windows Vega 56 system.

## Benchmarks

Here, `-ngl 99` requests an upper limit of 99 layers to offload to the GPU; `llama-bench` accepts a number or range for `-ngl`, not `all`.

Compare long-prompt prefill with F16 and Q8 KV:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-f16.log
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-q8.log
```

When comparing Flash Attention on and off, keep the model, KV types, and batch settings the same:

```powershell
.\llama-bench.exe -m "D:\models\model.gguf" -ngl 99 -fa on,off -ctk f16 -ctv f16 -b 2048 -ub 512 -p 4096,8192,16384 -n 0 -r 3 -v *> .\bench-fa.log
```

Test generation speed separately, specifying a context depth with `-d` and a positive generation length with `-n`; a short generation length does not represent decode at long context. For example, use `-d 4096 -n 128` to measure generation speed after a 4K context. Also record GPU core/HBM clocks, power, temperature, and peak dedicated memory. Do not judge whether a shader fully uses the hardware based only on theoretical FLOPS or a single utilization percentage in Task Manager.

## Scope and maintenance policy

- The fix changes only Windows AMD proprietary Vulkan GCN scalar Flash Attention prefill behavior for 128, 256, and 512 wide heads.
- Linux, other GPU vendors, other AMD architectures, non-scalar paths, and other KV cache types keep existing dispatch behavior.
- The 512-wide configuration uses the 4-row tile with shared-memory K/V staging; do not switch it to the 16-row tile, which exceeds the Vega shared-memory limit and causes a regression.
- All changes compared with `master` outside of documentation and the Windows build workflow are limited to prefill-performance code in the three Vulkan files listed above. Keep future edits aligned to that minimal-diff rule and preserve upstream behavior everywhere else.

## Syncing with upstream llama.cpp

The Windows Vulkan build workflow checks out this repository and defaults to `fix/vulkan-gcn-fa-512-prefill`; it does not build upstream `master` directly. Treat upstream `master` only as an update source: merge it into this branch, resolve Vulkan-related conflicts, then build and regression-test the branch on Windows Vega 56.

This repository retains the full upstream code history. After adding the upstream remote for the first time, sync with:

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream
git switch fix/vulkan-gcn-fa-512-prefill
git merge upstream/master
```

If the `upstream` remote already exists, do not add it again; check with `git remote -v` first. After syncing, review `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`, and `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`. Confirm that the tuning remains limited to the Windows AMD proprietary GCN scalar Flash Attention path and that the 512-wide, 256-wide, and 128-wide head configurations are unchanged.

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
