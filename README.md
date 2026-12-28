# llama.cpp Vega 56 Windows Vulkan Fix

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>A focused fix for Windows Vega 56 Vulkan Flash Attention prefill stalls</b>

[简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this fork

This repository is a focused fix branch derived from the official [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). It targets severe long-prompt prefill slowdowns on Windows with a Radeon RX Vega 56, AMD's proprietary Vulkan driver, and Flash Attention enabled. It is not a new inference engine or the official llama.cpp repository. Other than the fix described below, it retains upstream llama.cpp functionality.

The primary maintenance branch is `fix/vulkan-gcn-sparse-prefill`. The fix is deliberately limited to a specific Windows Vulkan GCN Flash Attention path to avoid changing defaults on Linux, other GPUs, or other KV cache types.

## Symptoms

- On Windows with a Radeon RX Vega 56 and AMD's proprietary Vulkan driver, enabling `-fa on` can cause severe prefill stalls on long prompts, with throughput dropping abnormally as the context grows.
- The same behavior has not been observed with Vulkan on Debian/Linux. Disabling Flash Attention also avoids the issue.
- The affected path is the Vulkan scalar Flash Attention shader for large K/V attention heads (256 dimensions or larger) when the shader processes K/V as F16. This can include cache types that Vulkan first dequantizes to F16. It is not model parameter overflow or KV cache value overflow.

## Root cause and evidence

The Windows logs confirm that the scalar Flash Attention path is the bottleneck, but the earlier tile changes did not solve it:

- On the target Radeon RX Vega system, `llama-bench -p 8192` reported 389.63 t/s with FA on and 1689.20 t/s with FA off. Vulkan timings show the full-attention `FLASH_ATTN_EXT` operations growing to hundreds of milliseconds per call as KV length reaches 8192.
- Pipeline statistics for the current 8x32 tile still report 256 VGPRs and scratch usage of 672 to 1920 bytes for some shader variants. The wider tile therefore did not eliminate register spilling.
- The packed `uvec2` F16 load workaround remains enabled, but these logs do not isolate its effect. Linux driver and compiler differences remain a plausible explanation for the platform gap; no Linux driver capture is available for this comparison.

The current change tests a 4x32 tile to reduce per-workgroup register use and targets 64 KV blocks per split, subject to a 64 MiB limit on the extra partial-output buffer. This is a new candidate based on the Windows logs and still needs target-device validation.

See [Windows Vulkan prefill slowdown on Vega 56](docs/development/vulkan-vega56-prefill.md) for the detailed record.

## Fix and scope

The tuning is enabled only for Windows, AMD's proprietary Vulkan driver, GCN, K/V head dimensions of at least 256, F16 K/V shader data, and the scalar Flash Attention path when the query tile has at least four rows. The tile must also pass the device shared-memory support check. Smaller query tiles and other paths keep their existing tuning.

- Selects 4 rows, 32 columns, a 256-thread workgroup, the existing dimension split, `row_split=4`, and shared-memory staging for the affected scalar shader.
- Splits long Windows GCN F16 KV scans toward 64 KV blocks per split, subject to a 64 MiB limit on the extra partial-output buffer. Other paths retain the existing occupancy-based split heuristic.
- Uses packed `uvec2` F16 loads with explicit unpacking on this path.
- Uses the packed F16 load path for this tile; Q-register caching remains disabled unless its exact tile conditions are met.
- Reverts unrelated sparse MoE tile changes and a general row cap for all GCN devices. This tuning does not change tile selection for RDNA, other platforms, or smaller head sizes. Other KV cache types are affected only if Vulkan routes them through the F16 scalar path.

This is a targeted workaround in backend shader scheduling and load strategy. It does not modify model files or the GGUF format.

## Validation status

The Windows diagnostics below were collected before the current change, using a Radeon RX Vega, the AMD proprietary Vulkan driver, and Gemma 4 E2B Q4_K. With diagnostic logging enabled, `llama-bench -p 8192` reported 389.63 t/s with FA on and 1689.20 t/s with FA off. The output showed 256 VGPRs and non-zero scratch for some FA pipelines. Diagnostic logging affects timings, so these numbers establish the direction and scale of the regression, not production throughput.

The current change has not yet been tested on the target Windows driver. Earlier user logs from build `70c6731` measured Qwen3.5-4B with FA on:

| Prompt length | F16 KV | Q8_0 KV |
|---:|---:|---:|
| 4,096 | 510.29 t/s | 507.45 t/s |
| 8,192 | 481.98 t/s | 483.40 t/s |
| 16,384 | 434.98 t/s | 435.94 t/s |

These results confirm that the build can complete prefill for this model and these prompt lengths. They are not a strict old-versus-new A/B comparison and do not measure generation speed, peak GPU memory, or shader hardware counters. Q8 KV reduced the KV allocation in the logs by about 47%, but these prefill tests showed no repeatable throughput improvement. Q8 should therefore be viewed first as a memory-saving option, not as a speed guarantee.

## Windows Vulkan build and benchmarks

Follow the [build guide](docs/build.md) to configure the Vulkan backend, then build and test on the target Windows Vega 56 system. Here, `-ngl 99` requests an upper limit of 99 layers to offload to the GPU; `llama-bench` accepts a number or range for `-ngl`, not `all`.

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

## Syncing with upstream llama.cpp

The Windows Vulkan build workflow checks out this repository and defaults to `fix/vulkan-gcn-sparse-prefill`; it does not build upstream `master` directly. Treat upstream `master` only as an update source: merge it into the fix branch, resolve Vulkan-related conflicts, then build and regression-test the fix branch on Windows Vega 56.

This repository retains the full upstream code history. After adding the upstream remote for the first time, sync with:

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream
git switch fix/vulkan-gcn-sparse-prefill
git merge upstream/master
```

If the `upstream` remote already exists, do not add it again; check with `git remote -v` first. After syncing, review `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`, and `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`. Confirm that the tuning remains limited to the Windows GCN large-head F16 scalar Flash Attention conditions described above.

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
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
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
