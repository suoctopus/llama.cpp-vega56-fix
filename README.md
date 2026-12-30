# llama.cpp Vega 56 Windows Vulkan Fix — Prism Fork

This repository branch carries the Windows AMD proprietary Vulkan **Vega 56 (GCN)** Flash Attention fix and prefill/decode optimizations on top of the **PrismML fork of llama.cpp**.

It is **not** the official `llama.cpp` repository and **not** the official PrismML repository. See [Upstream provenance](#upstream-provenance) below.

## Upstream provenance

This branch is derived from two upstream projects:

1. **Base project**: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), `master` branch. Our `master` reference branch is currently synced to upstream master commit `6f307ed553de21f8b0164268d3d32fafea76cef9` (2026-12-30).
2. **Prism fork**: [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp), branch `prism` (developed internally as `prism-v7`). The Prism fork is the line behind the [Bonsai](https://huggingface.co/collections/prism-ml/bonsai) models and adds low-bit formats and runtime features (for example `PQ2_0`/`Q2_0_g64` ternary formats, dspark speculative decoding, `kv-mean-center`, and other Prism-specific changes). This branch is currently synced to Prism `prism` commit `052d48e208a21802e818d84de66bf20f2f1f4860` (2026-12-30).

Prism upstream notes (binary/model compatibility) are preserved in that upstream project; consult its `README.md` and `Bonsai-demo` for ternary model-file selection and dspark usage. The Vega 56 changes in this branch do not modify Prism's low-bit formats or model loading logic.

Our repository: `suoctopus/llama.cpp-vega56-fix`, branch `prism/vulkan-gcn-fa-prefill`.

## Branches and current sync state

| Branch | Base | Purpose |
| --- | --- | --- |
| `master` | `ggml-org/llama.cpp` `master` | Upstream-aligned reference; currently `6f307ed553de21f8b0164268d3d32fafea76cef9`. |
| `fix/vulkan-gcn-fa-prefill` | `master` | Default branch with the Vega 56 Vulkan GCN fix/optimizations on upstream llama.cpp. |
| `prism/vulkan-gcn-fa-prefill` | `PrismML-Eng/llama.cpp` `prism` @ `052d48e208a21802e818d84de66bf20f2f1f4860` | Prism branch with the same Vega 56 Vulkan GCN fix/optimizations ported on top. |

The current branch content incorporates Prism upstream `052d48e208a21802e818d84de66bf20f2f1f4860` plus the complete Vega 56 port and detailed READMEs. Future updates must keep this branch tracking Prism upstream while preserving the ported Vega 56 changes listed below; if the branch was created from a snapshot commit, the next `git merge prism/prism` reconciles upstream ancestry and normally resolves to identical content for already-applied upstream files.

## Ported Vega 56 changes (keep in sync with fix branch)

All changes are scoped to Windows, AMD proprietary Vulkan driver, GCN architecture (Vega 56/64; wave64, no matrix cores, no integer dot product, 32 KiB shared memory, 16 KiB max shared memory per workgroup where applicable). Non-target platforms must remain upstream behavior.

1. **Windows GCN scalar Flash Attention prefill fix**
   - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
     - `get_fa_tuning_params_scalar()`: shape-based tuning for Windows GCN scalar FA:
       - 512-wide head: `block_rows=4, block_cols=16, d_split=16, row_split=4`, `shmem_staging=1`, `workgroup_size=4*subgroup_size`.
       - 256-wide and 128-wide heads: `block_rows=16, block_cols=32, d_split=16, row_split=8`, `shmem_staging=1`, `workgroup_size=8*subgroup_size`, with shared-memory/workgroup validity guards.
       - Row caps: 512-wide max 4 rows, 256-wide max 8 rows.
     - `get_fa_pipeline_state()`: `FA_FLAG_AMD_WINDOWS_F16_U2` for scalar F16 K/V with 256/512-wide heads.
     - `ggml_vk_flash_attn()`: `amd_gcn_split_k_limit` for scalar FA with `HSK > 128 || HSV > 128` only when `KV > 16384`; forced split `CEIL_DIV(KV, 2048)`; split-K scratch grows in 16 MiB steps.
   - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl`
     - Prism has additional custom `PQ2_0M` dequant handling in `flash_attn.comp`/`flash_attn_base.glsl`; our GCN hunks are already integrated alongside those Prism-specific branches. Do not overwrite these files with the fix branch versions.

2. **Windows GCN matmul large tiles**
   - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
     - `ggml_vk_amd_large_tile_supported()`: for Windows AMD proprietary GCN returns true for `GGML_TYPE_COUNT`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`; integer path remains false; RADV GCN keeps its own type table.
     - `ggml_vk_load_shaders()` chip tuning after generic tuning:
       - `l_warptile_mmq = { 512, 128, 128, 32, 64, 32, 2, 2, 8, 1, 64 }`
       - `l_mmq_wg_denoms = { 128, 128, 1 }`
       - `l_warptile = { 256, 128, 128, 16, 64, 64, 2, 4, 4, 1, 64 }`
     - `rm_iq = rm_kq` (4 rows per workgroup instead of 8) for GCN decode matvec.

3. **FA mask-opt and split-K follow-up**
   - `ggml_vk_flash_attn()`: `use_mask_opt` no longer excludes AMD GCN (previously restricted to >256-wide heads); mask block skipping now works for 128/256-wide heads.
   - `amd_gcn_split_k_limit` threshold relaxed from `KV >= 4096` to `KV > 16384`; split-K scratch rounded to 16 MiB steps for long contexts.

4. **Decode GEMV shader optimizations**
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp`
   - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp`
     - Activation B loads hoisted out of the row loop; Q6_K per-row shared-memory scale cache and `barrier()` removed (scales loaded directly).
     - These four files match the fix branch (apart from the upstream `scales_l` cast fix included in IQ4_XS).

5. **CI / releases / documentation**
   - `.github/workflows/build-win-vulkan-gcn-fa-prefill.yml` (builds `fix/vulkan-gcn-fa-prefill`)
   - `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml` (builds `prism/vulkan-gcn-fa-prefill`)
   - Release tags use UTC timestamp prefixes (`build-<yyyyMMdd-HHmmss>-...`), so the newest build is lexicographically largest and appears first in GitHub Releases; both workflows create releases with `--latest`, artifact names below, and release notes containing branch/commit/UTC time/run URL.
   - Detailed fix/maintenance notes and full benchmark history live in `README.md`, `README.zh-CN.md`, and `docs/development/vulkan-vega56-prefill.md` on the `fix/vulkan-gcn-fa-prefill` branch. Keep the two READMEs updated when porting.

## Verification baseline and Prism-specific checks

Target machine: Windows x64, Radeon RX Vega 56, AMD proprietary Vulkan driver, 8 GB VRAM, 32 KiB shared memory, no matrix cores/integer dot. (Local development machine has no cmake/cl/ninja; build on GitHub Actions.)

Current measured baseline on the fix branch (should remain equivalent on Prism branch for non-Prism-specific models):

- Qwen3.5 4B Q6_K prefill `-ub 1024`: pp2048 `936.3`, pp4096 `894.7`, pp8192 `820.3-828.6`, pp16384 `705.5 t/s`.
- Qwen3.5 4B Q4_K_XL decode: `tg128/tg256` `57.7-57.8 t/s` (up from `55.7-56.2`, +2.7~3.7%); batch-1 PPL (`-b 1 -c 128`) = `5.0951`.
- Other models prefill pp4096: k2-Horizon 4B `647.0`, nanbeige4.3 3B `367.0`, Qwen3.5 0.8B `3954.2 t/s`; Gemma 4 E2B (512-wide guard) within noise.
- Other models decode `tg128`: Gemma 4 E2B `72.9`, k2-Horizon `61.3`, Qwen3.5 0.8B `128.0`, nanbeige4.3 `43.0 t/s`.
- Long-context `llama-server` decode on Qwen3.5 4B Q4_K_XL: ~51 t/s @2K, ~50 @4K, ~46 @8K, ~47.5 @12K, ~46.4 @16K, ~44.3 @20K; FA ~6.5% of decode at 8K.
- Prefill PPL matched baseline on local README corpus: Qwen3.5 4B Q6_K `5.7729`, Gemma 4 E2B `11.3278`, nanbeige4.3 3B `8.9008`.

**Prism-specific regression checks**: after every Prism upstream sync or whenever `ggml-vulkan.cpp`/shaders change, verify that a Prism ternary/PQ2_0M model (Bonsai model file) still loads and generates tokens. Also confirm `gguf` PQ2_0M loading and `dspark`/other Prism features were not altered by the port. Compare prefill/decode and PPL against the baseline tables above; no regression on Gemma 4 E2B (512-wide guard) is acceptable.

## Build workflows and release policy

Both workflows are manual (`workflow_dispatch`), run on `windows-2022`, install Vulkan SDK `1.4.357.0`, and build a universal x64 Release Vulkan configuration:

```text
-DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON
-DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_BORINGSSL=ON
-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_EXAMPLES=OFF
-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
```

- Prism branch workflow: `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml`
  - artifact name `llama-win-vulkan-fa-prism`
  - archive `llama-win-vulkan-fa-prism-<sha>.zip`
  - tag `build-<UTC timestamp>-prism-vulkan-gcn-fa-prefill-<sha>-run<run>-attempt<attempt>`
- The fix workflow (`build-win-vulkan-gcn-fa-prefill.yml`) also exists in the repository and builds the fix branch; trigger only the workflow matching the branch/artifact you need.
- Do not edit tag timestamp format back to commit/sha prefixes; chronological ordering depends on the timestamp prefix.
- Final release policy: keep only the latest fix release and latest prism release (two releases total); delete all other releases and tags. Keep only the latest extracted build per branch under `E:\My_Files\Download\llamacpp\tmp`; clean older experiment directories/zips.
- Temporary files/downloads must stay in `E:\My_Files\Download\llamacpp\tmp` (not `C:\Users\...\AppData\Local\Temp`). Build/download via proxy `http://127.0.0.1:26561` when required; artifact download may time out, use resumable `curl -C -`. Wait in the foreground so the user can see the build is still active; do not poll in a tight loop.

## Update and port procedure

### A. Update Prism branch from Prism upstream

```sh
git remote add prism https://github.com/PrismML-Eng/llama.cpp.git   # only if missing; check git remote -v
git fetch prism prism
git switch prism/vulkan-gcn-fa-prefill
git merge prism/prism
```

Resolve conflicts while preserving Prism-specific code (`PQ2_0M`/ternary formats, dspark, kv-mean-center, custom Vulkan changes, etc.). Record the new Prism upstream commit SHA in this README. Do not replace `ggml-vulkan.cpp` or `flash_attn.comp`/`flash_attn_base.glsl` wholesale with the fix branch versions.

### B. Update `master` and `fix/vulkan-gcn-fa-prefill`

```sh
git fetch upstream master
git switch master
git merge --ff-only upstream/master
git switch fix/vulkan-gcn-fa-prefill
git merge master
```

Resolve conflicts, rebuild/test fix branch, then update the upstream master SHA in both READMEs. Usually this is the source of new upstream code that must also be reflected on the Prism branch (Prism may merge mainline separately).

### C. Port fix changes to Prism branch

Useful comparison:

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

Port checklist:

- In `ggml-vulkan.cpp`, manually port/search each marker listed in [Ported Vega 56 changes](#ported-vega-56-changes-keep-in-sync-with-fix-branch):
  - `ggml_vk_amd_large_tile_supported()` proprietary GCN type switch
  - `ggml_vk_load_shaders()` tile overrides (`512` mmq tile, `128` F16 tile, `rm_iq = rm_kq`)
  - `get_fa_tuning_params_scalar()` Windows GCN 512/256/128 branches and guards
  - `get_fa_pipeline_state()` `FA_FLAG_AMD_WINDOWS_F16_U2`
  - `ggml_vk_flash_attn()` `use_mask_opt` condition and `amd_gcn_split_k_limit` (`KV > 16384`) + 16 MiB scratch rounding
- Verify `flash_attn.comp`/`flash_attn_base.glsl`: Prism keeps its `PQ2_0M` branch; our GCN changes must remain present.
- Four `mul_mat_vec_*` shaders have no expected Prism divergence; apply only the hoist/barrier hunks (and keep the upstream `scales_l` cast).
- Keep workflow files branch-specific; never change the Prism workflow to build the fix branch (or vice versa).
- Remove any temporary `GGML_VK_GCN_*` environment knobs after experiments.

### D. Build, validate, and clean

1. Commit and push both branches (`master` if tracking origin, `fix/vulkan-gcn-fa-prefill`, `prism/vulkan-gcn-fa-prefill`).
2. Trigger both workflows; foreground-block until complete; download artifacts to `E:\My_Files\Download\llamacpp\tmp`.
3. Run regression checks from [Verification baseline and Prism-specific checks](#verification-baseline-and-prism-specific-checks), including ternary-Bonsai/PQ2_0M on Prism.
4. Keep only the latest two releases (fix + prism); delete all other releases/tags. Keep the latest extracted build per branch; remove old experiment builds and zips.

## Constraints and rejected experiments

- **Never use 16-row tile/shared-memory staging for 512-wide heads**: it exceeds Vega shared memory and causes Gemma regression. Keep the 512-wide 4-row staged branch separate from 128/256-wide 16-row branches with validity guards.
- All tuning must remain gated to `_WIN32` + AMD proprietary driver + `AMD_GCN` and must not affect Linux Vulkan, RDNA, NVIDIA, Intel, or other backends.
- No debug-only logging, experiment env vars, or formatting churn in final branches.
- Rejected prefill experiments: `-ub 2048` (VRAM leaves almost no context), further GDN/norm/GLU/elementwise optimization (low ROI), FA tile variants, packed f16x2 QK dot (`ACC_F16`+`dot_product_v2`), f32 accumulation, quantized matmul `BK=16/64`.
- Rejected decode experiments: large workgroup (`DMMV_WG_SIZE_LARGE`), other K-quant/standard-quant row counts, small-matrix large workgroup, quantized `q8_0` KV cache, model-side `lm_head` re-quantization (do not modify models), NORM/CPY/GLU fusion (kept out to stay close to mainline).
- Do not add model-file changes or alter Prism's low-bit format code to pursue performance.

## File map

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` — GCN FA tuning, U2 flag, split-K bound/scratch, matmul large tiles, decode `rm_iq`.
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` / `flash_attn_base.glsl` — GCN mask/split/U2 shader changes (Prism custom `PQ2_0M` preserved).
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp`, `_q5_k`, `_q6_k`, `_iq4_xs` — decode GEMV B hoist / Q6_K barrier removal.
- `.github/workflows/build-win-vulkan-gcn-fa-prefill.yml` — fix branch Actions build/release.
- `.github/workflows/build-win-prism-vulkan-gcn-fa-prefill.yml` — prism branch Actions build/release.
- `README.md`, `README.zh-CN.md` — this document and Chinese counterpart.
- `fix/vulkan-gcn-fa-prefill:docs/development/vulkan-vega56-prefill.md` — full investigation history on the fix branch.

## Upstream links and license

- Mainline: https://github.com/ggml-org/llama.cpp (MIT)
- Prism upstream: https://github.com/PrismML-Eng/llama.cpp (branch `prism`)
- Bonsai models/demo: https://huggingface.co/collections/prism-ml/bonsai, https://github.com/PrismML-Eng/Bonsai-demo
- This fork: `suoctopus/llama.cpp-vega56-fix`, branch `prism/vulkan-gcn-fa-prefill`.

Licensed under the MIT license inherited from llama.cpp; Prism-specific additions remain under their upstream license/terms.
