# Contributing to `opengfx1030/radiance`

`opengfx1030/radiance` is the AMD RDNA2 (`gfx1030` / `libgfx1030`) fork of [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance).

## Branching & Fork Policy

- **Default / integration branch:** `gfx1030`. Open all pull requests against `gfx1030`.
- **Upstream tracking:** `upstream` mirrors Codeberg `StillDeadcode/radiance`.
- **Keep core diffs minimal:** Concentrate RDNA2 kernel work in `libgfx1030/`. If a change must touch `core/`, `abi/`, `arch/`, or shared headers, keep the diff as small and self-contained as possible and explain why in the PR description so future upstream rebases stay clean.
- **Follow engine conventions:** Read [`spec.md`](spec.md), [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md), and [`docs/PLUGIN.md`](docs/PLUGIN.md) before modifying core, ABI, or plugin code.

## Local Build & Test

Configure, build, and run the fast suite with [`build.sh`](build.sh) or CMake presets ([`CMakePresets.json`](CMakePresets.json)):

```sh
# Auto-detect attached AMD GPUs + build + fast tests
./build.sh

# Host CPU backend only (no ROCm required)
./build.sh --no-hip

# Cross-compile gfx1030 device kernels without an attached card
cmake -S . -B build -G Ninja -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1030
cmake --build build -j"$(nproc)"
```

Test tiers:

```sh
# Fast inner-loop suite (< 1 min); scale CPU budget if running in a VM/container
RAD_TEST_CPU_BUDGET_SCALE=5 ctest --preset fast

# Full host suite (includes e2e and kbench_ref)
RAD_TEST_CPU_BUDGET_SCALE=5 ctest --preset host

# Host sanitizers
./build.sh --asan
./build.sh --tsan
```

## GPU Kernel Verification (`libgfx1030`)

Because GitHub-hosted PR runners do not have AMD GPUs attached, **PRs that modify `libgfx1030/` or device execution paths must include contributor-run GPU verification results** in the PR template:

1. **Static & schema checks:**
   - `python3 tests/gpu_kernel_audit.py .` (no new violations in modified `libgfx1030/` files)
   - `ctest --test-dir build -R '^(plugin_symbols|kernel_schema_sync|kernel_table_selftest)$'`
2. **Device selftests:** Run `build/bin/r2d_selftest` (including any targeted `--case` for new kernels and regression checks on existing rows).
3. **Kernel verification & benchmarks:** Run `rad-kbench` against `data/kernels.rkb` / `data/kernels_moe.rkb` (see [`docs/KERNELS.md`](docs/KERNELS.md)).
4. **End-to-end & accuracy:** For math, quantization, attention, or KV-cache changes, report `--autodiagnose` ([`docs/DIAGNOSE.md`](docs/DIAGNOSE.md)) and KLD / throughput deltas against `bf16` or reference.

## PR & CI Process

Every PR targeting `gfx1030` or `feat/**` runs [`PR CI`](.github/workflows/pr-ci.yml), and every PR (regardless of target branch) runs [`PR Policy`](.github/workflows/pr-policy.yml) on GitHub-hosted `ubuntu-latest` runners:

| Check | What It Verifies |
|---|---|
| **PR Policy** | Base branch (`gfx1030`, never `upstream`; `feat/*` requires `stacked-pr` label), `<area>: <summary>` title, required PR template sections, upstream acknowledgment under `## Upstream / Fork Diff Impact` when files outside `libgfx1030/` change, and GPU verification fields when `libgfx1030/` or `.hip` files change |
| **AI Template Audit (Advisory)** | Non-blocking GitHub Models semantic check of PR description vs. changed files |
| **Static & Hygiene** | `vendor_sums.sh`, `artifact_sums.sh`, `dashboard_embed.py check`, `page_rules.sh`, `gpu_kernel_audit.py` (including PR-modified `libgfx1030` files) |
| **Host Build & Fast Tests** | Host-only build (`-DRAD_WITH_HIP=OFF`) + `ctest -L '^fast$'` |
| **HIP gfx1030 Build & Audits** | Cross-compile `libgfx1030`, `r2d_selftest`, engine, and plugins inside `rocm-base:10.2.0`, then run `plugin_symbols`, `kernel_schema_sync`, and `kernel_table_selftest` |

After merging to `gfx1030`, [`RDNA Docker image`](.github/workflows/docker-image.yml) builds and publishes the nightly `ghcr.io/opengfx1030/radiance:gfx1030` image and runs the full host test suite.

### CI Caching & Running Locally with `act`

- **Shared base `ccache`:** Both `Host Build & Fast Tests` and `HIP gfx1030 Build & Audits` use `ccache` (`CCACHE_COMPILERCHECK=content`, `CCACHE_NOHASHDIR=true`). Pushes to `gfx1030` seed the base-branch cache so new PRs (including fork PRs) get warm builds within a few minutes.
- **Running PR CI locally:** You can run the workflow jobs locally via [`nektos/act`](https://github.com/nektos/act) and Docker:
  ```sh
  act pull_request -W .github/workflows/pr-ci.yml -j static-hygiene
  act pull_request -W .github/workflows/pr-ci.yml -j host-build-test
  ```

### Merge Requirements

- All required checks (`PR Policy` and the 3 `PR CI` checks) must pass and the branch must be up to date with `gfx1030`.
- At least **1 approving review** from a maintainer/write collaborator (stale approvals are dismissed on new pushes).
- All review conversations must be resolved.
- Use concise `<area>: <summary>` commit titles (e.g., `libgfx1030: ...`, `ci: ...`, `core: ...`).
